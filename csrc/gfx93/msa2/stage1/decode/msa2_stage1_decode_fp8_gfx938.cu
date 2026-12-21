#include "../common/msa2_stage1_score.cuh"

namespace msa2_stage1 {
namespace {

constexpr int kMaxPagesPerWave = 8;
constexpr int kPageGroup = 4;
static_assert(kMaxPagesPerWave * kBlocksPerPage <= kWaveSize);

#if defined(__gfx938__)

// One wave owns consecutive K pages. Reuse the 4 KiB slot for Q, then
// stream K through it without barriers or cross-wave dependencies.
template<int Rows, int ScaleDim, bool Grouped = false>
__device__ __forceinline__ void decode_rows(
    const ScoreParams& p, int first, QueryRow row, int begin, int stop, int8_t* lds, int slot) {
    const int lane = threadIdx.x % kWaveSize;
    // A single query uses half of the slot. Its MLS can overlap masking
    // and the page table lookup. Wait before a ragged tile reuses the slot.
    if constexpr (Rows == 1) load_panel(lds, slot, p.q + int64_t(first) * kPanelBytes);
    if (begin == 0 && lane < Rows) {
        p.visible_blocks[first + lane] = (row.position + lane) / kBlockTokens + 1;
    }

    // Clip to the union of rankable pages. Wholly forced or padding pages
    // can have no physical mapping. Each lane can mask one block per row.
    const int upper = (row.position + Rows - 1) / kBlockTokens + 1 - p.local_blocks;
    const int start = max(begin, p.init_blocks / kBlocksPerPage);
    const int limit = min(stop, (upper + kBlocksPerPage - 1) / kBlocksPerPage);
    const bool empty = start >= limit || upper <= p.init_blocks;
    float* scores = p.score + int64_t(first) * p.score_stride;
    if (empty || start != begin || limit != stop) {
        const int page = begin + lane / kBlocksPerPage;
        if (page < stop && (empty || page < start || page >= limit)) {
            #pragma unroll
            for (int i = 0; i < Rows; ++i) {
                scores[int64_t(i) * p.score_stride + begin * kBlocksPerPage + lane] = -INFINITY;
            }
        }
        if (empty) {
            if constexpr (Rows == 1) wait_vm();
            return;
        }
    }

    // One coalesced load supplies all page IDs. Unused lanes hold -1,
    // which makes the final prefetch a no-op.
    const int count = limit - start;
    int ids = -1;
    if (lane < count) {
        ids = p.pages.ids[int64_t(row.request) * p.pages.width + start + lane];
        if (ids < 0 || ids >= p.pages.physical_pages) __builtin_trap();
    }
    const int group = lane % Rows;
    const int end = (row.position + group) / kBlockTokens + 1 - p.local_blocks;
    float* out = scores + int64_t(group) * p.score_stride;
    const int addr = static_cast<int>(reinterpret_cast<uintptr_t>(lds)) + slot;
    Panel query[Rows];
    if constexpr (Rows == 1) {
        wait_vm();
        read_panel(addr, query[0]);
        wait_ds();
    } else {
        load_queries(lds, slot, p.q + int64_t(first) * kPanelBytes, query);
    }

    // Keep the next K page in flight across complete groups and the tail.
    // Only the single-row kernel has room to batch scales and reductions.
    int id = __builtin_amdgcn_readlane(ids, 0);
    issue_page(lds, slot, p.k_cache, id);
    int done = 0;
    if constexpr (Grouped) {
        static_assert(Rows == 1 && kPageGroup < kWaveSize);
        #pragma unroll 1
        for (; done + kPageGroup <= count; done += kPageGroup) {
            // Lane count holds -1, so the final prefetch is a no-op.
            int pages[kPageGroup + 1];
            PageScale<ScaleDim> scales[kPageGroup];
            float values[kPageGroup][kPanels];
            #pragma unroll
            for (int j = 0; j <= kPageGroup; ++j) {
                pages[j] = __builtin_amdgcn_readlane(ids, done + j);
            }
            #pragma unroll
            for (int j = 0; j < kPageGroup; ++j) {
                if constexpr (ScaleDim == 128) {
                    scales[j] = center_scales(p, pages[j], lane);
                } else {
                    const int64_t offset = int64_t(pages[j]) * kBlocksPerPage;
                    scales[j].block = p.k_scale[offset + q_first_block(lane)];
                }
            }
            #pragma unroll
            for (int j = 0; j < kPageGroup; ++j) {
                Panel keys[kPanels];
                wait_vm();
                read_page(addr, keys[0], keys[1]);
                wait_ds();
                issue_page(lds, slot, p.k_cache, pages[j + 1]);
                local_max<ScaleDim == 128>(query, keys, scales[j], values[j], lane);
            }
            if constexpr (ScaleDim == 128) {
                reduce_head_groups(values, lane);
            } else {
                #pragma unroll
                for (int j = 0; j < kPageGroup; ++j) {
                    values[j][0] = finish_q_first(values[j][0], values[j][1]);
                }
            }
            const int in_page = ScaleDim == 128 ? block_in_page(lane) : q_first_block(lane);
            if ((ScaleDim == 128 ? lane < 32 : (lane & 8) == 0) && (lane & 3) == 0) {
                #pragma unroll
                for (int j = 0; j < kPageGroup; ++j) {
                    const int b = (start + done + j) * kBlocksPerPage + in_page;
                    float best = values[j][0];
                    if constexpr (ScaleDim == 512) best = restore_scale(best, scales[j].block);
                    out[b] = (b >= p.init_blocks && b < end) ? best * p.alpha : -INFINITY;
                }
            }
            id = pages[kPageGroup];
        }
    }
    // Process leftover pages and short splits one page at a time. Multi-row
    // Verify has enough MMAC work to overlap a later scale load.
    #pragma unroll 1
    for (int i = done; i < count; ++i) {
        const int next = __builtin_amdgcn_readlane(ids, i + 1);
        PageScale<ScaleDim> scale;
        if constexpr (ScaleDim == 128) {
            scale = center_scales(p, id, lane);
        } else if constexpr (Rows == 1) {
            scale.block = p.k_scale[int64_t(id) * kBlocksPerPage + block_in_page(lane)];
        }
        Panel keys[kPanels];
        wait_vm();
        read_page(addr, keys[0], keys[1]);
        wait_ds();
        // The current page is in VGPRs. Overlap the next MLS with MMAC
        // and the two reductions, retaining per-query causal boundaries.
        issue_page(lds, slot, p.k_cache, next);
        if constexpr (ScaleDim == 512 && Rows > 1) {
            scale.block = p.k_scale[int64_t(id) * kBlocksPerPage + block_in_page(lane)];
        }
        score_page(
            query, keys, scale, lane, (start + i) * kBlocksPerPage,
            p.init_blocks, end, p.alpha, out);
        id = next;
    }
}

#endif  // __gfx938__

template<int Rows, int ScaleDim, bool Grouped = false>
__global__ void stage1_decode_fp8_gfx938(ScoreParams p, int pages_per_wave) {
#if defined(__gfx938__)
    const int first = blockIdx.x * Rows;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWaveSize);
    const int split = blockIdx.z * gridDim.y + blockIdx.y;
    const int begin = (split * kWaves + wave) * pages_per_wave;
    const int pages = p.score_stride / kBlocksPerPage;
    if (begin >= pages) return;
    const int stop = min(begin + pages_per_wave, pages);
    __shared__ __align__(16) int8_t lds[kWaves * kPageBytes];
    const int slot = wave * kPageBytes;

    // A captured single-token batch may become ragged on replay.
    // Verify both live offsets before bypassing the binary search.
    QueryRow row;
    if (Rows == 1 && p.batch == p.total_q &&
        p.offsets[first] == first && p.offsets[first + 1] == first + 1) {
        const int length = p.seq_lens[first];
        if (length < 1 || length > p.max_kv_len) __builtin_trap();
        row = {first, (length - 1) / kBlockTokens + 1, length - 1, first + 1};
    } else {
        row = query_row(p, first);
    }
    if constexpr (Rows > 1) {
        if (row.stop - first < Rows) {
            // Ragged Verify can straddle requests or end in a short tile.
            #pragma unroll 1
            for (int i = 0; i < Rows && i < p.total_q - first; ++i) {
                const auto single = i == 0 ? row : query_row(p, first + i);
                decode_rows<1, ScaleDim>(p, first + i, single, begin, stop, lds, slot);
            }
            return;
        }
    }
    decode_rows<Rows, ScaleDim, Grouped>(p, first, row, begin, stop, lds, slot);
#else
    __builtin_trap();
#endif
}

template<int Rows>
void launch_rows(const ScoreParams& p, int scale_dim, hipStream_t stream) {
    const int tiles = (p.total_q - 1) / Rows + 1;
    const int pages = p.score_stride / kBlocksPerPage;
    // Keep about 1024 independent waves on gfx938 before increasing reuse.
    // Only static shapes enter dispatch, so captured launches accept new lengths.
    const int64_t work = int64_t(tiles) * pages;
    constexpr int kTargetWaves = 1024;
    int span = 1;
    while (span < kMaxPagesPerWave && work >= kTargetWaves * (2 * span)) span *= 2;
    const int splits = (pages - 1) / (span * kWaves) + 1;
    const int y = splits > 65535 ? 65535 : splits;
    const dim3 grid(tiles, y, (splits - 1) / y + 1);
    if (Rows == 1 && span >= kPageGroup) {
        if (scale_dim == 128) {
            stage1_decode_fp8_gfx938<1, 128, true><<<grid, kThreads, 0, stream>>>(p, span);
        } else {
            stage1_decode_fp8_gfx938<1, 512, true><<<grid, kThreads, 0, stream>>>(p, span);
        }
    } else if (scale_dim == 128) {
        stage1_decode_fp8_gfx938<Rows, 128><<<grid, kThreads, 0, stream>>>(p, span);
    } else {
        stage1_decode_fp8_gfx938<Rows, 512><<<grid, kThreads, 0, stream>>>(p, span);
    }
}

}  // namespace

void launch_decode_fp8(const ScoreParams& params, int scale_dim, hipStream_t stream) {
    const int average = params.total_q / params.batch;
    // Keep short Verify grids wide enough to distribute across CUs.
    // With few pages, the extra Q loads in a four-row wave dominate.
    const int64_t row_pages = int64_t(params.total_q) * (params.score_stride / kBlocksPerPage);
    if (average >= 4 && row_pages > 1024) {
        launch_rows<4>(params, scale_dim, stream);
    } else if (average >= 2 && row_pages > 256) {
        launch_rows<2>(params, scale_dim, stream);
    } else {
        launch_rows<1>(params, scale_dim, stream);
    }
}

}  // namespace msa2_stage1
