#include "../common/msa2_stage1_score.cuh"

namespace msa2_stage1 {
namespace {

constexpr int kMaxPagesPerWave = 8;
constexpr int kPageGroup = 4;
constexpr int kMaxGridY = 65535;
static_assert(kMaxPagesPerWave * kBlocksPerPage <= kWaveSize);
static_assert(kMaxPagesPerWave < kWaveSize);  // One extra lane holds the sentinel.

#if defined(__gfx938__)

// A K page or two Q rows share an MLS descriptor and its hazard delay.
// In transposed mode moffset advances the source by 16 rows.
__device__ __forceinline__ void issue_pair(int8_t* lds, int slot, const int8_t* ptr) {
    static_assert(kCentersPerPage == 32 && kHeadDim == 128);
    const auto desc = descriptor(ptr);
    const uint32_t dst = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds)) + slot + 0x80000000u;
    asm volatile("s_nop 4\n\t"
                 "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n\t"
                 "matrix_load_128x16_b8 %0, %2, moffset:16 t lds"
                 :: "s"(desc), "s"(dst), "s"(dst + kPanelBytes) : "memory");
}

__device__ __forceinline__ void issue_k_page(
    int8_t* lds, int slot, const int8_t* cache, int physical) {
    if (physical >= 0) issue_pair(lds, slot, cache + int64_t(physical) * kPageBytes);
}

// Make the wait visible to the compiler. It must account for page IDs
// and scales here, before the next K transfer is launched.
__device__ __forceinline__ void wait_for_page() {
    __builtin_amdgcn_s_waitcnt(0x70);  // vmcnt(0) lgkmcnt(0)
}

// One wave owns consecutive K pages. Reuse the 4 KiB slot for Q, then
// stream K through it without barriers or cross-wave dependencies.
template<int Rows, bool Grouped = false>
__device__ __forceinline__ void decode_rows(
    const ScoreParams& p, int first, QueryRow row, int begin, int stop, int8_t* lds, int slot) {
    static_assert(Rows == 1 || Rows == 2 || Rows == 4);
    static_assert(kBlocksPerPage == 8);
    const int lane = threadIdx.x % kWaveSize;
    const auto* q = p.q + int64_t(first) * kPanelBytes;
    // Overlap a single Q with clipping. Skip the larger Verify transfer
    // when this wave has no pages to score.
    if constexpr (Rows == 1) load_panel(lds, slot, q);

    // Clip to the union of rankable pages. Wholly forced or padding pages
    // can have no physical mapping. Each lane can mask one block per row.
    const int upper = int(unsigned(row.position + Rows - 1) / kBlockTokens) + 1 - p.local_blocks;
    const int start = max(begin, int(unsigned(p.init_blocks) / kBlocksPerPage));
    const int limit = min(stop, (upper + kBlocksPerPage - 1) >> 3);
    const bool empty = start >= limit || upper <= p.init_blocks;
    float* scores = p.score + uint64_t(unsigned(first)) * unsigned(p.score_stride);
    const int count = limit - start;
    int physical = -1;
    if (!empty) {
        if constexpr (Rows > 1) issue_pair(lds, slot, q);
        // Read at most eight consecutive IDs. Inactive lanes repeat the
        // last live entry so the gather and validity vote use the full wave.
        const auto* table = p.pages.ids +
            uint64_t(unsigned(row.request)) * unsigned(p.pages.width) + unsigned(start);
        physical = table[min(unsigned(lane), unsigned(count - 1))];
    }
    if (begin == 0 && lane < Rows) {
        p.visible_blocks[first + lane] = int(unsigned(row.position + lane) / kBlockTokens) + 1;
    }

    if (empty || start != begin || limit != stop) {
        const int page = begin + lane / kBlocksPerPage;
        if (page < stop && (empty || page < start || page >= limit)) {
            #pragma unroll
            for (int i = 0; i < Rows; ++i) {
                scores[int64_t(i) * p.score_stride + begin * kBlocksPerPage + lane] = -INFINITY;
            }
        }
        if (empty) {
            // A ragged tile may immediately reuse this LDS slot.
            if constexpr (Rows == 1) wait_for_page();
            return;
        }
    }

    // The first inactive lane supplies the -1 sentinel for the final prefetch.
    const int ids = lane < count ? physical : -1;
    const int group = lane % Rows;
    const int end = int(unsigned(row.position + group) / kBlockTokens) + 1 - p.local_blocks;
    float* out = scores + int64_t(group) * p.score_stride;
    const int addr = static_cast<int>(reinterpret_cast<uintptr_t>(lds)) + slot;
    Panel query[Rows];
    wait_for_page();
    if constexpr (Rows == 1) read_panel(addr, query[0]);
    else read_page(addr, query[0], query[1]);
    // Validate the IDs while the Q reads are in flight, before any K load.
    if (__any(unsigned(physical) >= unsigned(p.pages.physical_pages))) __builtin_trap();
    wait_ds();
    if constexpr (Rows == 4) {
        issue_pair(lds, slot, q + 2 * kPanelBytes);
        wait_for_page();
        read_page(addr, query[2], query[3]);
        wait_ds();
    }

    // Keep the next K page in flight across complete groups and the tail.
    // Apply the quad DPP per panel. Batch the final reductions and stores
    // over four pages, including multi-row Verify. Only short single-row
    // launches omit this loop at compile time.
    int id = __builtin_amdgcn_readlane(ids, 0);
    issue_pair(lds, slot, p.k_cache + int64_t(id) * kPageBytes);
    int done = 0;
    if constexpr (Grouped || Rows > 1) {
        #pragma unroll 1
        for (; done + kPageGroup <= count; done += kPageGroup) {
            int pages[kPageGroup + 1];
            pages[0] = id;
            PageScale scales[kPageGroup];
            float values[kPageGroup][kPanels];
            #pragma unroll
            for (int j = 1; j <= kPageGroup; ++j) {
                pages[j] = __builtin_amdgcn_readlane(ids, done + j);
            }
            #pragma unroll
            for (int j = 0; j < kPageGroup; ++j) {
                scales[j] = center_scales(p, pages[j], lane);
            }
            #pragma unroll
            for (int j = 0; j < kPageGroup; ++j) {
                Panel keys[kPanels];
                wait_for_page();
                read_page(addr, keys[0], keys[1]);
                wait_ds();
                // Only the fourth page can end the run.
                if (j + 1 == kPageGroup) {
                    issue_k_page(lds, slot, p.k_cache, pages[j + 1]);
                } else {
                    issue_pair(lds, slot, p.k_cache + int64_t(pages[j + 1]) * kPageBytes);
                }
                local_max(query, keys, scales[j], values[j], lane);
            }
            reduce_head_groups(values, lane);
            const int in_page = block_in_page(lane);
            if (lane < 32 && (lane & 3) < Rows) {
                // A lane adds up to three row strides to a common base.
                // This fits in 32 bits even at the int32 token limit.
                const int group_base = (start + done) * kBlocksPerPage;
                const uint32_t bytes = (group * p.score_stride + in_page) * sizeof(float);
                float* dst = scores + group_base;
                #pragma unroll
                for (int j = 0; j < kPageGroup; ++j) {
                    const int b = (start + done + j) * kBlocksPerPage + in_page;
                    float v = values[j][0] * p.alpha;
                    // Clipping removes whole masked pages. Adjacent rows
                    // differ by at most one visible block, so only the outer
                    // pages can contain a forced prefix or a causal suffix.
                    if (j == 0 && b < p.init_blocks) v = -INFINITY;
                    if (j == kPageGroup - 1 && b >= end) v = -INFINITY;
                    asm volatile("global_store_dword %0, %1, %2 offset:%3"
                                 :: "v"(bytes), "v"(v), "s"(dst),
                                    "n"(j * kBlocksPerPage * sizeof(float)) : "memory");
                }
            }
            id = pages[kPageGroup];
        }
    }
    // Process leftover pages and short splits one page at a time.
    #pragma unroll 1
    for (int i = done; i < count; ++i) {
        const int next = __builtin_amdgcn_readlane(ids, i + 1);
        const auto scale = center_scales(p, id, lane);
        Panel keys[kPanels];
        wait_for_page();
        read_page(addr, keys[0], keys[1]);
        wait_ds();
        // The current page is in VGPRs. Overlap the next MLS with MMAC
        // and the two reductions, retaining per-query causal boundaries.
        issue_k_page(lds, slot, p.k_cache, next);
        score_page(
            query, keys, scale, lane, (start + i) * kBlocksPerPage,
            p.init_blocks, end, p.alpha, out);
        id = next;
    }
}

#endif  // __gfx938__

template<int Rows, bool Grouped = false>
__global__ void stage1_decode_fp8_gfx938(ScoreParams p, int pages_per_wave, unsigned row_shift) {
#if defined(__gfx938__)
    const int first = blockIdx.x * Rows;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWaveSize);
    // grid.y reaches kMaxGridY whenever blockIdx.z can be nonzero.
    const int split = blockIdx.y + kMaxGridY * blockIdx.z;
    const int begin = (split * kWaves + wave) * pages_per_wave;
    const int pages = int(unsigned(p.score_stride) / kBlocksPerPage);
    if (begin >= pages) return;
    const int stop = min(begin + pages_per_wave, pages);
    __shared__ __align__(16) int8_t lds[kWaves * kPageBytes];
    const int slot = wave * kPageBytes;

    // Fetch the predicted request's two offsets and length together.
    // A ragged batch or Graph replay can change ownership. Validate all
    // three live values before using them, otherwise search the offsets.
    const int guess = first >> row_shift;
    const int start_at = p.offsets[guess];
    const int stop_at = p.offsets[guess + 1];
    const int length = p.seq_lens[guess];
    QueryRow row;
    if (unsigned(start_at) <= unsigned(first) && first < stop_at && stop_at <= p.total_q &&
        length >= stop_at - start_at && length <= p.max_kv_len) {
        const int pos = length - (stop_at - first);
        row = {guess, int(unsigned(pos) / kBlockTokens) + 1, pos, stop_at};
    } else {
        row = query_row(p, first);
    }
    if constexpr (Rows > 1) {
        if (row.stop - first < Rows) {
            // Pair neighboring rows in a short or cross-request tile.
            // Never share the K load across a request boundary.
            #pragma unroll 1
            for (int i = 0; i < Rows && i < p.total_q - first;) {
                const auto current = i == 0 ? row : query_row(p, first + i);
                if constexpr (Rows == 4) {
                    if (i + 2 <= Rows && current.stop - (first + i) >= 2) {
                        decode_rows<2>(p, first + i, current, begin, stop, lds, slot);
                        i += 2;
                        continue;
                    }
                }
                decode_rows<1, true>(p, first + i, current, begin, stop, lds, slot);
                ++i;
            }
            return;
        }
    }
    decode_rows<Rows, Grouped>(p, first, row, begin, stop, lds, slot);
#else
    __builtin_trap();
#endif
}

template<int Rows>
void launch_rows(const ScoreParams& p, hipStream_t stream) {
    const int tiles = (p.total_q - 1) / Rows + 1;
    const int pages = int(unsigned(p.score_stride) / kBlocksPerPage);
    // Target about 1024 waves on gfx938, with an earlier single-row crossover.
    // Only static shapes enter dispatch, so captured launches accept new lengths.
    const int64_t work = int64_t(tiles) * pages;
    constexpr int kTargetWaves = 1024;
    // With single-row tiles, start reusing Q at 24 page tasks per CU
    // on the 72-CU BW1100. Leave multi-row tiles and later span steps unchanged.
    constexpr int kSingleRowPairThreshold = 72 * 24;
    int span = Rows == 1 && work >= kSingleRowPairThreshold ? 2 : 1;
    while (span < kMaxPagesPerWave && work >= kTargetWaves * (2 * span)) span *= 2;
    const int splits = (pages - 1) / (span * kWaves) + 1;
    const int y = splits > kMaxGridY ? kMaxGridY : splits;
    const dim3 grid(tiles, y, (splits - 1) / y + 1);
    // Round the mean request size up to a power of two. As first < total_q,
    // first >> row_shift is always a valid index into the batch.
    const int average = 1 + (p.total_q - 1) / p.batch;
    const unsigned row_shift = average > 1 ? 32 - __builtin_clz(unsigned(average - 1)) : 0;
    if (Rows == 1 && span >= kPageGroup) {
        stage1_decode_fp8_gfx938<1, true><<<grid, kThreads, 0, stream>>>(p, span, row_shift);
    } else {
        stage1_decode_fp8_gfx938<Rows><<<grid, kThreads, 0, stream>>>(p, span, row_shift);
    }
}

}  // namespace

void launch_decode_fp8(const ScoreParams& params, hipStream_t stream) {
    const int average = params.total_q / params.batch;
    // Keep short Verify grids wide enough to distribute across CUs.
    // With few pages, the extra Q loads in a four-row wave dominate.
    const int64_t row_pages = int64_t(params.total_q) * (params.score_stride / kBlocksPerPage);
    if (average >= 4 && row_pages > 1024) {
        launch_rows<4>(params, stream);
    } else if (average >= 2 && row_pages > 256) {
        launch_rows<2>(params, stream);
    } else {
        launch_rows<1>(params, stream);
    }
}

}  // namespace msa2_stage1
