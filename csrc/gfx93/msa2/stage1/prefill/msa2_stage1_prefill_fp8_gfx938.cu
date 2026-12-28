#include "../common/msa2_stage1_score.cuh"

namespace msa2_stage1 {
namespace {

#if defined(__gfx938__)

// One K page is two adjacent panels. With T=1 and R=0, moffset
// advances by rows. Share the descriptor and its hazard delay.
__device__ __forceinline__ void issue_k_page(
    int8_t* lds, int slot, const int8_t* cache, int physical) {
    if (physical < 0) return;
    static_assert(kCentersPerPage == 32 && kHeadDim == 128);
    const auto desc = descriptor(cache + int64_t(physical) * kPageBytes);
    const uint32_t dst = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds)) + slot + 0x80000000u;
    asm volatile("s_nop 4\n\t"
                 "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n\t"
                 "matrix_load_128x16_b8 %0, %2, moffset:16 t lds"
                 :: "s"(desc), "s"(dst), "s"(dst + kPanelBytes) : "memory");
}

#pragma float_control(precise, on, push)
#pragma clang fp contract(off)

// BM256 keeps one maximum per query and panel until all four pages are ready.
using LaneMaxima = float[4];

__device__ __forceinline__ void collect_maxima(
    const Panel (&query)[4], const Panel (&keys)[kPanels], LaneMaxima (&maxima)[kPanels]) {
    #pragma unroll
    for (int t = 0; t < kPanels; ++t) {
        Accumulator dots[4]{};
        panel_dots(query, keys[t], dots);
        auto& h = maxima[t];
        #pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = max4(dots[i]);
        // Keep this panel's MMAC and max4 ahead of the next LDS wait.
        asm volatile("" :: "v"(h[0]), "v"(h[1]), "v"(h[2]), "v"(h[3]) : "memory");
    }
}

// All eight panels are independent within each XOR step. One delay
// before the batch covers the DPP input dependency for the whole group.
template<int Distance>
__device__ __forceinline__ void quad_max(LaneMaxima (&maxima)[kWaves][kPanels]) {
    static_assert(Distance == 1 || Distance == 2);
    asm volatile("s_nop 1");
    #pragma unroll
    for (int j = 0; j < kWaves; ++j) {
        #pragma unroll
        for (int t = 0; t < kPanels; ++t) {
            #pragma unroll
            for (int i = 0; i < 4 / Distance; ++i) {
                float& v = maxima[j][t][i];
                if constexpr (Distance == 1) {
                    asm volatile("v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                                 : "+v"(v));
                } else {
                    asm volatile("v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
                                 : "+v"(v));
                }
            }
        }
    }
}

// A K-first lane holds one D128 center per panel. Scale the two panel
// maxima together before the first DPP mixes centers with different scales.
__device__ __forceinline__ void restore_center_scales(
    LaneMaxima (&maxima)[kWaves][kPanels], const PageScale (&scales)[kWaves]) {
    static_assert(kPanels == 2);
    using Pair = float __attribute__((ext_vector_type(2)));
    #pragma unroll
    for (int j = 0; j < kWaves; ++j) {
        const Pair scale = {scales[j].panel[0], scales[j].panel[1]};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            Pair h = {maxima[j][0][i], maxima[j][1][i]};
            h *= scale;
            // Keep each packed result live until both products have rounded.
            asm volatile("" :: "v"(h));
            maxima[j][0][i] = h[0];
            maxima[j][1][i] = h[1];
        }
    }
}

// XOR 1 leaves two query pairs, then XOR 2 leaves one query per lane.
// Both permutations are independent across panels and pages.
__device__ __forceinline__ void reduce_quads(
    LaneMaxima (&maxima)[kWaves][kPanels], float (&values)[kWaves][kPanels], int lane) {
    quad_max<1>(maxima);

    #pragma unroll
    for (int j = 0; j < kWaves; ++j) {
        #pragma unroll
        for (int t = 0; t < kPanels; ++t) {
            auto& h = maxima[j][t];
            h[0] = (lane & 1) ? h[1] : h[0];
            h[1] = (lane & 1) ? h[3] : h[2];
            // Schedule both selects before the delay for the next DPP batch.
            asm volatile("" :: "v"(h[0]), "v"(h[1]));
        }
    }

    quad_max<2>(maxima);

    #pragma unroll
    for (int j = 0; j < kWaves; ++j) {
        #pragma unroll
        for (int t = 0; t < kPanels; ++t) {
            const auto& h = maxima[j][t];
            values[j][t] = (lane & 2) ? h[1] : h[0];
        }
    }
}

// D128 has already scaled the centers. Batch the cross-row exchanges
// for all four pages. Bit 4 selects a panel after the XOR 16 exchange.
template<int Rows>
__device__ __forceinline__ void finish_pages(
    float (&values)[kWaves][kPanels], int lane, int base, float alpha, float* out, uint32_t byte_offset) {
    reduce_head_groups(values, lane);
    // Keep the wave's row base in SGPRs. The per-lane byte offset
    // spans at most four rows and is invariant across K tiles.
    constexpr int kScorePageBytes = kBlocksPerPage * sizeof(float);
    float* dst = out + base;
    if (lane < 32 && (lane & 3) < Rows) {
        using Pair = float __attribute__((ext_vector_type(2)));
        #pragma unroll
        for (int j = 0; j < kWaves; j += 2) {
            Pair h = {values[j][0], values[j + 1][0]};
            h *= alpha;
            asm volatile("" :: "v"(h));
            asm volatile("global_store_dword %0, %1, %3 offset:%4\n\t"
                         "global_store_dword %0, %2, %3 offset:%5"
                         :: "v"(byte_offset), "v"(h[0]), "v"(h[1]), "s"(dst),
                            "n"(j * kScorePageBytes), "n"((j + 1) * kScorePageBytes) : "memory");
        }
    }
}

#pragma float_control(pop)

struct ActivePages {
    int begin;
    int end;
    bool empty;
};

// Pages without a rankable block may be unmapped. Clip before reading IDs.
__device__ __forceinline__ ActivePages clip_pages(int page_begin, int page_end, int init, int upper) {
    const int begin = max(page_begin, init / kBlocksPerPage);
    const int end = min(page_end, (upper + kBlocksPerPage - 1) / kBlocksPerPage);
    return {begin, end, begin >= end || upper <= init};
}

// A wave masks the same whole pages for all its rows. Combine both ends
// into one loop by skipping over the active pages. A fully masked split
// has no gap, even if its bounds lie entirely outside the active range.
template<int Rows, bool Single = false>
__device__ __forceinline__ void mask_inactive_pages(
    float* scores, int stride, int lane, int page_begin, int page_end, ActivePages active) {
    const int live = active.empty ? 0 : active.end - active.begin;
    const int masked = page_end - page_begin - live;
    if (masked == 0) return;

    // The output stride is a multiple of 32 floats and each page holds eight.
    constexpr int kVecsPerPage = kBlocksPerPage / 4;
    const int left = (active.begin - page_begin) * kVecsPerPage;
    #pragma unroll 1
    for (int i = lane; i < masked * kVecsPerPage; i += kWaveSize) {
        // Alternate the direction every two Q tiles so that concurrent
        // splits do not all write the same column of a long masked span.
        const int index = Single && (blockIdx.x & 2) ? masked * kVecsPerPage - 1 - i : i;
        const int vec = page_begin * kVecsPerPage + index + (index < left ? 0 : live * kVecsPerPage);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            using Vector = float __attribute__((ext_vector_type(4)));
            auto* dst = reinterpret_cast<Vector*>(scores + int64_t(r) * stride);
            const Vector blank = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            // These whole pages contain no candidate for TopK.
            if constexpr (Single) __builtin_nontemporal_store(blank, dst + vec);
            else dst[vec] = blank;
        }
    }
}

// A short or cross-request BM256 tile assigns each wave two
// adjacent pairs in turn. A pair can share K only inside one request.
__device__ __forceinline__ void score_paired_rows(
    const ScoreParams& p, int row_start, int page_begin, int page_end, int8_t* lds, int slot) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;
    const int addr = static_cast<int>(reinterpret_cast<uintptr_t>(lds)) + slot;
    #pragma unroll 1
    for (int r = 0; r < 4; ) {
        const int i = (r / 2 * kWaves + wave) * 2 + r % 2;
        if (i >= p.total_q - row_start) break;
        const int index = row_start + i;
        const auto row = query_row(p, index);
        const bool pair = (r & 1) == 0 && row.stop - index > 1;
        const int live = 1 + int(pair);
        r += live;
        if (page_begin == 0 && lane < live)
            p.visible_blocks[index + lane] = (row.position + lane) / kBlockTokens + 1;
        float* out = p.score + int64_t(index) * p.score_stride;
        const int last = (row.position + int(pair)) / kBlockTokens + 1 - p.local_blocks;
        const auto active = clip_pages(page_begin, page_end, p.init_blocks, last);
        if (!active.empty) {
            const auto* q = p.q + int64_t(index) * kPanelBytes;
            load_panel(lds, slot, q);
            // A singleton repeats a valid Q in the unused panel. Its lanes never store.
            load_panel(lds, slot + kPanelBytes, q + int(pair) * kPanelBytes);
        }
        if (pair) mask_inactive_pages<2>(out, p.score_stride, lane, page_begin, page_end, active);
        else mask_inactive_pages<1>(out, p.score_stride, lane, page_begin, page_end, active);
        if (active.empty) continue;

        const int offset = pair ? (lane & 1) : 0;
        const int upper = (row.position + offset) / kBlockTokens + 1 - p.local_blocks;
        float* lane_out = out + int64_t(offset) * p.score_stride;
        Panel query[2];
        wait_vm();
        read_page(addr, query[0], query[1]);
        wait_ds();

        // One lane per mapped page. Never touch forced-only or padding pages.
        const int* table = p.pages.ids + int64_t(row.request) * p.pages.width;
        #pragma unroll 1
        for (int base = active.begin; base < active.end; base += kWaveSize) {
            const int count = min(kWaveSize, active.end - base);
            int ids = -1;
            if (lane < count) {
                ids = table[base + lane];
                if (ids < 0 || ids >= p.pages.physical_pages) __builtin_trap();
            }
            #pragma unroll 1
            for (int t = 0; t < count; ++t) {
                const int id = __builtin_amdgcn_readlane(ids, t);
                issue_k_page(lds, slot, p.k_cache, id);
                const auto scale = center_scales(p, id, lane);
                Panel keys[kPanels];
                wait_vm();
                read_page(addr, keys[0], keys[1]);
                wait_ds();
                score_page(query, keys, scale, lane, (base + t) * kBlocksPerPage,
                           p.init_blocks, upper, p.alpha, lane_out, live);
            }
        }
    }
}

// A short or cross-request tile uses a private 4 KiB slot per wave.
// The page table, visible length and Q registers stay local to one query.
template<int Rows>
__device__ __forceinline__ void score_separate_rows(
    const ScoreParams& p, int row_start, int page_begin, int page_end, int8_t* lds, int slot) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;
    const int addr = static_cast<int>(reinterpret_cast<uintptr_t>(lds)) + slot;
    #pragma unroll 1
    for (int i = wave; i < Rows && i < p.total_q - row_start; i += kWaves) {
        const int index = row_start + i;
        const auto row = query_row(p, index);
        if (page_begin == 0 && lane == 0) p.visible_blocks[index] = row.visible;
        float* out = p.score + int64_t(index) * p.score_stride;
        const int upper = row.visible - p.local_blocks;
        const auto active = clip_pages(page_begin, page_end, p.init_blocks, upper);
        if (!active.empty) load_panel(lds, slot, p.q + int64_t(index) * kPanelBytes);
        mask_inactive_pages<1>(out, p.score_stride, lane, page_begin, page_end, active);
        if (active.empty) continue;

        Panel query[1];
        wait_vm();
        read_panel(addr, query[0]);
        wait_ds();
        for (int page = active.begin; page < active.end; ++page) {
            const int block = page * kBlocksPerPage;
            const int id = __builtin_amdgcn_readfirstlane(physical_page(p.pages, row.request, block));
            issue_k_page(lds, slot, p.k_cache, id);
            const auto scale = center_scales(p, id, lane);
            Panel keys[kPanels];
            wait_vm();
            read_page(addr, keys[0], keys[1]);
            wait_ds();
            score_page(query, keys, scale, lane, block, p.init_blocks, upper, p.alpha, out);
        }
    }
}

#endif  // __gfx938__

template<int BlockM, bool Single = false>
__global__ void stage1_prefill_fp8_gfx938(ScoreParams p, int per_split, int extra) {
#if defined(__gfx938__)
    static_assert(!Single || BlockM == 256);
    constexpr int kRows = BlockM / kQHeads;
    constexpr int kRowsPerWave = kRows / kWaves;
    static_assert(kRowsPerWave == 1 || kRowsPerWave == 2 || kRowsPerWave == 4);
    // For a single BM256 request with complete query tiles, schedule
    // the longer rows first on the last KV split.
    const bool reverse = Single && blockIdx.y + 1 == gridDim.y;
    const int row_tile = reverse ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
    const int row_start = row_tile * kRows;
    const int split = blockIdx.y;
    constexpr int kGroupPages = BlockM == 256 ? kWaves : 1;
    const int group_begin = split * per_split + min(split, extra);
    const int group_end = group_begin + per_split + (split < extra);
    const int page_begin = group_begin * kGroupPages;
    const int page_end = group_end * kGroupPages;
    const int lane = threadIdx.x % kWaveSize;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWaveSize);
    const int slot = wave * kPageBytes;
    __shared__ __align__(16) int8_t lds[kWaves * kPageBytes];
    const int lds_base = static_cast<int>(reinterpret_cast<uintptr_t>(lds));
    const int row = row_start + wave * kRowsPerWave;
    QueryRow first;
    if constexpr (Single) {
        // Skip speculative Q for splits past the live length in a padded
        // graph. Otherwise overlap the first Q pair with validation and clipping.
        const int start = p.offsets[0];
        const int stop = p.offsets[1];
        const int length = p.seq_lens[0];
        if (length > page_begin * kPageTokens) {
            const auto* q = p.q + int64_t(row) * kPanelBytes;
            load_panel(lds, slot, q);
            load_panel(lds, slot + kPanelBytes, q + kPanelBytes);
        }
        if (start != 0 || stop != p.total_q || length < p.total_q || length > p.max_kv_len) {
            __builtin_trap();
        }
        const int pos = length - (p.total_q - row_start);
        first = {0, int(unsigned(pos) / kBlockTokens) + 1, pos, p.total_q};
    } else {
        first = query_row(p, row_start);
        if (first.stop - row_start < kRows) {
            if constexpr (BlockM == 256) score_paired_rows(p, row_start, page_begin, page_end, lds, slot);
            else score_separate_rows<kRows>(p, row_start, page_begin, page_end, lds, slot);
            return;
        }
    }

    const int position = first.position;
    const int first_end = first.visible - p.local_blocks;
    const int last_end = (position + (kRows - 1)) / kBlockTokens + 1 - p.local_blocks;
    const int wave_pos = position + wave * kRowsPerWave;
    const auto active = clip_pages(page_begin, page_end, p.init_blocks, last_end);

    const auto* q = p.q + int64_t(row) * kPanelBytes;
    if (!Single && !active.empty) {
        load_panel(lds, slot, q);
        if constexpr (kRowsPerWave > 1) load_panel(lds, slot + kPanelBytes, q + kPanelBytes);
    }
    if (split == 0 && lane < kRowsPerWave) {
        p.visible_blocks[row + lane] = (wave_pos + lane) / kBlockTokens + 1;
    }
    float* scores = p.score + int64_t(row) * p.score_stride;
    mask_inactive_pages<kRowsPerWave, Single>(scores, p.score_stride, lane, page_begin, page_end, active);
    if (active.empty) return;

    const int begin = active.begin;
    const int end = active.end;
    const int group = lane % kRowsPerWave;
    const int upper = (wave_pos + group) / kBlockTokens + 1 - p.local_blocks;
    float* out = scores + int64_t(group) * p.score_stride;
    const uint32_t byte_offset = (group * p.score_stride + block_in_page(lane)) * sizeof(float);
    const int* table = p.pages.ids + int64_t(first.request) * p.pages.width;
    // One physical page ID per lane. Each four-page K tile advances four lanes.
    constexpr int kIdsPerBatch = kWaveSize;
    static_assert(kIdsPerBatch % kWaves == 0 && (kIdsPerBatch & (kIdsPerBatch - 1)) == 0);
    // The clipped range is nonempty. Repeating its last valid ID
    // keeps the gather uniform without reading unmapped padding.
    auto gather_ids = [&](int start) {
        const int page = start + lane;
        const int id = table[min(page, end - 1)];
        return page < end ? id : -1;
    };
    auto validate_ids = [&](int start, int id) {
        if (__any(start + lane < end && unsigned(id) >= unsigned(p.pages.physical_pages))) __builtin_trap();
    };

    // Start the page gather alongside Q. On BM256, issue the second
    // Q pair before checking the gathered IDs.
    int ids = gather_ids(begin);
    Panel query[kRowsPerWave];
    if constexpr (kRowsPerWave == 4) {
        wait_vm();
        read_page(lds_base + slot, query[0], query[1]);
        wait_ds();
        load_panel(lds, slot, q + 2 * kPanelBytes);
        load_panel(lds, slot + kPanelBytes, q + 3 * kPanelBytes);
    }
    validate_ids(begin, ids);
    wait_vm();
    if constexpr (kRowsPerWave == 4) read_page(lds_base + slot, query[2], query[3]);
    else if constexpr (kRowsPerWave == 2) read_page(lds_base + slot, query[0], query[1]);
    else read_panel(lds_base + slot, query[0]);
    wait_ds();
    issue_k_page(lds, slot, p.k_cache, __builtin_amdgcn_readlane(ids, wave));
    for (int chunk = begin, id_offset = 0; chunk < end; chunk += kWaves) {
        const int next_offset = (id_offset + kWaves) & (kIdsPerBatch - 1);
        int next_ids = ids;
        if (next_offset == 0) {
            next_ids = gather_ids(chunk + kWaves);
            validate_ids(chunk + kWaves, next_ids);
        }
        const int next = __builtin_amdgcn_readlane(next_ids, next_offset + wave);
        // BM256 batches every group of four mapped pages, even
        // when the first or last page contains forced blocks.
        const bool full = chunk + kWaves <= end &&
            (BlockM == 256 || (chunk * kBlocksPerPage >= p.init_blocks &&
                              (chunk + kWaves) * kBlocksPerPage <= first_end));
        // Wait for K after preparing the next ID and the current mask.
        wait_vm();
        asm volatile("s_barrier" ::: "memory");
        if (full) {
            float values[kWaves][kPanels];
            PageScale scales[kWaves];
            LaneMaxima maxima[kWaves][kPanels];
            // Alternate VGPRs so the next LDS read overlaps the current page's MMAC.
            Panel keys[2][kPanels];
            read_page(lds_base, keys[0][0], keys[0][1]);
            if constexpr (BlockM == 256) {
                // Issue scale reads while the first page is in flight.
                #pragma unroll
                for (int j = 0; j < kWaves; ++j) {
                    const int id = __builtin_amdgcn_readlane(ids, id_offset + j);
                    scales[j] = center_scales(p, id, lane);
                }
            }
            #pragma unroll
            for (int j = 0; j < kWaves; ++j) {
                if constexpr (BlockM != 256) {
                    const int id = __builtin_amdgcn_readlane(ids, id_offset + j);
                    scales[j] = center_scales(p, id, lane);
                }
                wait_ds();
                if (j == kWaves - 1) {
                    // All waves must finish their last LDS read before the next MLS.
                    asm volatile("s_barrier" ::: "memory");
                    if constexpr (BlockM != 256) issue_k_page(lds, slot, p.k_cache, next);
                } else {
                    auto& next_keys = keys[(j + 1) % 2];
                    read_page(lds_base + (j + 1) * kPageBytes, next_keys[0], next_keys[1]);
                }
                if constexpr (kRowsPerWave == 4) {
                    collect_maxima(query, keys[j % 2], maxima[j]);
                } else {
                    local_max(query, keys[j % 2], scales[j], values[j], lane);
                }
            }
            if constexpr (BlockM == 256) {
                // Drain the scale loads before the next MLS. Its latency
                // overlaps the scale products, DPP and cross-row reduction.
                __builtin_amdgcn_s_waitcnt(0x70);  // vmcnt(0) lgkmcnt(0)
                issue_k_page(lds, slot, p.k_cache, next);
                restore_center_scales(maxima, scales);
                reduce_quads(maxima, values, lane);
            }
            finish_pages<kRowsPerWave>(
                values, lane, chunk * kBlocksPerPage, p.alpha, scores, byte_offset);
        } else {
            #pragma unroll
            for (int j = 0; j < kWaves; ++j) {
                if (chunk + j >= end) break;
                const int id = __builtin_amdgcn_readlane(ids, id_offset + j);
                const auto scale = center_scales(p, id, lane);
                Panel keys[kPanels];
                read_page(lds_base + j * kPageBytes, keys[0], keys[1]);
                wait_ds();
                score_page(query, keys, scale, lane, (chunk + j) * kBlocksPerPage,
                           p.init_blocks, upper, p.alpha, out);
            }
            __syncthreads();
            issue_k_page(lds, slot, p.k_cache, next);
        }
        ids = next_ids;
        id_offset = next_offset;
    }

    // Sixteen consecutive queries can differ by at most one visible
    // block. After clipping, only the first and last pages need repair.
    // The same lane writes the score and its mask. A short final group
    // already checked the upper bound in score_page.
    if constexpr (BlockM == 256) {
        static_assert(kRows == kBlockTokens && kRowsPerWave == kCentersPerBlock);
        if (end - begin >= kWaves && begin * kBlocksPerPage < p.init_blocks) {
            const int b = begin * kBlocksPerPage + block_in_page(lane);
            if (lane < kWaveSize / 2 && b < p.init_blocks) out[b] = -INFINITY;
        }
        if ((end - begin) % kWaves == 0 && end * kBlocksPerPage > first_end) {
            const int b = (end - 1) * kBlocksPerPage + block_in_page(lane);
            if (lane < kWaveSize / 2 && b >= upper) out[b] = -INFINITY;
        }
    }
#else
    __builtin_trap();
#endif
}

}  // namespace

void launch_prefill_fp8(const ScoreParams& params, int block_m, int splits, hipStream_t stream) {
    const int rows = block_m / kQHeads;
    const dim3 grid((params.total_q - 1) / rows + 1, splits);
    // The score stride is padded to 32 blocks. BM256 divides the page
    // range in groups of four, the smaller tiles in individual pages.
    const int groups = params.score_stride / kBlocksPerPage / (block_m == 256 ? kWaves : 1);
    const int per_split = groups / splits;
    const int extra = groups % splits;
    if (block_m == 256) {
        if (params.batch == 1 && params.total_q % rows == 0) {
            stage1_prefill_fp8_gfx938<256, true><<<grid, kThreads, 0, stream>>>(params, per_split, extra);
            return;
        }
        stage1_prefill_fp8_gfx938<256><<<grid, kThreads, 0, stream>>>(params, per_split, extra);
    } else if (block_m == 128) {
        stage1_prefill_fp8_gfx938<128><<<grid, kThreads, 0, stream>>>(params, per_split, extra);
    } else {
        stage1_prefill_fp8_gfx938<64><<<grid, kThreads, 0, stream>>>(params, per_split, extra);
    }
}

}  // namespace msa2_stage1
