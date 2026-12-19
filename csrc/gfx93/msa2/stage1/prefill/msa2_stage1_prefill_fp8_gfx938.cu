#include "../common/msa2_stage1_score.cuh"

namespace msa2_stage1 {
namespace {

#if defined(__gfx938__)

template<int ScaleDim>
__device__ __forceinline__ PageScale<ScaleDim> prefill_scale(const ScoreParams& p, int id, int lane) {
    if constexpr (ScaleDim == 128) {
        return center_scales(p, id, lane);
    } else {
        // Keep the page address in SGPRs and the lane offset invariant.
        const float* base = p.k_scale + int64_t(id) * kBlocksPerPage;
        asm("" : "+s"(base));
        using GlobalFloat = const float __attribute__((address_space(1)));
        return {((GlobalFloat*)base)[q_first_block(lane)]};
    }
}

#pragma float_control(precise, on, push)
#pragma clang fp contract(off)

// BM256 keeps one maximum per query and panel until all four pages are ready.
using LaneMaxima = float[4];

template<int ScaleDim>
__device__ __forceinline__ void collect_maxima(
    const Panel (&query)[4], const Panel (&keys)[kPanels], LaneMaxima (&maxima)[kPanels]) {
    #pragma unroll
    for (int t = 0; t < kPanels; ++t) {
        Accumulator dots[4]{};
        panel_dots<ScaleDim == 128>(query, keys[t], dots);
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
    LaneMaxima (&maxima)[kWaves][kPanels], const PageScale<128> (&scales)[kWaves]) {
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

template<int ScaleDim, int Rows>
__device__ __forceinline__ void score_edge_page(
    const Panel (&query)[Rows], const Panel (&keys)[kPanels], const PageScale<ScaleDim>& scale,
    int lane, int block, int init, int end, float alpha, float* output) {
    if constexpr (ScaleDim == 128) {
        score_page(query, keys, scale, lane, block, init, end, alpha, output);
    } else {
        float values[kPanels];
        local_max<false>(query, keys, scale, values, lane);
        const float best = finish_q_first(values[0], values[1]);
        asm volatile("" :: "v"(scale.block));
        if ((lane & 8) == 0 && (lane & 3) < Rows) {
            const int b = block + q_first_block(lane);
            output[b] = (b >= init && b < end) ? restore_scale(best, scale.block) * alpha : -INFINITY;
        }
    }
}

// D128 has already scaled the centers. Batch the cross-row exchanges
// for all four pages. Bit 4 selects a panel after the XOR 16 exchange.
template<int Rows>
__device__ __forceinline__ void finish_k_first_pages(
    float (&values)[kWaves][kPanels], int lane, int base, float alpha, float* out) {
    reduce_head_groups(values, lane);
    if (lane < 32 && (lane & 3) < Rows) {
        using Pair = float __attribute__((ext_vector_type(2)));
        #pragma unroll
        for (int j = 0; j < kWaves; j += 2) {
            Pair h = {values[j][0], values[j + 1][0]};
            h *= alpha;
            asm volatile("" :: "v"(h));
            out[base + j * kBlocksPerPage] = h[0];
            out[base + (j + 1) * kBlocksPerPage] = h[1];
        }
    }
}

// Interleave four independent pages to leave enough work between
// dependent DPP instructions. D512 restores each block scale at writeback.
template<int N, int Rows>
__device__ __forceinline__ void finish_q_first_pages(
    float (&values)[N][kPanels], const PageScale<512> (&scales)[N], int lane, int base, float alpha, float* out) {
    static_assert(N == 4 && kPanels == 2);
    asm volatile("s_nop 1\n\t"
        "v_max_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %1, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %2, %2, %2 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %0, %4, %4 row_ror:4 row_mask:0xf bank_mask:0xa\n\t"
        "v_max_f32_dpp %1, %5, %5 row_ror:4 row_mask:0xf bank_mask:0xa\n\t"
        "v_max_f32_dpp %2, %6, %6 row_ror:4 row_mask:0xf bank_mask:0xa\n\t"
        "v_max_f32_dpp %3, %7, %7 row_ror:4 row_mask:0xf bank_mask:0xa\n\t"
        "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %1, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %2, %2, %2 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
        : "+&v"(values[0][0]), "+&v"(values[1][0]), "+&v"(values[2][0]), "+&v"(values[3][0])
        : "v"(values[0][1]), "v"(values[1][1]), "v"(values[2][1]), "v"(values[3][1]));
    // Resolve the four scale loads together before masking the writer lanes.
    asm volatile("" :: "v"(scales[0].block), "v"(scales[1].block), "v"(scales[2].block), "v"(scales[3].block));
    if ((lane & 8) == 0 && (lane & 3) < Rows) {
        using Pair = float __attribute__((ext_vector_type(2)));
        #pragma unroll
        for (int j = 0; j < N; j += 2) {
            const Pair h = {values[j][0], values[j + 1][0]};
            const Pair scale = {scales[j].block, scales[j + 1].block};
            Pair result = h * scale;
            asm volatile("" :: "v"(result));
            result *= alpha;
            out[base + j * kBlocksPerPage] = result[0];
            out[base + (j + 1) * kBlocksPerPage] = result[1];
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
template<int Rows>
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
        const int vec = page_begin * kVecsPerPage + i + (i < left ? 0 : live * kVecsPerPage);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            auto* dst = reinterpret_cast<float4*>(scores + int64_t(r) * stride);
            dst[vec] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        }
    }
}

// A short or cross-request D128 BM256 tile assigns each wave two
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
                issue_page(lds, slot, p.k_cache, id);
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
template<int Rows, int ScaleDim>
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
            issue_page(lds, slot, p.k_cache, id);
            const auto scale = prefill_scale<ScaleDim>(p, id, lane);
            Panel keys[kPanels];
            wait_vm();
            read_page(addr, keys[0], keys[1]);
            wait_ds();
            score_edge_page(query, keys, scale, lane, block, p.init_blocks, upper, p.alpha, out);
        }
    }
}

#endif  // __gfx938__

template<int BlockM, int ScaleDim>
__global__ void stage1_prefill_fp8_gfx938(ScoreParams p) {
#if defined(__gfx938__)
    constexpr bool kD128Tile = BlockM == 256 && ScaleDim == 128;
    constexpr int kRows = BlockM / kQHeads;
    constexpr int kRowsPerWave = kRows / kWaves;
    static_assert(kRowsPerWave == 1 || kRowsPerWave == 2 || kRowsPerWave == 4);
    const int row_start = blockIdx.x * kRows;
    const int pages = p.score_stride / kBlocksPerPage;
    const int split = blockIdx.y;
    // BM256 is only selected for >= 4 pages per split. The score stride
    // is padded to 32 blocks, so a group of four pages divides it exactly.
    constexpr int kGroupPages = BlockM == 256 ? kWaves : 1;
    const int groups = pages / kGroupPages;
    const int per_split = groups / gridDim.y;
    const int extra = groups % gridDim.y;
    const int group_begin = split * per_split + min(split, extra);
    const int group_end = group_begin + per_split + (split < extra);
    const int page_begin = group_begin * kGroupPages;
    const int page_end = group_end * kGroupPages;
    const int lane = threadIdx.x % kWaveSize;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWaveSize);
    const int slot = wave * kPageBytes;
    __shared__ __align__(16) int8_t lds[kWaves * kPageBytes];
    const int lds_base = static_cast<int>(reinterpret_cast<uintptr_t>(lds));
    const QueryRow first = query_row(p, row_start);
    if (first.stop - row_start < kRows) {
        if constexpr (kD128Tile) score_paired_rows(p, row_start, page_begin, page_end, lds, slot);
        else score_separate_rows<kRows, ScaleDim>(p, row_start, page_begin, page_end, lds, slot);
        return;
    }

    const int position = first.position;
    const int first_end = first.visible - p.local_blocks;
    const int last_end = (position + (kRows - 1)) / kBlockTokens + 1 - p.local_blocks;
    const int row = row_start + wave * kRowsPerWave;
    const int wave_pos = position + wave * kRowsPerWave;
    const auto active = clip_pages(page_begin, page_end, p.init_blocks, last_end);

    // Overlap the first Q load with visible counts and whole-page masking.
    const auto* q = p.q + int64_t(row) * kPanelBytes;
    if (!active.empty) {
        load_panel(lds, slot, q);
        if constexpr (kRowsPerWave > 1) load_panel(lds, slot + kPanelBytes, q + kPanelBytes);
    }
    if (split == 0 && lane < kRowsPerWave) {
        p.visible_blocks[row + lane] = (wave_pos + lane) / kBlockTokens + 1;
    }
    float* scores = p.score + int64_t(row) * p.score_stride;
    mask_inactive_pages<kRowsPerWave>(scores, p.score_stride, lane, page_begin, page_end, active);
    if (active.empty) return;

    const int begin = active.begin;
    const int end = active.end;
    const int group = lane % kRowsPerWave;
    const int upper = (wave_pos + group) / kBlockTokens + 1 - p.local_blocks;
    float* out = scores + int64_t(group) * p.score_stride;
    float* lane_out = out + (ScaleDim == 128 ? block_in_page(lane) : q_first_block(lane));
    const int* table = p.pages.ids + int64_t(first.request) * p.pages.width;
    // One physical page ID per lane. Each four-page K tile advances four lanes.
    constexpr int kIdsPerBatch = kWaveSize;
    static_assert(kIdsPerBatch % kWaves == 0 && (kIdsPerBatch & (kIdsPerBatch - 1)) == 0);
    auto read_ids = [&](int start) {
        const int page = start + lane;
        if (page >= end) return -1;
        const int id = table[page];
        if (id < 0 || id >= p.pages.physical_pages) __builtin_trap();
        return id;
    };

    // Each wave has 4 KiB of LDS. BM256 needs two pairs of Q rows.
    Panel query[kRowsPerWave];
    if constexpr (kRowsPerWave == 4) {
        wait_vm();
        read_page(lds_base + slot, query[0], query[1]);
        wait_ds();
        load_panel(lds, slot, q + 2 * kPanelBytes);
        load_panel(lds, slot + kPanelBytes, q + 3 * kPanelBytes);
    }
    // Read the first batch of page IDs while the last Q load is in flight.
    int ids = read_ids(begin);
    wait_vm();
    if constexpr (kRowsPerWave == 4) read_page(lds_base + slot, query[2], query[3]);
    else if constexpr (kRowsPerWave == 2) read_page(lds_base + slot, query[0], query[1]);
    else read_panel(lds_base + slot, query[0]);
    wait_ds();
    issue_page(lds, slot, p.k_cache, __builtin_amdgcn_readlane(ids, wave));
    for (int chunk = begin; chunk < end; chunk += kWaves) {
        wait_vm();
        __syncthreads();
        const int id_offset = (chunk - begin) & (kIdsPerBatch - 1);
        const int next_offset = (id_offset + kWaves) & (kIdsPerBatch - 1);
        const int next_ids = next_offset == 0 ? read_ids(chunk + kWaves) : ids;
        const int next = __builtin_amdgcn_readlane(next_ids, next_offset + wave);
        const bool full = chunk + kWaves <= end && chunk * kBlocksPerPage >= p.init_blocks &&
                          (chunk + kWaves) * kBlocksPerPage <= first_end;
        if (full) {
            float values[kWaves][kPanels];
            PageScale<ScaleDim> scales[kWaves];
            LaneMaxima maxima[kWaves][kPanels];
            // Alternate VGPRs so the next LDS read overlaps the current page's MMAC.
            Panel keys[2][kPanels];
            read_page(lds_base, keys[0][0], keys[0][1]);
            if constexpr (BlockM == 256) {
                // Issue scale reads while the first page is in flight.
                #pragma unroll
                for (int j = 0; j < kWaves; ++j) {
                    const int id = __builtin_amdgcn_readlane(ids, id_offset + j);
                    scales[j] = prefill_scale<ScaleDim>(p, id, lane);
                }
            }
            #pragma unroll
            for (int j = 0; j < kWaves; ++j) {
                if constexpr (BlockM != 256) {
                    const int id = __builtin_amdgcn_readlane(ids, id_offset + j);
                    scales[j] = prefill_scale<ScaleDim>(p, id, lane);
                }
                wait_ds();
                if (j == kWaves - 1) {
                    // All waves must finish their last LDS read before the next MLS.
                    asm volatile("s_barrier" ::: "memory");
                    if constexpr (BlockM != 256) issue_page(lds, slot, p.k_cache, next);
                } else {
                    auto& next_keys = keys[(j + 1) % 2];
                    read_page(lds_base + (j + 1) * kPageBytes, next_keys[0], next_keys[1]);
                }
                if constexpr (kRowsPerWave == 4) {
                    collect_maxima<ScaleDim>(query, keys[j % 2], maxima[j]);
                } else {
                    local_max<ScaleDim == 128>(query, keys[j % 2], scales[j], values[j], lane);
                }
            }
            if constexpr (BlockM == 256) {
                // Consume all scale loads before issuing the next K tile.
                // The DPP and cross-row reductions overlap that tile's MLS.
                if constexpr (ScaleDim == 128) {
                    restore_center_scales(maxima, scales);
                } else {
                    asm volatile("" :: "v"(scales[0].block), "v"(scales[1].block),
                                       "v"(scales[2].block), "v"(scales[3].block) : "memory");
                }
                issue_page(lds, slot, p.k_cache, next);
            }
            if constexpr (kRowsPerWave == 4) reduce_quads(maxima, values, lane);
            if constexpr (ScaleDim == 128) {
                finish_k_first_pages<kRowsPerWave>(values, lane, chunk * kBlocksPerPage, p.alpha, lane_out);
            } else {
                finish_q_first_pages<kWaves, kRowsPerWave>(
                    values, scales, lane, chunk * kBlocksPerPage, p.alpha, lane_out);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < kWaves; ++j) {
                if (chunk + j >= end) break;
                const int id = __builtin_amdgcn_readlane(ids, id_offset + j);
                const auto scale = prefill_scale<ScaleDim>(p, id, lane);
                Panel keys[kPanels];
                read_page(lds_base + j * kPageBytes, keys[0], keys[1]);
                wait_ds();
                score_edge_page(query, keys, scale, lane, (chunk + j) * kBlocksPerPage,
                                p.init_blocks, upper, p.alpha, out);
            }
            __syncthreads();
            issue_page(lds, slot, p.k_cache, next);
        }
        ids = next_ids;
    }
#else
    __builtin_trap();
#endif
}

template<int ScaleDim>
void launch_prefill(const ScoreParams& params, int block_m, int splits, hipStream_t stream) {
    const int rows = block_m / kQHeads;
    const dim3 grid((params.total_q - 1) / rows + 1, splits);
    if (block_m == 256) {
        stage1_prefill_fp8_gfx938<256, ScaleDim><<<grid, kThreads, 0, stream>>>(params);
    } else if (block_m == 128) {
        stage1_prefill_fp8_gfx938<128, ScaleDim><<<grid, kThreads, 0, stream>>>(params);
    } else {
        stage1_prefill_fp8_gfx938<64, ScaleDim><<<grid, kThreads, 0, stream>>>(params);
    }
}

}  // namespace

void launch_prefill_fp8(
    const ScoreParams& params, int block_m, int splits, int scale_dim, hipStream_t stream) {
    if (scale_dim == 128) {
        launch_prefill<128>(params, block_m, splits, stream);
    } else {
        launch_prefill<512>(params, block_m, splits, stream);
    }
}

}  // namespace msa2_stage1
