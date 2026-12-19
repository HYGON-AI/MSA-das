#pragma once

#include <math.h>

#include "msa2_stage1_common.cuh"
#include "numeric_types.h"
#include "intrinsic_mls_ds_b8.h"

namespace msa2_stage1 {

#if defined(__gfx938__)

using Accumulator = float __attribute__((ext_vector_type(4)));

struct QueryRow {
    int request;
    int visible;
    int position;
    int stop;
};

__device__ __forceinline__ QueryRow query_row(const ScoreParams& p, int row) {
    int request = 0;
    int end = p.batch;
    while (request + 1 < end) {
        const int middle = request + (end - request) / 2;
        if (p.offsets[middle] <= row) {
            request = middle;
        } else {
            end = middle;
        }
    }
    const int start = p.offsets[request];
    const int stop = p.offsets[request + 1];
    const int length = p.seq_lens[request];
    if (start < 0 || start > row || stop <= row || stop > p.total_q ||
        length < stop - start || length > p.max_kv_len) {
        __builtin_trap();
    }
    // Bottom-right causal alignment. The final visible block is forced.
    const int position = length - (stop - row);
    return {request, position / kBlockTokens + 1, position, stop};
}

constexpr int kSteps = kHeadDim / 32;
constexpr int kPanels = kBlocksPerPage / kBlocksPerTile;
constexpr int kPanelBytes = kQHeads * kHeadDim;
constexpr int kPageBytes = kCentersPerPage * kHeadDim;
static_assert(kBlocksPerTile * kCentersPerBlock == kQHeads);
static_assert(kPageBytes == 4096 && kPanelBytes == 2048);

__device__ __forceinline__ vec4_uint descriptor(const int8_t* src) {
    const uint64_t addr = reinterpret_cast<uint64_t>(src);
    return {uint32_t(addr), uint32_t(addr >> 32) & 0xffffu, kHeadDim, 0};
}

__device__ __forceinline__ void load_panel(int8_t* lds, int slot, const int8_t* src) {
    inline_matrix_load_128x16_b8_lds_trans<0, 1>(lds, descriptor(src), slot, 0);
}

// matrix_load_128x16_b8 and transposed DS reads return the four
// 8-byte D32 fragments for each lane in MMAC operand order.
struct Panel {
    union_vec16_fp8 half[2];
};

// Both reads set m0 with s_add_u32, which also overwrites SCC. A branch
// guarding the next K load must not reuse a comparison across this asm.
__device__ __forceinline__ void read_panel(int slot, Panel& p) {
    asm volatile(
        "s_add_u32 m0, %2, 0x80000000\n\t"
        "s_nop 0\n\t"
        "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %1, m0 offset:1024 element:0x1 row:0x3 col:0x1 alt:0x0\n"
        : "=v"(p.half[0].i32x4), "=v"(p.half[1].i32x4)
        : "s"(slot) : "m0", "scc", "memory");
}

// Two groups of 16 rows, both D64 halves, sharing a single m0 setup.
__device__ __forceinline__ void read_page(int slot, Panel& lo, Panel& hi) {
    asm volatile(
        "s_add_u32 m0, %4, 0x80000000\n\t"
        "s_nop 0\n\t"
        "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %1, m0 offset:1024 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %2, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %3, m0 offset:3072 element:0x1 row:0x3 col:0x1 alt:0x0\n"
        : "=v"(lo.half[0].i32x4), "=v"(lo.half[1].i32x4),
          "=v"(hi.half[0].i32x4), "=v"(hi.half[1].i32x4)
        : "s"(slot) : "m0", "scc", "memory");
}

__device__ __forceinline__ void wait_vm() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

__device__ __forceinline__ void wait_ds() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

#pragma float_control(precise, on, push)
#pragma clang fp contract(off)

__device__ __forceinline__ float max2(float a, float b) {
    float v;
    asm("v_max_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
    return v;
}

__device__ __forceinline__ float max4(Accumulator a) {
    float v;
    asm("v_max3_f32 %0, %1, %2, %3" : "=v"(v) : "v"(a[0]), "v"(a[1]), "v"(a[2]));
    return max2(v, a[3]);
}

// A K-first lane holds four heads for one center. The same lane in
// panel 1 owns the center 16 slots later. D512 needs just the output scale.
template<int ScaleDim> struct PageScale;
template<> struct PageScale<128> { float panel[kPanels]; };
template<> struct PageScale<512> { float block; };

__device__ __forceinline__ PageScale<128> center_scales(const ScoreParams& p, int id, int lane) {
    const float* base = p.k_scale + int64_t(id) * kCentersPerPage;
    asm("" : "+s"(base));
    using GlobalFloat = const float __attribute__((address_space(1)));
    auto* scales = (GlobalFloat*)base;
    return {{scales[lane & 15], scales[16 + (lane & 15)]}};
}

// Keep the FP32 rounding of best * scale before applying alpha under fast math.
__device__ __forceinline__ float restore_scale(float best, float scale) {
    float out;
    asm("v_mul_f32 %0, %1, %2" : "=v"(out) : "v"(best), "v"(scale));
    return out;
}

// Reduce a lane, then four adjacent lanes. Only positive scales may
// move past a max, and only over values that share that scale.
template<int ScaleDim, int Rows>
__device__ __forceinline__ float reduce_centers(
    const Accumulator (&dots)[Rows], const PageScale<ScaleDim>& scale, int panel, int lane) {
    static_assert(Rows == 1 || Rows == 2 || Rows == 4);
    float h[Rows];
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        h[i] = max4(dots[i]);
        if constexpr (ScaleDim == 128) h[i] = restore_scale(h[i], scale.panel[panel]);
    }
    if constexpr (Rows == 4) {
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_max_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_max_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_max_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(h[0]), "+v"(h[1]), "+v"(h[2]), "+v"(h[3]));
    } else if constexpr (Rows == 2) {
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_max_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(h[0]), "+v"(h[1]));
    } else {
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(h[0]));
    }
    if constexpr (Rows >= 2) h[0] = (lane & 1) ? h[1] : h[0];
    if constexpr (Rows == 4) {
        h[1] = (lane & 1) ? h[3] : h[2];
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "v_max_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(h[0]), "+v"(h[1]));
        h[0] = (lane & 2) ? h[1] : h[0];
    } else {
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(h[0]));
    }
    return h[0];
}

// Lane bits [4:2] select an output block, bits [1:0] select its query.
__device__ __forceinline__ int block_in_page(int lane) {
    return (lane / kCentersPerBlock) % kBlocksPerPage;
}

template<bool KFirst, int Rows>
__device__ __forceinline__ void panel_dots(
    const Panel (&query)[Rows], const Panel& key, Accumulator (&dots)[Rows]) {
    #pragma unroll
    for (int step = 0; step < kSteps; ++step) {
        #pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const auto q = query[i].half[step / 2].i8x8[step % 2];
            const auto k = key.half[step / 2].i8x8[step % 2];
            dots[i] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                KFirst ? k : q, KFirst ? q : k, dots[i], true, false);
        }
    }
}

template<bool KFirst, int ScaleDim, int Rows>
__device__ __forceinline__ void local_max(
    const Panel (&query)[Rows], const Panel (&keys)[kPanels], const PageScale<ScaleDim>& scale,
    float (&values)[kPanels], int lane) {
    static_assert(KFirst || ScaleDim == 512);
    #pragma unroll
    for (int t = 0; t < kPanels; ++t) {
        Accumulator dots[Rows]{};
        panel_dots<KFirst>(query, keys[t], dots);
        values[t] = reduce_centers(dots, scale, t, lane);
    }
}

// D512 Prefill and grouped Decode use Q first and lit=1. Each lane holds one head's scores for four centers.
// The 16 heads stay in one DPP row. Bits [5:4] select a block within a
// panel, bit 2 selects the panel, bits [1:0] select the query.
__device__ __forceinline__ int q_first_block(int lane) {
    static_assert(kQHeads == 16 && kCentersPerBlock == 4 && kBlocksPerPage == 8);
    return (lane >> 4) + (lane & 4);
}

// The remaining head groups are four lanes apart. Rotate by four and
// merge the high panel into odd banks, then rotate by eight. Bit 3 is
// redundant in the result so only lanes with that bit clear write scores.
__device__ __forceinline__ float finish_q_first(float lo, float hi) {
    asm volatile("s_nop 1\n\t"
                 "v_max_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf\n\t"
                 "v_max_f32_dpp %0, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xa\n"
                 : "+&v"(lo) : "v"(hi));
    asm volatile("s_nop 1\n\tv_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf\n"
                 : "+v"(lo));
    return lo;
}

// K-first MMAC leaves four head groups per center. Bit 4 chooses
// which panel to keep. Its partner sends only the complementary panel.
// Issue each exchange across all pages before consuming its result.
template<int N>
__device__ __forceinline__ void reduce_head_groups(float (&values)[N][kPanels], int lane) {
    float other[N], picked[N], opposite[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const float send = (lane & 16) ? values[j][0] : values[j][1];
        const int bits = __builtin_amdgcn_ds_swizzle(__float_as_int(send), 0x1f | (16 << 10));
        other[j] = __int_as_float(bits);
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const float keep = (lane & 16) ? values[j][1] : values[j][0];
        picked[j] = max2(keep, other[j]);
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const int bits = __builtin_amdgcn_ds_bpermute((lane ^ 32) * 4, __float_as_int(picked[j]));
        opposite[j] = __int_as_float(bits);
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) values[j][0] = max2(picked[j], opposite[j]);
}

// K-first, one page for Decode / Verify or a D128 Prefill edge.
template<int ScaleDim, int Rows>
__device__ __forceinline__ void score_page(
    const Panel (&query)[Rows], const Panel (&keys)[kPanels], const PageScale<ScaleDim>& scale,
    int lane, int block, int init, int end, float alpha, float* output, int live_rows = Rows) {
    static_assert(kPanels == 2 && kCentersPerBlock == 4 && kBlocksPerPage == 8);
    float values[1][kPanels];
    local_max<true>(query, keys, scale, values[0], lane);
    reduce_head_groups(values, lane);
    const float best = values[0][0];
    // Require the scale before masking writer lanes. Otherwise AICC emits
    // an extra vmcnt(0) between the score store and the next page read.
    if constexpr (ScaleDim == 512) asm volatile("" :: "v"(scale.block));
    if (lane < 32 && (lane & 3) < live_rows) {
        const int b = block + block_in_page(lane);
        float result = best;
        if constexpr (ScaleDim == 512) result = restore_scale(best, scale.block);
        output[b] = (b >= init && b < end) ? result * alpha : -INFINITY;
    }
}

#pragma float_control(pop)

template<int Rows>
__device__ __forceinline__ void load_queries(
    int8_t* lds, int slot, const int8_t* src, Panel (&query)[Rows]) {
    const int addr = static_cast<int>(reinterpret_cast<uintptr_t>(lds)) + slot;
    #pragma unroll
    for (int i = 0; i < Rows; i += 2) {
        load_panel(lds, slot, src + i * kPanelBytes);
        if constexpr (Rows > 1) {
            load_panel(lds, slot + kPanelBytes, src + (i + 1) * kPanelBytes);
        }
        wait_vm();
        if constexpr (Rows > 1) read_page(addr, query[i], query[i + 1]);
        else read_panel(addr, query[i]);
        wait_ds();
    }
}

__device__ __forceinline__ void issue_page(
    int8_t* lds, int slot, const int8_t* cache, int physical) {
    if (physical < 0) return;
    const auto* src = cache + int64_t(physical) * kPageBytes;
    load_panel(lds, slot, src);
    load_panel(lds, slot + kPanelBytes, src + kPanelBytes);
}

__device__ __forceinline__ void mask_pages(float* scores, int lane, int begin, int end) {
    for (int b = begin * kBlocksPerPage + lane; b < end * kBlocksPerPage; b += kWaveSize) {
        scores[b] = -INFINITY;
    }
}

#endif  // __gfx938__

}  // namespace msa2_stage1
