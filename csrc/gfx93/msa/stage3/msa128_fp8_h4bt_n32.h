#pragma once
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/intrinsic_mls_ds.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/intrinsic_mls_ds_b8.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/wait.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/numeric_types.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/fwd/utils.h"

// MSA128 Stage3 FP8 64:4 helpers. QK gemm, PV gemm, P pack, O store all live here.
// Pipeline copied from qk/pv_gemm_msa128_h4bt_n32_ss_topk2048_fast.
// Register / LDS layout is the dense FP8 MLA tp8 set:
//   Q: matrix_load_128x16_b8 + DS_READ_MATRIX_64x16_B8(trans)
//   K: matrix_load_64x32_b8 + DS_READ_MATRIX_64x16_B8(trans), rearrange 0x40000
//   V: matrix_load_64x32_b8 + DS_READ_MATRIX_32x32_B8_ALT2, rearrange 0x20000
//   MMA: mmac_4interleave_b8 (fp8 16x16x32)
// K/V are MLS, not per-token buffer_load. Do not use for 64:1.

union msa128_fp8_p8 {
    int32_t i32[2];
    vec8_int8 i8x8;
};

__forceinline__ __device__ int msa128_fp8_n_valid_prefix(const int* index_warp, int off) {
    // All 64 lanes enter with the same 32-index window. Each half-wave
    // reads it once; the lower ballot locates the first invalid entry.
    unsigned int invalid = static_cast<unsigned int>(
        __ballot(index_warp[off + (threadIdx.x & 31)] < 0));
    return invalid ? __ffs(invalid) - 1 : 32;
}

// Register-resident group metadata.
//
// A 32-token group needs exactly two numbers: idx0 (first token = the MLS base
// address) and n_valid (valid prefix length = the nm_filter and the S column
// mask). 2048 topk tokens / 32 = 64 groups = one wave, so lane g can own group
// g and the main loop reads it back with readlane. Nothing stays in LDS and
// vmcnt counts only K/V MLS loads, which is what makes vmcnt(1) meaningful.
//
// A splitkv CTA walks one partition, so it only builds the groups in
// [group_base, group_base + group_count). group_count must be <= 64; with
// topk 2048 and kBlockN 64 the dispatch gives 64/32/16/8 for 1/2/4/8 splits.
struct Msa128Fp8GroupMeta {
    int idx0;                      // lane g: first token of group group_base+g
    int n_valid;                   // lane g: valid prefix length, 0..32
    unsigned long long full_mask;  // bit g: group group_base+g has all 32 valid
    int group_base;

    __forceinline__ __device__ int idx0_of(int group) const {
        return __builtin_amdgcn_readlane(idx0, group - group_base);
    }

    __forceinline__ __device__ int nvalid_of(int group) const {
        return __builtin_amdgcn_readlane(n_valid, group - group_base);
    }

    __forceinline__ __device__ int nm_filter_of(int group) const {
        const int nv = nvalid_of(group);
        return (nv == 0) ? 0 : inline_min_max<0, 32>(32 - nv);
    }

    // True when every group of tile n_block carries a full 32-token prefix, so
    // the caller can drop the column mask and the empty-group guards entirely.
    template<int N_GROUPS>
    __forceinline__ __device__ bool tile_full(int n_block) const {
        constexpr unsigned long long tile_mask = (1ULL << N_GROUPS) - 1ULL;
        const int shift = n_block * N_GROUPS - group_base;
        return ((full_mask >> shift) & tile_mask) == tile_mask;
    }
};

// Index contract: each 32-token group is a contiguous valid prefix followed by
// -1, or all -1. The descending scan makes the last write the smallest invalid
// position, so no ballot or reduction is needed.
template<bool NeedIndexGuard>
__forceinline__ __device__ void msa128_fp8_build_group_meta(
        const int* index_ptr,
        int seqlen_k,
        int group_base,
        int group_count,
        Msa128Fp8GroupMeta& meta) {
    const int lane = threadIdx.x & 63;
    const bool active = lane < group_count;
    int first_invalid = 0;  // inactive lanes: never queried, and not "full"
    int idx0 = 0;
    if (active) {
        const int4* p = reinterpret_cast<const int4*>(
            index_ptr + (group_base + lane) * 32);
        first_invalid = 32;
        #pragma unroll
        for (int c = 7; c >= 0; --c) {
            int4 v = p[c];
            int e[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 3; k >= 0; --k) {
                bool bad = e[k] < 0;
                if constexpr (NeedIndexGuard) {
                    bad = bad || e[k] >= seqlen_k;
                }
                first_invalid = bad ? (c * 4 + k) : first_invalid;
            }
            if (c == 0) idx0 = v.x;
        }
    }
    meta.idx0 = idx0 < 0 ? 0 : idx0;
    meta.n_valid = first_invalid;
    meta.group_base = group_base;
    meta.full_mask = __ballot(first_invalid == 32);
}

__forceinline__ __device__ void msa128_fp8_issue_kv_mls(
        int8_t* kv_lds,
        uint64_t kv_base,
        int row_stride,
        int idx0,
        int dim_off,
        int slot_bytes,
        int nm_filter,
        uint32_t rearrange_bit) {
    vec4_uint srsrc;
    srsrc[2] = static_cast<uint32_t>(row_stride);
    srsrc[3] = (static_cast<uint32_t>(nm_filter) << 8) + rearrange_bit;
    *(uint64_t*)&srsrc = VA_LIMIT_BITS(kv_base + static_cast<uint64_t>(idx0) * static_cast<uint64_t>(row_stride) + static_cast<uint64_t>(dim_off));
    inline_matrix_load_64x32_b8_lds_rearrange<0, 1>(kv_lds, srsrc, slot_bytes, 0);
}

template<typename ElementAccum>
__forceinline__ __device__ void msa128_fp8_prefetch_q(
        uint64_t q_addr,
        int8_t* q_lds,
        union_vec16_fp8 q_reg[2],
        int warp_id,
        int q_row_stride) {
    vec4_uint q_srsrc;
    q_srsrc[2] = static_cast<uint32_t>(q_row_stride);
    q_srsrc[3] = 0;
    *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(q_addr);
    int q_lds_write_bytes = warp_id * 16 * 128;
    // flash::wait_all_warp_arrived();
    inline_matrix_load_128x16_b8_lds_trans<0, 1>(q_lds, q_srsrc, q_lds_write_bytes, 0);
    flash::wait_buffer_data_arrived<false>(0);
    int q_lds_load = static_cast<int>(reinterpret_cast<size_t>(q_lds)) + q_lds_write_bytes;
    DS_READ_MATRIX_64x16_B8(q_lds_load,        q_reg[0].i32x4, true)
    DS_READ_MATRIX_64x16_B8(q_lds_load + 1024, q_reg[1].i32x4, true)
    flash::wait_lds_data_arrived<false>(0);
}

// Copied from qk_gemm_msa128_h4bt_n32_ss_topk2048_fast: reverse group loop,
// upper headdim then lower, wait between load and MMA. MLS 64x32_b8 replaces
// per-token buffer_load; fp8 16x16x32 replaces bf16 16x16x16.
template<int kHeadDim, int kBlockN, int WARP_M, typename ElementAccum>
__forceinline__ __device__ void qk_gemm_msa128_h4bt_n32_fp8(
        uint64_t k_base,
        int8_t* k_lds,
        union_vec16_fp8 q_reg[2],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_k_stride,
        int* index_lds_base,
        int n_loop) {
    static_assert(WARP_M == 16, "MSA128 h4bt n32_fp8 QK: WARP_M must be 16");
    static_assert(kHeadDim == 128, "MSA128 h4bt n32_fp8 QK: kHeadDim must be 128");
    static_assert(kBlockN == 64 || kBlockN == 128, "MSA128 h4bt n32_fp8 QK: kBlockN must be 64 or 128");
    constexpr int N_GROUPS = kBlockN / 32;
    constexpr int SLOT_BYTES = 32 * 64;
    constexpr int INDEX_H_STRIDE = 256;

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < N_GROUPS; ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    int tid = threadIdx.x % 64;
    int k_lds_base = static_cast<int>(reinterpret_cast<size_t>(k_lds));
    int* index_warp = index_lds_base + warp_id * INDEX_H_STRIDE;
    int slot_bytes = warp_id * SLOT_BYTES;

    auto mma_half = [&](int i_group, int q_half, int slot_off) {
        union_vec16_fp8 k_regs[2];
        int k_lds_load = k_lds_base + slot_off;
        DS_READ_MATRIX_64x16_B8(k_lds_load,        k_regs[0].i32x4, true)
        DS_READ_MATRIX_64x16_B8(k_lds_load + 1024, k_regs[1].i32x4, true)
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            flash::wait_lds_data_arrived<false>(1 - n);
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                s_reg[i_group][n].f32 = mmac_4interleave_b8<int8_t, ElementAccum>(
                    q_reg[q_half].i8x8[kk],
                    k_regs[n].i8x8[kk],
                    s_reg[i_group][n].f32);
            }
        }
    };

    for (int i = N_GROUPS - 1; i >= 0; i--) {
        const int off = n_loop * kBlockN + i * 32;
        const int idx0 = flash::msa128_nonneg_index(index_warp[off]);
        const int n_valid = msa128_fp8_n_valid_prefix(index_warp, off);
        const int nm_filter = (n_valid == 0) ? 0 : inline_min_max<0, 32>(32 - n_valid);

        constexpr int STAGE_BYTES = 4 * SLOT_BYTES;          // 8KB，和 PV 保持一致
        const int slot0 = slot_bytes;                        // stage 0
        const int slot1 = slot_bytes + STAGE_BYTES;          // stage 1

        msa128_fp8_issue_kv_mls(k_lds, k_base, seqlen_k_stride, idx0, /*dim_off=*/0,
                                slot0, nm_filter, /*K rearrange*/0x40000u);

        msa128_fp8_issue_kv_mls(k_lds, k_base, seqlen_k_stride, idx0, /*dim_off=*/64,
                                slot1, nm_filter, 0x40000u);

        flash::wait_buffer_data_arrived<false>(1);
        mma_half(i, /*q_half=*/0, slot0);

        flash::wait_buffer_data_arrived<false>(0);
        mma_half(i, /*q_half=*/1, slot1);
    }

    {
        const int col_idx_offset = n_loop * kBlockN + (tid >> 4) * 8;
        #pragma unroll
        for (int ni = 0; ni < N_GROUPS; ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 4;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    const int col_idx = col_idx_base + vec_idx;
                    if (index_warp[col_idx] < 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}

template<int kBlockN, typename ElementAccum>
__forceinline__ __device__ void msa128_fp8_pack_p(
        msa128_fp8_p8 p8_reg[(kBlockN / 32)],
        vec4_Accum<ElementAccum> s_reg[(kBlockN / 32)][2],
        float p_scale) {
    constexpr int N_GROUPS = kBlockN / 32;
    #pragma unroll
    for (int ni = 0; ni < N_GROUPS; ++ni) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            float p[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = s_reg[ni][n].f32[i] * p_scale;
            }
            int w = 0;
            w = __builtin_hcu_cvt_pk_fp8_f32(p[0], p[1], w, false);
            w = __builtin_hcu_cvt_pk_fp8_f32(p[2], p[3], w, true);
            p8_reg[ni].i32[n] = w;
        }
    }
}

// Copied from pv_gemm_msa128_h4bt_n32_ss_topk2048_fast: two v_pass over
// headdim halves, ping-pong across token groups (32-token MLS tile instead
// of 16-token gather). MMA is fp8 16x16x32; V DS_READ is 32x32_B8_ALT2.
template<int kHeadDimV, int kBlockN, int WARP_M, typename ElementAccum>
__forceinline__ __device__ void pv_gemm_msa128_h4bt_n32_fp8(
        uint64_t v_base,
        uint64_t k_base,
        int8_t* v_lds,
        msa128_fp8_p8 p8_reg[(kBlockN / 32)],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / 32)][2],
        int warp_id,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int n_loop_real) {
    static_assert(WARP_M == 16, "MSA128 h4bt n32_fp8 PV: WARP_M must be 16");
    static_assert(kHeadDimV == 128, "MSA128 h4bt n32_fp8 PV: kHeadDimV must be 128");
    static_assert(kBlockN == 64 || kBlockN == 128, "MSA128 h4bt n32_fp8 PV: kBlockN must be 64 or 128");
    constexpr int N_GROUPS = kBlockN / 32;
    constexpr int SLOT_BYTES = 32 * 64;
    constexpr int STAGE_BYTES = 4 * SLOT_BYTES;
    constexpr int N_BLOCKS_IN_INDEX_SLOT = 256 / kBlockN;

    int v_lds_base = static_cast<int>(reinterpret_cast<size_t>(v_lds));

    auto mma_group = [&](int g, int v_pass, int stage_id) {
        // Empty tiles may load arbitrary unused KV bytes (including NaNs).
        // The branch is uniform within each wave and skips no CTA barriers.
        // Do not accumulate 0 * NaN into otherwise valid output rows.
        const int off = n_loop_real * kBlockN + g * 32;
        if (msa128_fp8_n_valid_prefix(index_ptr, off) == 0) return;
        union_vec16_fp8 v_regs[2];
        int lds_load = v_lds_base + stage_id * STAGE_BYTES + warp_id * SLOT_BYTES;
        DS_READ_MATRIX_32x32_B8_ALT2(lds_load,      v_regs[0].i32x4, false)
        DS_READ_MATRIX_32x32_B8_ALT2(lds_load + 32, v_regs[1].i32x4, false)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            flash::wait_lds_data_arrived<false>(1 - t);
            #pragma unroll
            for (int md = 0; md < 2; ++md) {
                msa128_fp8_p8 vb;
                vb.i32[0] = v_regs[t].i32[md * 2 + 0];
                vb.i32[1] = v_regs[t].i32[md * 2 + 1];
                int pv_tile = v_pass * 2 + t;
                pv_reg[pv_tile][md].f32 = mmac_4interleave_b8<int8_t, ElementAccum>(
                    p8_reg[g].i8x8, vb.i8x8, pv_reg[pv_tile][md].f32);
            }
        }
    };

    #pragma unroll
    for (int v_pass = 0; v_pass < 2; ++v_pass) {
        const int dim_off = v_pass * 64;
        int stage_id = 0;
        {
            const int off = n_loop_real * kBlockN;
            const int idx0 = flash::msa128_nonneg_index(index_ptr[off]);
            const int n_valid = msa128_fp8_n_valid_prefix(index_ptr, off);
            const int nm_filter = (n_valid == 0) ? 0 : inline_min_max<0, 32>(32 - n_valid);
            // flash::wait_all_warp_arrived();
            msa128_fp8_issue_kv_mls(v_lds, v_base, seqlen_v_stride, idx0, dim_off,
                                    stage_id * STAGE_BYTES + warp_id * SLOT_BYTES,
                                    nm_filter, /*V rearrange*/0x20000u);
        }

        for (int g = 1; g < N_GROUPS; ++g) {
            stage_id ^= 1;
            {
                const int off = n_loop_real * kBlockN + g * 32;
                const int idx0 = flash::msa128_nonneg_index(index_ptr[off]);
                const int n_valid = msa128_fp8_n_valid_prefix(index_ptr, off);
                const int nm_filter = (n_valid == 0) ? 0 : inline_min_max<0, 32>(32 - n_valid);
                // flash::wait_all_warp_arrived();
                msa128_fp8_issue_kv_mls(v_lds, v_base, seqlen_v_stride, idx0, dim_off,
                                        stage_id * STAGE_BYTES + warp_id * SLOT_BYTES,
                                        nm_filter, 0x20000u);
            }
            flash::wait_buffer_data_arrived<false>(1);
            stage_id ^= 1;
            mma_group(g - 1, v_pass, stage_id);
            stage_id ^= 1;
        }

        flash::wait_buffer_data_arrived<false>(0);
        if (v_pass == 1) {
            int abc[1];
            int index_topk_qk = flash::msa128_nonneg_index(
                index_ptr[(((n_loop_real + 1) % N_BLOCKS_IN_INDEX_SLOT) * kBlockN)]);
            auto g_abc = k_base + static_cast<uint64_t>(index_topk_qk) * static_cast<uint64_t>(seqlen_k_stride);
            inline_s_load_dword(abc[0], g_abc, 0);
        }
        mma_group(N_GROUPS - 1, v_pass, stage_id);
    }
}

// TCP cache swizzle for the meta GEMMs' K/V MLS loads (srsrc[3] bit16; bits
// 0-7 are m_filter, 8-15 nm_filter, 17/18 rearrange). Only the meta variants
// below read it, so it is the decode-side twin of MSA128_FP8_V2_SWIZZLE and
// A/Bs on its own: build with -DMSA128_FP8_DECODE_SWIZZLE=0 for the old bits.
#ifndef MSA128_FP8_DECODE_SWIZZLE
#define MSA128_FP8_DECODE_SWIZZLE 1
#endif
constexpr uint32_t MSA128_FP8_DECODE_SWIZZLE_BIT =
    MSA128_FP8_DECODE_SWIZZLE ? 0x10000u : 0u;

// Meta-driven variants of the two GEMMs above. Same math and same LDS slots;
// the index window moves from LDS to registers (Msa128Fp8GroupMeta) and the
// column mask becomes a register compare against n_valid. FullBlock compiles
// the mask and the empty-group guards away for tiles whose groups are all full.
//
// Prefill v1 keeps the original helpers. Both decode variants use these:
// QK's tail stages the first V pair, and PV's tail stages the next tile's K
// pair within the same partition. Only the first tile needs a K prologue.
template<int kHeadDim, int kBlockN, int WARP_M, typename ElementAccum, bool FullBlock>
__forceinline__ __device__ void qk_gemm_msa128_h4bt_n32_fp8_meta(
        uint64_t k_base,
        uint64_t v_base,
        int8_t* k_lds,
        union_vec16_fp8 q_reg[2],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_k_stride,
        int seqlen_v_stride,
        const Msa128Fp8GroupMeta& meta,
        int n_block) {
    static_assert(WARP_M == 16, "MSA128 h4bt n32_fp8 QK: WARP_M must be 16");
    static_assert(kHeadDim == 128, "MSA128 h4bt n32_fp8 QK: kHeadDim must be 128");
    static_assert(kBlockN == 64 || kBlockN == 128, "MSA128 h4bt n32_fp8 QK: kBlockN must be 64 or 128");
    constexpr int N_GROUPS = kBlockN / 32;
    constexpr int SLOT_BYTES = 32 * 64;
    constexpr int STAGE_BYTES = 4 * SLOT_BYTES;
    // QK borrows the PV stage-1 region for the second headdim half. Both halves
    // must stay below index-free kv_lds, which is 16KB.
    static_assert(2 * 4 * SLOT_BYTES == 16 * 1024,
                  "K/V staging must fit the 16KB kv_lds region");

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < N_GROUPS; ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    const int k_lds_base = static_cast<int>(reinterpret_cast<size_t>(k_lds));
    const int slot0 = warp_id * SLOT_BYTES;              // stage 0
    const int slot1 = slot0 + STAGE_BYTES;               // stage 1
    const int group0 = n_block * N_GROUPS;

    auto mma_half = [&](int i_group, int q_half, int slot_off, bool has_next,
                        int next_idx0, int next_nm_filter) {
        union_vec16_fp8 k_regs[2];
        int k_lds_load = k_lds_base + slot_off;
        DS_READ_MATRIX_64x16_B8(k_lds_load,        k_regs[0].i32x4, true)
        DS_READ_MATRIX_64x16_B8(k_lds_load + 1024, k_regs[1].i32x4, true)
        flash::wait_lds_data_arrived<false>(0);
        if (has_next) {
            msa128_fp8_issue_kv_mls(
                k_lds,
                k_base,
                seqlen_k_stride,
                next_idx0,
                /*dim_off=*/q_half * 64,
                slot_off,
                next_nm_filter,
                /*K rearrange=*/0x40000u | MSA128_FP8_DECODE_SWIZZLE_BIT);
        } else {
            // Last K group: its low/high slots become V groups 0/1 (D[0:64]).
            // Both DS reads above have finished, so MLS can reuse the slot
            // while this half's QK MMAC and then softmax/P packing execute.
            const int v_group = group0 + q_half;
            int v_nm_filter = 0;
            if constexpr (!FullBlock) v_nm_filter = meta.nm_filter_of(v_group);
            msa128_fp8_issue_kv_mls(
                k_lds, v_base, seqlen_v_stride, meta.idx0_of(v_group),
                /*dim_off=*/0, slot_off, v_nm_filter,
                /*V rearrange=*/0x20000u | MSA128_FP8_DECODE_SWIZZLE_BIT);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            // flash::wait_lds_data_arrived<false>(1 - n);
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                s_reg[i_group][n].f32 = mmac_4interleave_b8<int8_t, ElementAccum>(
                    q_reg[q_half].i8x8[kk],
                    k_regs[n].i8x8[kk],
                    s_reg[i_group][n].f32);
            }
        }
    };

    // Later tiles consume the pair issued by the preceding PV tail.
    if (group0 == meta.group_base) {
        const int first_group = group0 + N_GROUPS - 1;
        const int first_idx0 = meta.idx0_of(first_group);

        int first_nm_filter = 0;
        if constexpr (!FullBlock) {
            first_nm_filter = meta.nm_filter_of(first_group);
        }

        msa128_fp8_issue_kv_mls(
            k_lds, k_base, seqlen_k_stride,
            first_idx0, /*dim_off=*/0,
            slot0, first_nm_filter, 0x40000u | MSA128_FP8_DECODE_SWIZZLE_BIT);

        msa128_fp8_issue_kv_mls(
            k_lds, k_base, seqlen_k_stride,
            first_idx0, /*dim_off=*/64,
            slot1, first_nm_filter, 0x40000u | MSA128_FP8_DECODE_SWIZZLE_BIT);
    }

    for (int i = N_GROUPS - 1; i >= 0; --i) {
        const bool has_next = i > 0;

        int next_idx0 = 0;
        int next_nm_filter = 0;

        if (has_next) {
            const int next_group = group0 + i - 1;
            next_idx0 = meta.idx0_of(next_group);
            if constexpr (!FullBlock) {
                next_nm_filter = meta.nm_filter_of(next_group);
            }
        }

        flash::wait_buffer_data_arrived<false>(1);

        mma_half(
            i, /*q_half=*/0, slot0,
            has_next, next_idx0, next_nm_filter);

        // The low slot was refilled with either the next K group or V[0].
        flash::wait_buffer_data_arrived<false>(1);

        mma_half(
            i, /*q_half=*/1, slot1,
            has_next, next_idx0, next_nm_filter);

    }

    // Columns past the valid prefix: nm_filter only masks the MLS rows, it does
    // not make S -inf, so they would still enter the softmax denominator.
    if constexpr (!FullBlock) {
        const int lane_col = (threadIdx.x & 63) >> 4;    // 0..3, 8 columns each
        #pragma unroll
        for (int ni = 0; ni < N_GROUPS; ++ni) {
            const int n_valid = meta.nvalid_of(n_block * N_GROUPS + ni);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int vec = 0; vec < 4; ++vec) {
                    if (lane_col * 8 + n * 4 + vec >= n_valid) {
                        s_reg[ni][n].f32[vec] = -INFINITY;
                    }
                }
            }
        }
    }
}

template<int kHeadDimV, int kBlockN, int WARP_M, typename ElementAccum, bool FullBlock>
__forceinline__ __device__ void pv_gemm_msa128_h4bt_n32_fp8_meta(
        uint64_t v_base,
        uint64_t k_base,
        int8_t* v_lds,
        msa128_fp8_p8 p8_reg[(kBlockN / 32)],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / 32)][2],
        int warp_id,
        int seqlen_k_stride,
        int seqlen_v_stride,
        const Msa128Fp8GroupMeta& meta,
        int n_block,
        int group_end) {
    static_assert(WARP_M == 16, "MSA128 h4bt n32_fp8 PV: WARP_M must be 16");
    static_assert(kHeadDimV == 128, "MSA128 h4bt n32_fp8 PV: kHeadDimV must be 128");
    static_assert(kBlockN == 64 || kBlockN == 128, "MSA128 h4bt n32_fp8 PV: kBlockN must be 64 or 128");
    constexpr int N_GROUPS = kBlockN / 32;
    constexpr int SLOT_BYTES = 32 * 64;
    constexpr int STAGE_BYTES = 4 * SLOT_BYTES;

    const int v_lds_base = static_cast<int>(reinterpret_cast<size_t>(v_lds));
    const int group0 = n_block * N_GROUPS;
    // QK visits groups in reverse order: preload the next tile's last group.
    const int next_k_group = group0 + 2 * N_GROUPS - 1;
    const bool has_next_tile = next_k_group < group_end;

    auto issue = [&](int g, int dim_off, int stage_id) {
        const int group = group0 + g;
        int nm_filter = 0;
        if constexpr (!FullBlock) nm_filter = meta.nm_filter_of(group);
        msa128_fp8_issue_kv_mls(v_lds, v_base, seqlen_v_stride,
                                meta.idx0_of(group), dim_off,
                                stage_id * STAGE_BYTES + warp_id * SLOT_BYTES,
                                nm_filter,
                                /*V rearrange*/0x20000u | MSA128_FP8_DECODE_SWIZZLE_BIT);
    };

    auto mma_group = [&](int g, int v_pass, int stage_id) {
        // Empty groups skip DS_READ/MMAC, but must still refill the slot.
        bool live = true;
        if constexpr (!FullBlock) {
            live = meta.nvalid_of(group0 + g) > 0;
        }
        union_vec16_fp8 v_regs[2];
        if (live) {
            int lds_load = v_lds_base + stage_id * STAGE_BYTES + warp_id * SLOT_BYTES;
            DS_READ_MATRIX_32x32_B8_ALT2(lds_load,      v_regs[0].i32x4, false)
            DS_READ_MATRIX_32x32_B8_ALT2(lds_load + 32, v_regs[1].i32x4, false)
            // Drain both reads before MLS overwrites this slot.
            flash::wait_lds_data_arrived<false>(0);
        }
        // Refill two groups ahead, across D-halves and then into the next K.
        if (g + 2 < N_GROUPS) {
            issue(g + 2, v_pass * 64, stage_id);
        } else if (v_pass == 0) {
            issue(g + 2 - N_GROUPS, /*dim_off=*/64, stage_id);
        } else if (has_next_tile) {
            // The next tile may be partial even when this tile is FullBlock.
            const int next_nm_filter = meta.nm_filter_of(next_k_group);
            const int k_half = g + 2 - N_GROUPS;
            msa128_fp8_issue_kv_mls(
                v_lds, k_base, seqlen_k_stride, meta.idx0_of(next_k_group),
                k_half * 64, stage_id * STAGE_BYTES + warp_id * SLOT_BYTES,
                next_nm_filter,
                /*K rearrange=*/0x40000u | MSA128_FP8_DECODE_SWIZZLE_BIT);
        }
        // Arbitrary bytes in empty groups may be NaNs, even when P is zero.
        if (!live) return;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int md = 0; md < 2; ++md) {
                msa128_fp8_p8 vb;
                vb.i32[0] = v_regs[t].i32[md * 2 + 0];
                vb.i32[1] = v_regs[t].i32[md * 2 + 1];
                int pv_tile = v_pass * 2 + t;
                pv_reg[pv_tile][md].f32 = mmac_4interleave_b8<int8_t, ElementAccum>(
                    p8_reg[g].i8x8, vb.i8x8, pv_reg[pv_tile][md].f32);
            }
        }
    };

    #pragma unroll
    for (int v_pass = 0; v_pass < 2; ++v_pass) {
        int stage_id = 0;
        // Pass 0's first pair comes from QK's tail; pass 1's from the last
        // two groups of pass 0. N_GROUPS is even, so both start at slot 0.
        for (int g = 1; g < N_GROUPS; ++g) {
            flash::wait_buffer_data_arrived<false>(1);
            mma_group(g - 1, v_pass, stage_id);
            stage_id ^= 1;
        }

        // Keep the next phase's first load in flight (high V or next K).
        // Drain only at the end of this partition; never prefetch past it.
        if (v_pass == 0 || has_next_tile) {
            flash::wait_buffer_data_arrived<false>(1);
        } else {
            flash::wait_buffer_data_arrived<false>(0);
        }
        mma_group(N_GROUPS - 1, v_pass, stage_id);
    }
}

template<int kHeadDimV, typename Element, typename ElementAccum>
__forceinline__ __device__ void msa128_fp8_store_output(
        Element* o_ptr,
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 32)][2],
        int kv_head,
        int lane_id,
        int seqlen_o_stride) {
    const int row = kv_head * 16 + (lane_id & 15);
    const int lane_dim0 = (lane_id >> 4) * 8;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int tile = c * 2 + t;
            const int base = c * 64 + t * 32 + lane_dim0;
            union_vec4_f16x2<Element> v_data;
            #pragma unroll
            for (int vec = 0; vec < 4; ++vec) {
                v_data.f16x2[vec] = DownCastPairNoPack<ElementAccum, Element>(
                    acc_o[tile][0].f32[vec], acc_o[tile][1].f32[vec]);
            }
            *reinterpret_cast<union_vec4_f16x2<Element>*>(o_ptr + row * seqlen_o_stride + base) = v_data;
        }
    }
}

// Same logical dims as msa128_fp8_store_output, stored as fp32 for splitkv combine.
// combine reads contiguous [head, d] with d innermost.
template<int kHeadDimV, typename ElementAccum>
__forceinline__ __device__ void msa128_fp8_store_output_fp32(
        float* o_ptr,
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 32)][2],
        int kv_head,
        int lane_id,
        int seqlen_o_stride) {
    const int row = kv_head * 16 + (lane_id & 15);
    const int lane_dim0 = (lane_id >> 4) * 8;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int tile = c * 2 + t;
            const int base = c * 64 + t * 32 + lane_dim0;
            #pragma unroll
            for (int vec = 0; vec < 4; ++vec) {
                o_ptr[row * seqlen_o_stride + base + 2 * vec]     = acc_o[tile][0].f32[vec];
                o_ptr[row * seqlen_o_stride + base + 2 * vec + 1] = acc_o[tile][1].f32[vec];
            }
        }
    }
}

template<typename ElementAccum>
__forceinline__ __device__ void msa128_fp8_apply_o_scale(
        vec4_Accum<ElementAccum> acc_o[4][2],
        float o_scale) {
    __float2 scale_pair = {o_scale, o_scale};
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        #pragma unroll
        for (int md = 0; md < 2; ++md) {
            #pragma unroll
            for (int vec = 0; vec < 2; ++vec) {
                acc_o[tile][md].u64[vec] = __builtin_hcu_pk_mul_f32(
                    acc_o[tile][md].u64[vec], scale_pair);
            }
        }
    }
}
