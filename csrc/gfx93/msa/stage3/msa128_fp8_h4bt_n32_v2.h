#pragma once
#include "gfx93/msa/stage3/msa128_fp8_h4bt_n32.h"

__forceinline__ __device__ void msa128_fp8_ds_read_k_x2(
            int addr, vec4_int& reg0, vec4_int& reg1) {
    #if defined(__gfx938__)
        asm volatile(
            "s_add_u32 m0, %2, 0x80000000\n\t"
            "s_nop 0\n\t"
            "ds_read_matrix_trans_format %0, m0 offset:0 "
                "element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %1, m0 offset:1024 "
                "element:0x1 row:0x3 col:0x1 alt:0x0\n"
            : "=v"(reg0), "=v"(reg1)
            : "s"(addr)
            : "m0");
    #endif
    }

// MSA128 Stage3 FP8 64:4 prefill, v2 pipeline.
//
// v1 waits a full vmcnt(0) + s_barrier around every 2KB MLS, so each 32-token
// group pays one exposed load latency for 4 mmac, and V loads only start after
// softmax. v2 changes the schedule, not the math:
//
//   - Every warp owns a private ring of N_SLOTS x 2KB LDS slots. No CTA
//     barrier in the main loop: slots are never shared across warps, and the
//     only hazard (re-filling a slot that DS_READ still reads) is covered by
//     lgkmcnt(0) inside the same wave.
//   - One block of 128 tokens is a stream of 16 MLS loads:
//       j = 0..7   K, group j>>1, headdim half j&1
//       j = 8..15  V, pass (j-8)>>2 (headdim half), group (j-8)&3
//     Loads are issued N_SLOTS ahead across phase and block boundaries, so V
//     overlaps QK + softmax and the next block's K overlaps PV.
//   - Index metadata is computed once per warp before the loop: lane g holds
//     (idx0, n_valid) of 32-token group g (64 groups = 2048 tokens). The loop
//     reads it with readlane, so vmcnt only ever counts MLS loads.
//
// Index contract is the same as v1: each 32-token group is a contiguous prefix
// followed by -1, or all -1. n_valid is the first invalid position.

__forceinline__ __device__ void msa128_fp8_v2_wait_vm(int n) {
    __builtin_amdgcn_sched_barrier(0);
    switch (n) {
        case 0: asm volatile("s_waitcnt vmcnt(0)\n"); break;
        case 1: asm volatile("s_waitcnt vmcnt(1)\n"); break;
        case 2: asm volatile("s_waitcnt vmcnt(2)\n"); break;
        case 3: asm volatile("s_waitcnt vmcnt(3)\n"); break;
        case 4: asm volatile("s_waitcnt vmcnt(4)\n"); break;
        case 5: asm volatile("s_waitcnt vmcnt(5)\n"); break;
        case 6: asm volatile("s_waitcnt vmcnt(6)\n"); break;
        default: asm volatile("s_waitcnt vmcnt(7)\n"); break;
    }
    __builtin_amdgcn_sched_barrier(0);
}

// Lane g (0..63) reads 32-token group g of this warp's 2048 indices.
template<bool NeedIndexGuard>
__forceinline__ __device__ void msa128_fp8_v2_build_group_meta(
        const int* index_ptr,
        int seqlen_k,
        int& meta_idx0,
        int& meta_nvalid) {
    const int lane = threadIdx.x & 63;
    const int4* p = reinterpret_cast<const int4*>(index_ptr + lane * 32);
    int first_invalid = 32;
    int idx0 = 0;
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
            first_invalid = bad ? c * 4 + k : first_invalid;
        }
        if (c == 0) idx0 = v.x;
    }
    meta_idx0 = first_invalid == 0 ? 0 : idx0;
    meta_nvalid = first_invalid;
}

// Q staging into this warp's own slot 0 (v1 used warp_id*2KB, which overlaps a
// neighbour's ring when N_SLOTS > 1).
__forceinline__ __device__ void msa128_fp8_v2_prefetch_q(
        uint64_t q_addr,
        int8_t* lds,
        union_vec16_fp8 q_reg[2],
        int warp_lds_bytes,
        int q_row_stride) {
    vec4_uint q_srsrc;
    q_srsrc[2] = static_cast<uint32_t>(q_row_stride);
    q_srsrc[3] = 0;
    *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(q_addr);
    inline_matrix_load_128x16_b8_lds_trans<0, 1>(lds, q_srsrc, warp_lds_bytes, 0);
    flash::wait_buffer_data_arrived<false>(0);
    int q_lds_load = static_cast<int>(reinterpret_cast<size_t>(lds)) + warp_lds_bytes;
    DS_READ_MATRIX_64x16_B8(q_lds_load,        q_reg[0].i32x4, true)
    DS_READ_MATRIX_64x16_B8(q_lds_load + 1024, q_reg[1].i32x4, true)
    flash::wait_lds_data_arrived<false>(0);
}

// srsrc[3] bit16 = TCP cache swizzle (bits 0-7 m_filter, 8-15 nm_filter,
// 17/18 rearrange). Build with -DMSA128_FP8_V2_SWIZZLE=0 to A/B without it.
#ifndef MSA128_FP8_V2_SWIZZLE
#define MSA128_FP8_V2_SWIZZLE 1
#endif
#define MSA128_FP8_V2_SWIZZLE_BIT (MSA128_FP8_V2_SWIZZLE ? 0x10000u : 0u)

template<int N_SLOTS>
struct Msa128Fp8V2Stream {
    static constexpr int SLOT_BYTES = 32 * 64;
    static constexpr int LOADS_PER_BLOCK = 16;

    int8_t* lds;
    int warp_lds_bytes;      // byte offset of this warp's ring
    uint64_t k_base;
    uint64_t v_base;
    int k_stride;
    int v_stride;
    int meta_idx0;           // lane g: first token of group g
    int meta_nvalid;         // lane g: valid prefix length of group g
    int total_loads;

    __forceinline__ __device__ int slot_lds_bytes(int pos) const {
        return warp_lds_bytes + (pos % N_SLOTS) * SLOT_BYTES;
    }

    __forceinline__ __device__ int slot_addr(int pos) const {
        return static_cast<int>(reinterpret_cast<size_t>(lds)) + slot_lds_bytes(pos);
    }

    __forceinline__ __device__ int group_nvalid(int group) const {
        return __builtin_amdgcn_readlane(meta_nvalid, group);
    }

    template<bool FullPage = false>
    __forceinline__ __device__ void issue(int pos) const {
        // Only the first N_SLOTS loads can come from the previous tile.
        if (pos % LOADS_PER_BLOCK < N_SLOTS && pos >= total_loads) return;
        const int b = pos / LOADS_PER_BLOCK;
        const int j = pos % LOADS_PER_BLOCK;
        const bool is_k = j < 8;
        const int g = is_k ? (j >> 1) : ((j - 8) & 3);
        const int half = is_k ? (j & 1) : ((j - 8) >> 2);
        const int group = b * 4 + g;
        // Only a full direct page guarantees that the four groups are
        // contiguous. Token indices can span unrelated physical pages.
        const int idx0 = FullPage ? __builtin_amdgcn_readlane(meta_idx0, b * 4) + g * 32
                                  : __builtin_amdgcn_readlane(meta_idx0, group);
        const int n_valid = FullPage ? 32 : __builtin_amdgcn_readlane(meta_nvalid, group);
        // Empty groups still advance the MLS pipeline. Read only row 0 so
        // even a cache shorter than 32 tokens stays within the allocation.
        const int nm_filter = inline_min_max<0, 31>(32 - n_valid);
        msa128_fp8_issue_kv_mls(
            lds, is_k ? k_base : v_base, is_k ? k_stride : v_stride,
            idx0, half * 64, slot_lds_bytes(pos), nm_filter,
            (is_k ? 0x40000u : 0x20000u) | MSA128_FP8_V2_SWIZZLE_BIT);
    }

    // Before consuming stream position pos = 16*b + j: everything issued after
    // pos may stay in flight. Steady state that is N_SLOTS-1 loads; in the last
    // block the stream runs dry.
    __forceinline__ __device__ void wait_for(int pos) const {
        if constexpr (N_SLOTS == 2) {
            if (pos % LOADS_PER_BLOCK != LOADS_PER_BLOCK - 1) {
                msa128_fp8_v2_wait_vm(1);
                return;
            }
        }
        int after = total_loads - 1 - pos;
        msa128_fp8_v2_wait_vm(after < N_SLOTS - 1 ? after : N_SLOTS - 1);
    }

    __forceinline__ __device__ void prologue() const {
        #pragma unroll
        for (int p = 0; p < N_SLOTS; ++p) issue(p);
    }
};

template<int N_SLOTS, int kBlockN, typename ElementAccum, bool FullBlock, bool Paged>
__forceinline__ __device__ void qk_gemm_msa128_h4bt_n32_fp8_v2(
        const Msa128Fp8V2Stream<N_SLOTS>& st,
        union_vec16_fp8 q_reg[2],
        vec4_Accum<ElementAccum> s_reg[kBlockN / 32][2],
        int n_block) {
    static_assert(kBlockN == 128, "MSA128 FP8 v2 QK: kBlockN must be 128");
    static_assert(N_SLOTS <= 8, "QK prefetch must stay within the current tile");
    constexpr int N_GROUPS = kBlockN / 32;

    #pragma unroll
    for (int g = 0; g < N_GROUPS; ++g) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            s_reg[g][n].u64[0] = 0;
            s_reg[g][n].u64[1] = 0;
        }
    }

    const int base_pos = n_block * 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int g = j >> 1;
        const int half = j & 1;
        const int pos = base_pos + j;
        const bool live = FullBlock || st.group_nvalid(n_block * 4 + g) > 0;

        st.wait_for(pos);
        union_vec16_fp8 k_regs[2];
        if (live) {
            const int addr = st.slot_addr(pos);
            msa128_fp8_ds_read_k_x2(addr, k_regs[0].i32x4, k_regs[1].i32x4);
            flash::wait_lds_data_arrived<false>(0);
        }
        // The slot is drained into VGPRs; refill it N_SLOTS positions ahead.
        st.template issue<FullBlock && Paged>(pos + N_SLOTS);
        if (live) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    s_reg[g][n].f32 = mmac_4interleave_b8<int8_t, ElementAccum>(
                        q_reg[half].i8x8[kk], k_regs[n].i8x8[kk], s_reg[g][n].f32);
                }
            }
        }
    }

    if constexpr (FullBlock) return;
    // Prefix contract: column c of group g is valid iff c < n_valid[g].
    const int lane_col = (threadIdx.x & 63) >> 4;
    #pragma unroll
    for (int g = 0; g < N_GROUPS; ++g) {
        const int n_valid = st.group_nvalid(n_block * 4 + g);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int vec = 0; vec < 4; ++vec) {
                const int col = lane_col * 8 + n * 4 + vec;
                if (col >= n_valid) {
                    s_reg[g][n].f32[vec] = -INFINITY;
                }
            }
        }
    }
}

template<int N_SLOTS, int kBlockN, typename ElementAccum, bool FullBlock, bool Paged>
__forceinline__ __device__ void pv_gemm_msa128_h4bt_n32_fp8_v2(
        const Msa128Fp8V2Stream<N_SLOTS>& st,
        msa128_fp8_p8 p8_reg[kBlockN / 32],
        vec4_Accum<ElementAccum> pv_reg[4][2],
        int n_block) {
    static_assert(kBlockN == 128, "MSA128 FP8 v2 PV: kBlockN must be 128");

    const int base_pos = n_block * 16 + 8;
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
        const int v_pass = jj >> 2;
        const int g = jj & 3;
        const int pos = base_pos + jj;
        // Empty groups may hold arbitrary bytes (including NaN): never feed
        // them to the MMA, even though P is 0 there.
        const bool live = FullBlock || st.group_nvalid(n_block * 4 + g) > 0;

        st.wait_for(pos);
        union_vec16_fp8 v_regs[2];
        if (live) {
            const int addr = st.slot_addr(pos);
            DS_READ_MATRIX_32x32_B8_ALT2(addr,      v_regs[0].i32x4, false)
            DS_READ_MATRIX_32x32_B8_ALT2(addr + 32, v_regs[1].i32x4, false)
            flash::wait_lds_data_arrived<false>(0);
        }
        // PV also prefetches the next tile. Its valid count is independent.
        if (jj + N_SLOTS < 8) {
            st.template issue<FullBlock && Paged>(pos + N_SLOTS);
        } else {
            st.issue(pos + N_SLOTS);
        }
        if (live) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                #pragma unroll
                for (int md = 0; md < 2; ++md) {
                    msa128_fp8_p8 vb;
                    vb.i32[0] = v_regs[t].i32[md * 2 + 0];
                    vb.i32[1] = v_regs[t].i32[md * 2 + 1];
                    const int pv_tile = v_pass * 2 + t;
                    pv_reg[pv_tile][md].f32 = mmac_4interleave_b8<int8_t, ElementAccum>(
                        p8_reg[g].i8x8, vb.i8x8, pv_reg[pv_tile][md].f32);
                }
            }
        }
    }
}
