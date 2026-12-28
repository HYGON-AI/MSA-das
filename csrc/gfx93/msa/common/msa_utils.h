#pragma once

// MSA-only device helpers. Nothing in this file is visible to, or used by, the
// DSA / MLA paths: it exists because the MSA 128 kernels need a handful of
// primitives that upstream master-aicc does not carry.
//
// Keep this file additive. If a helper already exists in the DSA tree, use it
// instead of copying it here.

#include "numeric_types.h"
#include "intrinsic.h"
#include "intrinsic_mls_ds.h"

// Padding index is -1 (short window / unused topk slots). Keep it in LDS for
// score mask; only the VGPR used as K/V row must be non-negative. Opaque
// v_max so HIP cannot replay kernarg -1 into buffer_load voffset/idxen.
namespace flash {
__device__ __forceinline__ int msa128_nonneg_index(int idx) {
    int zero = 0;
    int out;
    // Max against a VGPR holding 0. A literal 0 in the asm string can be parsed
    // as v0 and smash the buffer address even when every index is valid.
    asm volatile("v_max_i32 %0, %1, %2" : "=v"(out) : "v"(idx), "v"(zero));
    return out;
}

// Avoid overflow of the 32-bit byte offset on large BF16 token caches.
// With idxen the hardware multiplies the token ID by the descriptor stride.
template<bool Indexed, typename Element>
__device__ __forceinline__ void msa128_load_kv(
        Element* lds, vec4_uint src, int off, int scalar, int lane, int token, int stride) {
    if constexpr (Indexed) {
        inline_buffer_load_dwordx4_idxen_lds(lds, src, off, token, scalar, lane);
    } else {
        const int dword = lane + token * stride * int(sizeof(Element)) / 4;
        inline_buffer_load_dwordx4_lds(lds, src, off, scalar, dword);
    }
}
}  // namespace flash

// Each 16-token BF16 panel spans half of a 128-channel head.
// QK transposes K in LDS. PV consumes V without a transpose.
#define MATRIX_LOAD_64X16_B16_LDS_TRANS(LDSADDR, SRSRC, R, T)                          \
    do {                                                                                \
        int soffset__ = static_cast<int>(LDSADDR);                                       \
        asm volatile(                                                                    \
            "s_nop 4\n\t"                                                                \
            "matrix_load_64x16_b16 %0, %1, moffset:%2 " #R #T " lds\n\t"                 \
            :                                                                            \
            : "s"(SRSRC), "s"(soffset__), "n"(0)                                         \
            : "memory");                                                                 \
    } while (0)

template <int r, int t, bool Transpose = true, class DataType>
__forceinline__ __device__ void inline_matrix_load_64x16_b16_lds_trans(
    DataType* shared_addr, vec4_uint srsrc, int lds_offset, const int matrix_offset) {
#if defined(__gfx938__)
    uint32_t lds_addr = static_cast<uint32_t>(reinterpret_cast<size_t>(shared_addr) + lds_offset);
    if constexpr (Transpose) lds_addr |= 0x80000000u;
    if constexpr (r && t) {
        MATRIX_LOAD_64X16_B16_LDS_TRANS(lds_addr, srsrc, r, t);
    } else if constexpr (r && !t) {
        MATRIX_LOAD_64X16_B16_LDS_TRANS(lds_addr, srsrc, r, );
    } else if constexpr (!r && t) {
        MATRIX_LOAD_64X16_B16_LDS_TRANS(lds_addr, srsrc, , t);
    } else {
        MATRIX_LOAD_64X16_B16_LDS_TRANS(lds_addr, srsrc, , );
    }
#endif
}
