#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace msa2::indexer::fragment {
using Acc = float __attribute__((ext_vector_type(4)));
using Word = uint64_t;

#if defined(__gfx946__)
// The non-transposed FP8 QK instruction and register constraints follow
// gfx946/include/decode/f8/fp8_qk_gemm_utils_gfx946.h (Hygon FA).
__device__ __forceinline__ Acc dot(Word centers, Word heads, Acc partial) {
    Acc result;
    asm("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %3"
        : "=&v"(result) : "v"(centers), "v"(heads), "v"(partial));
    return result;
}

__device__ __forceinline__ Word load(const uint8_t* src) {
    Word value;
    __builtin_memcpy(&value, src, sizeof(value));
    return value;
}

// A=center, B=head. A lane owns one center and four head columns.
// Reduce all heads before applying the center scale, then pool four centers.
__device__ __forceinline__ float block_max(Acc a, float center_scale) {
    float m = fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3]));
    m = fmaxf(m, __shfl_xor(m, 16, 64));
    m = fmaxf(m, __shfl_xor(m, 32, 64));
    m *= center_scale;
    m = fmaxf(m, __shfl_xor(m, 1, 64));
    return fmaxf(m, __shfl_xor(m, 2, 64));
}
#endif
} // namespace msa2::indexer::fragment
