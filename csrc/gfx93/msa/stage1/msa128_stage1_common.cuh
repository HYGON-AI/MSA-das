#pragma once
// Shared by every Stage1 kernel file and the host entry: constants, vector types, the
// metadata layout and small device helpers. Kernels live in one file per
// (phase, dtype, platform); see msa128_stage1_dispatch.h for the routing.

#include <cstdint>
#include <limits>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "wait.h"
#include "intrinsic_mls_ds.h"

using half4_t = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;
using half8_t = __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16;
using floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using v4bh = __attribute__((__vector_size__(4 * sizeof(short)))) short;
using intx4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using intx2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;

#define FETCH_HALF8(pointer) (reinterpret_cast<half8_t*>(&(pointer))[0])
#define FETCH_HALF4(pointer) (reinterpret_cast<half4_t*>(&(pointer))[0])

using scalar_t = uint16_t;  // bf16 bits
constexpr int kWarpSize = 64;
constexpr int kPageSize = 128;
constexpr int kHeadDim = 128;
constexpr int kMmaM = 16;
constexpr int kMmaN = 16;
constexpr int kMmaK = 16;
constexpr int kNumThreads = 256;
constexpr int kWarps = 4;

// meta[b, 12]: per-request metadata shared by every kernel and the host.
constexpr int kMetaQOff = 0;
constexpr int kMetaQLen = 1;
constexpr int kMetaKOff = 2;
constexpr int kMetaKvLen = 3;
constexpr int kMetaPageOff = 4;
constexpr int kMetaNPages = 5;
constexpr int kMetaNQTiles = 6;
constexpr int kMetaQoOff = 7;
constexpr int kMetaNPageGroups = 8;
constexpr int kMetaPagesPerGroup = 9;  // pages one CTA walks (fp8 v8 reads it; others use a constant)
constexpr int kMetaStride = 12;

// Work tiling. BlockM rows = tokens x (Hq/Hkv) heads; each CTA walks `pages` pages.
constexpr int kPrefillBlockM = 256;  // bf16 prefill v5/v6 and fp8: WM=64 hides the MLS latency
constexpr int kPrefillPages = 8;
constexpr int kDecodeV2BlockM = 32;
constexpr int kDecodeBlockM = 16;
constexpr int kDecodeV2Pages = 12;
constexpr int kDecodeV3Pages = kDecodeV2Pages;
constexpr int kFp8DecodeBlockM = 32;
constexpr int kFp8DecodePages = 16;

constexpr int kV5Chunk = 32;
constexpr int kV5PanelSize = 32;
constexpr int kV5PanelElems = kV5PanelSize * kV5PanelSize;  // 32x32
constexpr int kV5PanelBytes = kV5PanelElems * 2;
constexpr int kV5NumPanels = 4;  // 128 / 32
constexpr bool kV5ForceQOnes = false;  // real Q via cp_async2_vgpr (same as v4)

inline __device__ void builtin_amdgcn_mmac_bf16(const half4_t& reg_a, const half4_t& reg_b, floatx4& reg_c) {
#if defined(__gfx936__) || defined(__gfx928__)
    reg_c = __builtin_amdgcn_mmac_f32_16x16x16bf16(*(v4bh*)&reg_a, *(v4bh*)&reg_b, reg_c);
#elif defined(__gfx938__)
    reg_c = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(*(v4bh*)&reg_a, *(v4bh*)&reg_b, reg_c, false, false);
#endif
}

__device__ __forceinline__ void cp_async2_vgpr(intx2* dst_vgpr, scalar_t* glob_ptr, int offset_v, bool pred) {
    if (pred) {
        intx2 res;
        typedef uint32_t uint32x4_t __attribute__((ext_vector_type(4)));
        uint32x4_t global_addr = {0};
        *(uint64_t*)&global_addr = reinterpret_cast<uint64_t>(glob_ptr);
        global_addr[1] += 0x41000000;
        global_addr[2] = 0x80000000;
        global_addr[3] = 0x00020000;
        asm volatile(
            "buffer_load_dwordx2 %0, %1, %2 ,0 offen slc\n"
            " \n\t"
            : "=v"(res),
              "+v"(offset_v), "+s"(global_addr));
        *reinterpret_cast<intx2*>(dst_vgpr) = res;
    }
}

// max(a, b, c) as one v_max3_f32. Unlike fmaxf this skips the IEEE canonicalize
// (v_max x, x, x) the compiler adds per operand; results match for non-NaN inputs.
__device__ __forceinline__ float max3f(float a, float b, float c) {
    float r;
    asm("v_max3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

__device__ __forceinline__ int find_batch(const int* work_prefix, int B, int gid) {
    int lo = 0;
    int hi = B;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (work_prefix[mid] <= gid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

