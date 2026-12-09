#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

// Launchers, one per (phase, dtype, platform) kernel file:
//   msa128_stage1_prefill_bf16_gfx938.cu   v10 / v6 (and v6 BM64 / pair)
//   msa128_stage1_decode_bf16_gfx938.cu    v7 / v8 / v9
//   msa128_stage1_prefill_fp8_gfx938.cu    fp8 v7 / v6 / v4 / v1 / v2
// New platforms (gfx946, fp4, ...) add a file and a declaration here.

// fp8 versions (MSA_STAGE1_FP8_KERNEL=v1|v2|v4|v6|v7|v8|v9|v10)
//   v1: single LDS stage          (port of bf16 v5)
//   v2: double-buffered LDS stage (port of bf16 v6)
//   v4: v1 with a leaner hot loop: warp-uniform masks, v_max3, overlapped DS_READ
//   v6: v4 with the hot-loop branches removed (page-level fast path, select masks)
//   v7: v6 with batched DS_READ (one m0 + s_nop per group) and ds_swizzle reductions (default)
//   v8: v7 with a batched page-end fold, hoisted output addresses, page-id prefetch and a
//       configurable number of pages per CTA (MSA_STAGE1_FP8_PAGES) (experimental)
constexpr int kStage1Fp8V1 = 1;
constexpr int kStage1Fp8V2 = 2;
constexpr int kStage1Fp8V4 = 4;
constexpr int kStage1Fp8V6 = 6;
constexpr int kStage1Fp8V7 = 7;
constexpr int kStage1Fp8V8 = 8;
constexpr int kStage1Fp8V10 = 10;
constexpr int kStage1Fp8V10Prof = 20;  // debug: v10 with cycle timeline (MSA_STAGE1_FP8_KERNEL=v10prof)
constexpr int kStage1Fp8V9 = 9;
constexpr int kStage1Fp8V9Prof = 19;  // debug: v9 with cycle timeline (MSA_STAGE1_FP8_KERNEL=v9prof)
constexpr int kStage1Fp8V8Prof = 18;  // debug: v8 with cycle timeline (MSA_STAGE1_FP8_KERNEL=v8prof)
constexpr int kStage1Fp8V7Prof = 17;  // debug: v7 with cycle timeline (MSA_STAGE1_FP8_KERNEL=v7prof)

void launch_msa128_stage1_prefill_bf16_gfx938(
    int kernel,  // 6 = v6, 10 = v10
    const uint16_t* q_ptr, const uint16_t* k_ptr, float* d_ptr, const uint32_t* ke_ptr,
    const int* page_ids, const int* meta, const int* work_prefix, int B, int total_work, int Hq,
    int Hkv, int contig_k_row_stride, int total_q, int max_k_tiles, int block_m, bool batch_pair,
    hipStream_t stream);

void launch_msa128_stage1_decode_bf16_gfx938(
    int kernel,  // 7 = v1, 8 = v2, 9 = v3
    const uint16_t* q_ptr, const uint16_t* k_ptr, float* d_ptr, const uint32_t* ke_ptr,
    const int* page_ids, const int* meta, const int* work_prefix, int B, int total_work, int Hq,
    int Hkv, int contig_k_row_stride, int total_q, int max_k_tiles, hipStream_t stream);

// q / k are e4m3 bytes. q_scale / k_scale are fp32 device scalars, applied to the fp32
// accumulator after the page max (scales must be > 0).
void launch_msa128_stage1_prefill_fp8_gfx938(
    int version,
    const uint8_t* q_ptr, const uint8_t* k_ptr, float* d_ptr, const uint32_t* ke_ptr,
    const int* page_ids, const int* meta, const int* work_prefix, const float* q_scale,
    const float* k_scale, int B, int total_work, int Hq, int Hkv, int contig_k_row_stride,
    int total_q, int max_k_tiles, hipStream_t stream);

// fp8 decode (MSA_STAGE1_DECODE_FP8_KERNEL=v1): only one version so far, no version arg.
void launch_msa128_stage1_decode_fp8_gfx938(
    const uint8_t* q_ptr, const uint8_t* k_ptr, float* d_ptr, const uint32_t* ke_ptr,
    const int* page_ids, const int* meta, const int* work_prefix, const float* q_scale,
    const float* k_scale, int B, int total_work, int Hq, int Hkv, int contig_k_row_stride,
    int total_q, int max_k_tiles, hipStream_t stream);
