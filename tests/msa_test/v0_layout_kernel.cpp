// MSA128 FP8 64:4 V0 layout probe: one wave, 16 heads x 32 tokens x 128 dim.
// QK  : Q MLS 128x16_b8 trans + DS_READ_64x16_B8 trans; K MLS 64x32_b8 (0x40000) + DS_READ_64x16_B8 trans
// P8  : cvt_pk_fp8_f32 of s_reg[0][0] / s_reg[0][2] -> [tile0 4B, tile1 4B]
// PV  : V MLS 64x32_b8 (0x20000) + DS_READ_32x32_B8_ALT2, fp8 x fp8 mmac 16x16x32
// Raw accumulators are dumped per lane; the python side derives / checks the mapping.
#include <hip/hip_runtime.h>
#include <cstdint>
#include "numeric_types.h"
#include "intrinsic_mls_ds.h"
#include "intrinsic_mls_ds_b8.h"
#include "wait.h"

namespace {

constexpr int kKvLdsBytes = 0;
constexpr int kQLdsBytes  = 4096;

__device__ __forceinline__ int col_of(int lane, int min_tile_n, int vec) {
    return (lane >> 4) * 8 + min_tile_n * 4 + vec;
}

}  // namespace

__global__ __launch_bounds__(64) void msa128_fp8_v0_kernel(
        const uint8_t* __restrict__ q,       // [16, 128]
        const uint8_t* __restrict__ k,       // 32 rows, row stride kv_stride bytes
        const uint8_t* __restrict__ v,       // 32 rows, row stride kv_stride bytes
        int kv_stride,
        int n_valid,                         // valid token prefix, 1..32
        int use_nm_filter,                   // 1: srsrc[3] nm_filter = 32 - n_valid
        float p_mul,
        float* __restrict__ s_out,           // [2 n_tile][64 lane][4]
        uint32_t* __restrict__ p_out,        // [64 lane][2]
        float* __restrict__ o_out) {         // [2 chunk][2 tile32][2 md][64 lane][4]
    __shared__ __attribute__((aligned(1024))) int8_t smem[8192];
    const int lane = threadIdx.x;
    const int lds_base = static_cast<int>(reinterpret_cast<size_t>(smem));

    // ---------------- Q ----------------
    union_vec16_fp8 q_reg[2];
    {
        vec4_uint q_srsrc;
        *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(q));
        q_srsrc[2] = 128;
        q_srsrc[3] = 0;
        inline_matrix_load_128x16_b8_lds_trans<0, 1>(smem, q_srsrc, kQLdsBytes, 0);
        flash::wait_buffer_data_arrived<true>(0);
        int q_lds = lds_base + kQLdsBytes;
        DS_READ_MATRIX_64x16_B8(q_lds,        q_reg[0].i32x4, true)
        DS_READ_MATRIX_64x16_B8(q_lds + 1024, q_reg[1].i32x4, true)
        flash::wait_lds_data_arrived<true>(0);
    }

    const int nm_filter = use_nm_filter ? inline_min_max<0, 32>(32 - n_valid) : 0;

    // ---------------- QK ----------------
    union_vec4_fp32 s_acc[2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_acc[n].f32[i] = 0.f;
    }

    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        vec4_uint k_srsrc;
        *(uint64_t*)&k_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(k) + c * 64);
        k_srsrc[2] = kv_stride;
        k_srsrc[3] = (nm_filter << 8) + 0x40000;
        inline_matrix_load_64x32_b8_lds_rearrange<0, 1>(smem, k_srsrc, kKvLdsBytes, 0);
        flash::wait_buffer_data_arrived<true>(0);

        union_vec16_fp8 k_regs[2];
        int k_lds = lds_base + kKvLdsBytes;
        DS_READ_MATRIX_64x16_B8(k_lds,        k_regs[0].i32x4, true)
        DS_READ_MATRIX_64x16_B8(k_lds + 1024, k_regs[1].i32x4, true)
        flash::wait_lds_data_arrived<true>(0);

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                s_acc[n].f32 = mmac_4interleave_b8<int8_t, float>(
                    q_reg[c].i8x8[kk], k_regs[n].i8x8[kk], s_acc[n].f32);
            }
        }
    }

    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_out[(n * 64 + lane) * 4 + i] = s_acc[n].f32[i];
    }

    // ---------------- mask + P8 pack ----------------
    union {
        int32_t i32[2];
        vec8_int8 i8x8;
    } p8;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        float p[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = col_of(lane, n, i) < n_valid ? s_acc[n].f32[i] * p_mul : 0.f;
        }
        int w = 0;
        w = __builtin_hcu_cvt_pk_fp8_f32(p[0], p[1], w, false);
        w = __builtin_hcu_cvt_pk_fp8_f32(p[2], p[3], w, true);
        p8.i32[n] = w;
    }
    p_out[lane * 2 + 0] = static_cast<uint32_t>(p8.i32[0]);
    p_out[lane * 2 + 1] = static_cast<uint32_t>(p8.i32[1]);

    // ---------------- PV ----------------
    union_vec4_fp32 o_acc[2][2][2];
    #pragma unroll
    for (int c = 0; c < 2; ++c)
        #pragma unroll
        for (int t = 0; t < 2; ++t)
            #pragma unroll
            for (int md = 0; md < 2; ++md)
                #pragma unroll
                for (int i = 0; i < 4; ++i) o_acc[c][t][md].f32[i] = 0.f;

    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        vec4_uint v_srsrc;
        *(uint64_t*)&v_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(v) + c * 64);
        v_srsrc[2] = kv_stride;
        v_srsrc[3] = (nm_filter << 8) + 0x20000;
        inline_matrix_load_64x32_b8_lds_rearrange<0, 1>(smem, v_srsrc, kKvLdsBytes, 0);
        flash::wait_buffer_data_arrived<true>(0);

        union_vec16_fp8 v_regs[2];
        int v_lds = lds_base + kKvLdsBytes;
        DS_READ_MATRIX_32x32_B8_ALT2(v_lds,      v_regs[0].i32x4, false)
        DS_READ_MATRIX_32x32_B8_ALT2(v_lds + 32, v_regs[1].i32x4, false)
        flash::wait_lds_data_arrived<true>(0);

        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int md = 0; md < 2; ++md) {
                union {
                    int32_t i32[2];
                    vec8_int8 i8x8;
                } vb;
                vb.i32[0] = v_regs[t].i32[md * 2 + 0];
                vb.i32[1] = v_regs[t].i32[md * 2 + 1];
                o_acc[c][t][md].f32 = mmac_4interleave_b8<int8_t, float>(
                    p8.i8x8, vb.i8x8, o_acc[c][t][md].f32);
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < 2; ++c)
        #pragma unroll
        for (int t = 0; t < 2; ++t)
            #pragma unroll
            for (int md = 0; md < 2; ++md) {
                int tile = (c * 2 + t) * 2 + md;
                #pragma unroll
                for (int i = 0; i < 4; ++i) o_out[(tile * 64 + lane) * 4 + i] = o_acc[c][t][md].f32[i];
            }
}

extern "C" int msa128_fp8_v0_launch(
        const void* q, const void* k, const void* v, int kv_stride, int n_valid, int use_nm_filter,
        float p_mul, void* s_out, void* p_out, void* o_out) {
    hipLaunchKernelGGL(msa128_fp8_v0_kernel, dim3(1), dim3(64), 0, 0,
                       static_cast<const uint8_t*>(q), static_cast<const uint8_t*>(k),
                       static_cast<const uint8_t*>(v), kv_stride, n_valid, use_nm_filter, p_mul,
                       static_cast<float*>(s_out), static_cast<uint32_t*>(p_out),
                       static_cast<float*>(o_out));
    hipError_t err = hipDeviceSynchronize();
    return static_cast<int>(err);
}
