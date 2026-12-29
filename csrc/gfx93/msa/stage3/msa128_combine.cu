#include "gfx93/msa/stage3/msa128_combine.h"

// Fixed split-KV uses a half wave per head (a full wave for 32 splits).
// The variable-split fallback retains the original 16 lanes per head.

#include <utility>

#include <hute/tensor.hpp>
#include <hytlass/hytlass.h>
#include <hytlass/array.h>
#include <hytlass/numeric_types.h>

#include <kerutils/kerutils.cuh>

#include "params.h"
#include "utils.h"
#define CUDART_L2E_F            1.442695041F

using namespace hute;

namespace msa128::stage3 {

template<typename ElementT, int HEAD_DIM_V, int BLOCK_SIZE_M, int MAX_SPLITS, int NUM_THREADS, bool USE_SPLIT_KV=false>
__global__ void __launch_bounds__(NUM_THREADS, 1)
flash_fwd_mla_combine_kernel(const CombineParams params) {
    static_assert(NUM_THREADS/64 == BLOCK_SIZE_M);
    static_assert(HEAD_DIM_V == 128);
    static_assert(MAX_SPLITS == 16);
    constexpr int FLOATS_PER_THREAD = 8;
    constexpr int LANES_PER_HEAD = HEAD_DIM_V / FLOATS_PER_THREAD;
    constexpr int HEADS_PER_WARP = 64 / LANES_PER_HEAD;
    constexpr int HEADS_PER_CTA = BLOCK_SIZE_M * HEADS_PER_WARP;
    static_assert(LANES_PER_HEAD == 16);
    static_assert(HEADS_PER_WARP == 4);

    const int batch_idx = blockIdx.x;
    const int s_q_idx = blockIdx.y;
    const int h_block_idx = blockIdx.z;
    const int warp_idx = threadIdx.x / 64;
    const int lane_idx = threadIdx.x % 64;
    const int sub_head = lane_idx / LANES_PER_HEAD;
    const int lane_in_head = lane_idx % LANES_PER_HEAD;
    const int local_head = warp_idx * HEADS_PER_WARP + sub_head;

    int num_valid_heads = std::min(HEADS_PER_CTA, params.h_q - HEADS_PER_CTA*h_block_idx);
    if (local_head >= num_valid_heads) {
        return;
    }

    int start_split_idx;
    int my_num_splits;
    if constexpr (USE_SPLIT_KV)
    {
        start_split_idx = batch_idx * params.num_splits;
        my_num_splits = params.num_splits;
    }
    else
    {
        start_split_idx = __ldg(params.num_splits_ptr + batch_idx);
        int end_split_idx = __ldg(params.num_splits_ptr + batch_idx + 1);
        my_num_splits = end_split_idx - start_split_idx;
        if (my_num_splits == 0) {
            return;
        }
    }

    Tensor gLseAccum = make_tensor(
        make_gmem_ptr((float*)params.lse_accum + start_split_idx*params.stride_lse_accum_split + s_q_idx*params.stride_lse_accum_s_q + h_block_idx*HEADS_PER_CTA),
        Shape<Int<MAX_SPLITS>, Int<HEADS_PER_CTA>>{},
        make_stride(params.stride_lse_accum_split, _1{})
    );
    Tensor gLse = make_tensor(
        make_gmem_ptr((float*)params.lse + batch_idx*params.stride_lse_b + s_q_idx*params.stride_lse_s_q + h_block_idx*HEADS_PER_CTA),
        Shape<Int<HEADS_PER_CTA>>{},
        Stride<_1>{}
    );

    constexpr int SPLITS_PER_LANE = (MAX_SPLITS + LANES_PER_HEAD - 1) / LANES_PER_HEAD;
    float scales[MAX_SPLITS];
    {
        float lse_v[SPLITS_PER_LANE];
        float max_lse = -INFINITY;
        #pragma unroll
        for (int r = 0; r < SPLITS_PER_LANE; ++r) {
            const int split_idx = lane_in_head + r * LANES_PER_HEAD;
            float v = split_idx < my_num_splits ? gLseAccum(split_idx, local_head) : -INFINITY;
            v = (v == v && !flash::is_positive_infinity(v)) ? v : -INFINITY;
            lse_v[r] = v;
            max_lse = max(max_lse, v);              // 先在 lane 内归约
        }
        HYTLASS_PRAGMA_UNROLL
        for (int offset = LANES_PER_HEAD / 2; offset >= 1; offset /= 2)
            max_lse = max(max_lse, __shfl_xor(max_lse, offset, 64));
        max_lse = max_lse == -INFINITY ? 0.0f : max_lse;

        float sum_lse = 0.f;
        #pragma unroll
        for (int r = 0; r < SPLITS_PER_LANE; ++r)
            sum_lse += __builtin_amdgcn_exp2f((lse_v[r] - max_lse) * CUDART_L2E_F);
        HYTLASS_PRAGMA_UNROLL
        for (int offset = LANES_PER_HEAD / 2; offset >= 1; offset /= 2)
            sum_lse = sum_lse + __shfl_xor(sum_lse, offset, 64);

        float global_lse = (sum_lse == 0.f || sum_lse == -INFINITY || sum_lse != sum_lse) ? INFINITY : logf(sum_lse) + max_lse;
        if (lane_in_head == 0)
            gLse(local_head) = global_lse;

        float my_scale[SPLITS_PER_LANE];
        #pragma unroll
        for (int r = 0; r < SPLITS_PER_LANE; ++r) {
            my_scale[r] = 0.f;
            if (lane_in_head + r * LANES_PER_HEAD < my_num_splits) {
                float s = __builtin_amdgcn_exp2f((lse_v[r] - global_lse) * CUDART_L2E_F);
                my_scale[r] = s > 0.f ? s : 0.f;
            }
        }

        const int group_base = sub_head * LANES_PER_HEAD;
        #pragma unroll
        for (int s = 0; s < MAX_SPLITS; ++s)   // s 是编译期常量，my_scale 下标是静态的
            scales[s] = __shfl(my_scale[s / LANES_PER_HEAD], group_base + s % LANES_PER_HEAD, 64);
    }

    static_assert(HEAD_DIM_V % (LANES_PER_HEAD*4) == 0);
    constexpr int ELEMS_PER_THREAD = HEAD_DIM_V / (LANES_PER_HEAD*4);
    static_assert(ELEMS_PER_THREAD == 2);
    float* oaccum_ptr = params.o_accum + start_split_idx*params.stride_o_accum_split + s_q_idx*params.stride_o_accum_s_q + (h_block_idx*HEADS_PER_CTA + local_head)*params.stride_o_accum_h_q;

    float4 buf[2][ELEMS_PER_THREAD];
    HYTLASS_PRAGMA_UNROLL
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        buf[0][i] = *(float4*)(oaccum_ptr + lane_in_head*8 + i*4);
    }
    if (my_num_splits > 1) {
        HYTLASS_PRAGMA_UNROLL
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            buf[1][i] = *(float4*)(oaccum_ptr + 1*params.stride_o_accum_split + lane_in_head*8 + i*4);
        }
    }

    float4 result[ELEMS_PER_THREAD];
    HYTLASS_PRAGMA_UNROLL
    for (int i = 0; i < ELEMS_PER_THREAD; ++i)
        result[i] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int split = 0; split < MAX_SPLITS; ++split) {
        if (split >= my_num_splits) {
            continue;
        }
        const int st = split & 1;
        const float lse_scale = scales[split];
        if (lse_scale > 0.f) {
            HYTLASS_PRAGMA_UNROLL
            for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
                result[i].x += lse_scale * buf[st][i].x;
                result[i].y += lse_scale * buf[st][i].y;
                result[i].z += lse_scale * buf[st][i].z;
                result[i].w += lse_scale * buf[st][i].w;
            }
        }
        if (split + 2 < my_num_splits) {
            HYTLASS_PRAGMA_UNROLL
            for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
                buf[st][i] = *(float4*)(oaccum_ptr + (split + 2)*params.stride_o_accum_split + lane_in_head*8 + i*4);
            }
        }
    }

    auto float2bf16 = [] (float s) -> uint16_t {
        uint32_t x32 = reinterpret_cast<uint32_t const &>(s);
        #ifndef FLASH_MLA_BF16_TYPE
        #define FLASH_MLA_BF16_TYPE 0
        #endif
        #if FLASH_MLA_BF16_TYPE == 1
        x32 += 0x8000u;
        #endif
        return uint16_t(x32 >> 16);
    };

    const int h_q_idx = h_block_idx*HEADS_PER_CTA + local_head;
    ElementT* o_ptr = (ElementT*)params.out + batch_idx*params.stride_o_b + s_q_idx*params.stride_o_s_q + h_q_idx*params.stride_o_h_q + lane_in_head * 8;
    using result_type = hytlass::Array<ElementT, 2>;
    HYTLASS_PRAGMA_UNROLL
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        if constexpr(std::is_same_v<hytlass::bfloat16_t, ElementT>) {
            #if defined(__gfx938__)
            auto d0 =  __builtin_hcu_cvt_pk_bf16_f32(0, result[i].x, 0, result[i].y, 0);
            auto d1 =  __builtin_hcu_cvt_pk_bf16_f32(0, result[i].z, 0, result[i].w, 0);
            auto res0 = reinterpret_cast<result_type const &>(d0);
            auto res1 = reinterpret_cast<result_type const &>(d1);
            o_ptr[i * 4] = res0[0];
            o_ptr[i * 4 + 1] = res0[1];
            o_ptr[i * 4 + 2] = res1[0];
            o_ptr[i * 4 + 3] = res1[1];
            #else
            float4 data = result[i];
            o_ptr[i * 4].storage = float2bf16(data.x);
            o_ptr[i * 4 + 1].storage = float2bf16(data.y);
            o_ptr[i * 4 + 2].storage = float2bf16(data.z);
            o_ptr[i * 4 + 3].storage = float2bf16(data.w);
            #endif
        } else {
            auto d0 =  __builtin_hcu_cvt_pkrtz(result[i].x, result[i].y);
            auto d1 =  __builtin_hcu_cvt_pkrtz(result[i].z, result[i].w);
            auto res0 = reinterpret_cast<result_type const &>(d0);
            auto res1 = reinterpret_cast<result_type const &>(d1);
            o_ptr[i * 4] = res0[0];
            o_ptr[i * 4 + 1] = res0[1];
            o_ptr[i * 4 + 2] = res1[0];
            o_ptr[i * 4 + 3] = res1[1];
        }
    }
}

// After folding halves at distance 16 (32 splits only), each 16-lane row
// is periodic with period 2 * Delta. A row rotation is then equivalent to
// XOR for distances 8 and 4. Quad permutations handle distances 2 and 1.
template<int Delta, bool Maximum>
__device__ __forceinline__ float msa128_reduce_splits(float x) {
    constexpr int ctrl = Delta == 8 ? 0x128 : Delta == 4 ? 0x124 : Delta == 2 ? 0x4e : 0xb1;
    const float y = Delta == 16
        ? __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401f))
        : __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), ctrl, 0xf, 0xf, true));
    const float z = Maximum ? max(x, y) : x + y;
    if constexpr (Delta > 1) return msa128_reduce_splits<Delta / 2, Maximum>(z);
    return z;
}

// One half wave per head. Lane i reads four consecutive FP32 channels.
// For 32 splits each half covers 16 splits of the same head.
template<typename ElementT, int Splits, int Threads>
__global__ void __launch_bounds__(Threads)
flash_fwd_mla_combine_kernel_fixed(const CombineParams params) {
    static_assert(Splits >= 2 && Splits <= 32 && (Splits & (Splits - 1)) == 0);
    constexpr int heads_per_wave = Splits == 32 ? 1 : 2;
    constexpr int count = Splits == 32 ? 16 : Splits;
    const int batch_idx = blockIdx.x;
    const int s_q_idx = blockIdx.y;
    const int lane = threadIdx.x % 64;
    const int wave = blockIdx.z * (Threads / 64) + threadIdx.x / 64;
    const int head_idx = wave * heads_per_wave + (Splits == 32 ? 0 : lane / 32);
    if (head_idx >= params.h_q) return;
    const int dim = (lane % 32) * 4;
    const int split_begin = Splits == 32 ? (lane / 32) * 16 : 0;
    const int64_t base = int64_t(batch_idx) * Splits;
    const float* lse = params.lse_accum + base * params.stride_lse_accum_split
        + s_q_idx * params.stride_lse_accum_s_q + head_idx;
    const float* part = params.o_accum + (base + split_begin) * params.stride_o_accum_split
        + s_q_idx * params.stride_o_accum_s_q + head_idx * params.stride_o_accum_h_q + dim;
    // Repeat the LSE inputs within each half wave. For 32 splits, swap
    // halves of the input in lanes 32..63 so each half can broadcast
    // its own output weights from its first 16 lanes.
    const int index = (lane % Splits) ^ split_begin;
    float v = lse[index * params.stride_lse_accum_split];
    // Issue all partial-output loads before the LSE reduction.
    float4 buffer[count];
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        buffer[i] = *reinterpret_cast<const float4*>(part + i * params.stride_o_accum_split);
    }

    v = (v == v && !flash::is_positive_infinity(v)) ? v : -INFINITY;
    float m = msa128_reduce_splits<Splits / 2, true>(v);
    m = m == -INFINITY ? 0.f : m;
    const float local = __builtin_amdgcn_exp2f((v - m) * CUDART_L2E_F);
    const float sum = msa128_reduce_splits<Splits / 2, false>(local);
    const float global_lse = (sum == 0.f || sum != sum) ? INFINITY : logf(sum) + m;
    if (lane % (64 / heads_per_wave) == 0)
        params.lse[batch_idx * params.stride_lse_b + head_idx * params.s_q + s_q_idx] =
            global_lse == INFINITY ? -INFINITY : global_lse;
    const float scale = __builtin_amdgcn_exp2f((v - global_lse) * CUDART_L2E_F);
    float4 result = {0.f, 0.f, 0.f, 0.f};
    // ds_swizzle selects a constant source lane within each 32-lane half.
    float weights[count];
    [&]<int... I>(std::integer_sequence<int, I...>) {
        ((weights[I] = __int_as_float(
            __builtin_amdgcn_ds_swizzle(__float_as_int(scale), I << 5))), ...);
    }(std::make_integer_sequence<int, count>{});
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const float weight = weights[i];
        const float4 x = buffer[i];
        // Empty splits can carry NaNs. Zero times NaN would poison the sum.
        if (weight > 0.f) {
            result.x += weight * x.x;
            result.y += weight * x.y;
            result.z += weight * x.z;
            result.w += weight * x.w;
        }
    }
    if constexpr (Splits == 32) {
        result.x += __shfl_xor(result.x, 32, 64);
        result.y += __shfl_xor(result.y, 32, 64);
        result.z += __shfl_xor(result.z, 32, 64);
        result.w += __shfl_xor(result.w, 32, 64);
        if (lane >= 32) return;
    }
    ElementT* o_ptr = static_cast<ElementT*>(params.out)
        + batch_idx * params.stride_o_b + s_q_idx * params.stride_o_s_q
        + head_idx * params.stride_o_h_q + dim;
    using result_type = hytlass::Array<ElementT, 2>;
    if constexpr (std::is_same_v<hytlass::bfloat16_t, ElementT>) {
        #if defined(__gfx938__)
        auto d0 = __builtin_hcu_cvt_pk_bf16_f32(0, result.x, 0, result.y, 0);
        auto d1 = __builtin_hcu_cvt_pk_bf16_f32(0, result.z, 0, result.w, 0);
        auto res0 = reinterpret_cast<result_type const &>(d0);
        auto res1 = reinterpret_cast<result_type const &>(d1);
        o_ptr[0] = res0[0];
        o_ptr[1] = res0[1];
        o_ptr[2] = res1[0];
        o_ptr[3] = res1[1];
        #else
        auto float2bf16 = [] (float s) -> uint16_t {
            uint32_t x32 = reinterpret_cast<uint32_t const &>(s);
            #if FLASH_MLA_BF16_TYPE == 1
            x32 += 0x8000u;
            #endif
            return uint16_t(x32 >> 16);
        };
        o_ptr[0].storage = float2bf16(result.x);
        o_ptr[1].storage = float2bf16(result.y);
        o_ptr[2].storage = float2bf16(result.z);
        o_ptr[3].storage = float2bf16(result.w);
        #endif
    } else {
        auto d0 = __builtin_hcu_cvt_pkrtz(result.x, result.y);
        auto d1 = __builtin_hcu_cvt_pkrtz(result.z, result.w);
        auto res0 = reinterpret_cast<result_type const &>(d0);
        auto res1 = reinterpret_cast<result_type const &>(d1);
        o_ptr[0] = res0[0];
        o_ptr[1] = res0[1];
        o_ptr[2] = res1[0];
        o_ptr[3] = res1[1];
    }
}

template<typename ElementT>
void msa128_combine_launch(CombineParams &params) {
    static constexpr int HEAD_DIM_V = 128;
    constexpr int BLOCK_SIZE_M = 4;
    constexpr int HEADS_PER_CTA = BLOCK_SIZE_M * 4;
    constexpr int NUM_THREADS = BLOCK_SIZE_M*64;
    constexpr int NUM_SPLITS = 16;
    FLASH_ASSERT(params.d_v == HEAD_DIM_V);
    if (params.use_split_kv) {
        auto launch = [&](auto split_count) {
            constexpr int splits = decltype(split_count)::value;
            constexpr int threads = 128;
            constexpr int heads = (threads / 64) * (splits == 32 ? 1 : 2);
            flash_fwd_mla_combine_kernel_fixed<ElementT, splits, threads>
                <<<dim3(params.b, params.s_q, ku::ceil_div(params.h_q, heads)),
                    threads, 0, params.stream>>>(params);
        };
        switch (params.num_splits) {
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
            case 16: launch(std::integral_constant<int, 16>{}); break;
            case 32: launch(std::integral_constant<int, 32>{}); break;
            default: FLASH_ASSERT(false);
        }
    } else {
        FLASH_ASSERT(params.num_sm_parts <= NUM_SPLITS);
        auto combine_kernel = &flash_fwd_mla_combine_kernel<ElementT, HEAD_DIM_V, BLOCK_SIZE_M, NUM_SPLITS, NUM_THREADS>;
        combine_kernel<<<dim3(params.b, params.s_q, ku::ceil_div(params.h_q, HEADS_PER_CTA)),
            NUM_THREADS,
            0,
            params.stream>>>(params);
    }

    CHECK_CUDA_KERNEL_LAUNCH();
}

template<typename ElementT>
void run_msa128_combine_kernel(CombineParams &params) {
    msa128_combine_launch<ElementT>(params);
}

template void run_msa128_combine_kernel<hytlass::bfloat16_t>(CombineParams &params);

#ifndef FLASH_MLA_DISABLE_FP16
template void run_msa128_combine_kernel<hytlass::half_t>(CombineParams &params);
#endif

}  // namespace msa128::stage3
