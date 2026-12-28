#include <math.h>

#include "msa2_stage1_common.cuh"

namespace msa2_stage1 {
namespace {

#if defined(__gfx938__)

struct Append {
    const c10::BFloat16* fresh;
    const c10::BFloat16* previous;
    int past;

    __device__ __forceinline__ const c10::BFloat16* row(int position) const {
        return position < past
            ? previous + (position % kBlockTokens) * kHeadDim
            : fresh + static_cast<int64_t>(position - past) * kHeadDim;
    }
};

#pragma float_control(precise, on, push)
#pragma clang fp contract(off)

template<int Xor>
__device__ __forceinline__ float exchange(float v) {
    if constexpr (Xor == 32) {
        return __shfl_xor(v, 32, kWaveSize);
    } else if constexpr (Xor == 8 || Xor == 4) {
        // Larger distances have already been reduced. Rotating this
        // 16-lane row by 8 or 4 reads the same value as the XOR partner.
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x120 | Xor, 0xf, 0xf, true));
    } else {
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x1f | (Xor << 10)));
    }
}

// Interleave the four independent reductions at each level, preserving
// the XOR tree and the original FP32 addition order for each token.
template<int Xor, int N>
__device__ __forceinline__ void add_lanes(float (&values)[N]) {
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        if constexpr (Xor == 1) {
            asm volatile("s_nop 1\n\tv_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                         : "+v"(values[j]));
        } else if constexpr (Xor == 2) {
            asm volatile("s_nop 1\n\tv_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
                         : "+v"(values[j]));
        } else {
            values[j] += exchange<Xor>(values[j]);
        }
    }
}

__device__ __forceinline__ float wave_amax(float value) {
    value = fmaxf(value, exchange<32>(value));
    value = fmaxf(value, exchange<16>(value));
    value = fmaxf(value, exchange<8>(value));
    value = fmaxf(value, exchange<4>(value));
    asm volatile("s_nop 1\n\tv_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "+v"(value));
    asm volatile("s_nop 1\n\tv_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "+v"(value));
    return value;
}

__device__ __forceinline__ float scale_fp8(float value, float scale) {
    constexpr float kFp8Max = 448.0f;
    return fminf(kFp8Max, fmaxf(-kFp8Max, value / scale));
}

__device__ __forceinline__ void pool_and_quantize(
    const CompressParams& p, Append append, int request, int block) {
    static_assert(kWaves == kCentersPerBlock && kHeadDim == 2 * kWaveSize);
    const int center = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    constexpr int kWindow = kBlockTokens / kCentersPerBlock;
    constexpr float kPoolScale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int first = block * kBlockTokens + center * kWindow;
    const int64_t output = center_index(physical_page(p.pages, request, block), block, center);
    const float probe_low = static_cast<float>(p.probe[lane]);
    const float probe_high = static_cast<float>(p.probe[lane + kWaveSize]);

    float low[kWindow];
    float high[kWindow];
    float logits[kWindow];
    float maximum = -INFINITY;
    #pragma unroll
    for (int j = 0; j < kWindow; ++j) {
        const auto* token = append.row(first + j);
        low[j] = static_cast<float>(token[lane]);
        high[j] = static_cast<float>(token[lane + kWaveSize]);
        logits[j] = low[j] * probe_low + high[j] * probe_high;
    }
    add_lanes<32>(logits);
    add_lanes<16>(logits);
    add_lanes<8>(logits);
    add_lanes<4>(logits);
    add_lanes<2>(logits);
    add_lanes<1>(logits);
    #pragma unroll
    for (int j = 0; j < kWindow; ++j) {
        logits[j] *= kPoolScale;
        maximum = fmaxf(maximum, logits[j]);
    }
    // An XOR tree gives the same mathematical sum to every lane. Broadcast
    // the lane-zero result to also fix the final FP32 rounding for all lanes.
    float weights[kWindow];
    float denom = 0.0f;
    #pragma unroll
    for (int j = 0; j < kWindow; ++j) {
        const float logit = __shfl(logits[j], 0, kWaveSize);
        const float max_logit = __shfl(maximum, 0, kWaveSize);
        weights[j] = __ocml_exp_f32(logit - max_logit);
        denom += weights[j];
    }
    float pooled_low = 0.0f;
    float pooled_high = 0.0f;
    #pragma unroll
    for (int j = 0; j < kWindow; ++j) {
        const float weight = weights[j] / denom;
        pooled_low += weight * low[j];
        pooled_high += weight * high[j];
    }
    const float rounded_low = static_cast<float>(c10::BFloat16(pooled_low));
    const float rounded_high = static_cast<float>(c10::BFloat16(pooled_high));
    const float amax = wave_amax(fmaxf(fabsf(rounded_low), fabsf(rounded_high)));
    const float scale = amax == 0.0f ? 1.0f :
        fmaxf(amax / 448.0f, 0x1.0p-126f);
    auto* codes = p.k_cache + output * kHeadDim;
    // Keep division and saturation in FP32 before the paired E4M3 conversion.
    const int packed = __builtin_hcu_cvt_pk_fp8_f32(
        scale_fp8(rounded_low, scale), scale_fp8(rounded_high, scale), 0, false);
    codes[lane] = static_cast<uint8_t>(packed);
    codes[lane + kWaveSize] = static_cast<uint8_t>(packed >> 8);
    if (lane == 0) p.k_scale[output] = scale;
}

#pragma float_control(pop)

#endif  // __gfx938__

template<bool SingleToken>
__global__ void stage1_compress_fp8_gfx938(CompressParams p) {
#if defined(__gfx938__)
    const int request = (SingleToken || p.tiles_per_request == 1) ? blockIdx.x : blockIdx.x / p.tiles_per_request;
    const int tile = SingleToken ? 0 : blockIdx.x - request * p.tiles_per_request;
    const int begin = p.offsets[request];
    const int end = p.offsets[request + 1];
    const int past = p.past_lens[request];
    if (begin < 0 || end < begin || end > p.total_new || end - begin > (SingleToken ? 1 : p.max_new) ||
        past < 0 || static_cast<int64_t>(past) + end - begin >
            static_cast<int64_t>(p.pages.width) * kPageTokens) {
        __builtin_trap();
    }

    const int length = past + (end - begin);
    const int first_block = past / kBlockTokens;
    const int complete_blocks = length / kBlockTokens;
    if (tile != 0 && first_block + tile >= complete_blocks) return;

    const int64_t tail_offset = static_cast<int64_t>(request) * kBlockTokens * kHeadDim;
    const c10::BFloat16* fresh = p.index_k;
    if (begin < p.total_new) fresh += static_cast<int64_t>(begin) * kHeadDim;
    const Append append{fresh, p.raw_tail + tail_offset, past};
    if (first_block + tile < complete_blocks) {
        pool_and_quantize(p, append, request, first_block + tile);
    }
    // Only tile zero copies the live prefix of the separate output tail.
    // A single token cannot both finish a block and leave a new tail.
    if (tile == 0 && (!SingleToken || first_block == complete_blocks)) {
        constexpr int kPack = 8;
        static_assert(kThreads * kPack == kBlockTokens * kHeadDim);
        const int i = threadIdx.x * kPack;
        if (i < (length % kBlockTokens) * kHeadDim) {
            const auto* src = append.row(complete_blocks * kBlockTokens + i / kHeadDim) + i % kHeadDim;
            __builtin_memcpy(p.next_tail + tail_offset + i, src, kPack * sizeof(c10::BFloat16));
        }
    }
#else
    __builtin_trap();
#endif
}

}  // namespace

void launch_compress_fp8(const CompressParams& params, int grid, hipStream_t stream) {
    if (params.max_new == 1) {
        stage1_compress_fp8_gfx938<true><<<grid, kThreads, 0, stream>>>(params);
    } else {
        stage1_compress_fp8_gfx938<false><<<grid, kThreads, 0, stream>>>(params);
    }
}

}  // namespace msa2_stage1
