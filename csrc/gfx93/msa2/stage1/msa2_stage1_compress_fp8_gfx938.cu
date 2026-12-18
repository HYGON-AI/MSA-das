#include <math.h>

#include <c10/util/Float8_e4m3fn.h>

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

__device__ __forceinline__ float wave_sum(float value) {
    #pragma unroll
    for (int offset = kWaveSize / 2; offset > 0; offset /= 2) {
        value = value + __shfl_xor(value, offset, kWaveSize);
    }
    return value;
}

__device__ __forceinline__ float wave_amax(float value) {
    #pragma unroll
    for (int offset = kWaveSize / 2; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor(value, offset, kWaveSize));
    }
    return value;
}

__device__ __forceinline__ uint8_t encode_fp8(float value, float scale) {
    constexpr float kFp8Max = 448.0f;
    const float scaled = value / scale;
    return c10::Float8_e4m3fn(fminf(kFp8Max, fmaxf(-kFp8Max, scaled))).x;
}

template<int ScaleDim>
__device__ __forceinline__ void pool_and_quantize(
    const CompressParams& p, Append append, int request, int block) {
    const int center = threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;
    constexpr int kWindow = kBlockTokens / kCentersPerBlock;
    constexpr float kPoolScale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int first = block * kBlockTokens + center * kWindow;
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
        logits[j] = wave_sum(low[j] * probe_low + high[j] * probe_high) * kPoolScale;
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
    // D128 is local to one wave. Only D512 needs all four centers.
    float amax = wave_amax(fmaxf(fabsf(rounded_low), fabsf(rounded_high)));
    if constexpr (ScaleDim == 512) {
        static_assert(kWaves == kCentersPerBlock && kCentersPerBlock == 4);
        __shared__ float peaks[kCentersPerBlock];
        if (lane == 0) peaks[center] = amax;
        __syncthreads();
        amax = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    }
    const float scale = amax == 0.0f ? 1.0f :
        fmaxf(amax / 448.0f, 0x1.0p-126f);
    const int64_t output = center_index(physical_page(p.pages, request, block), block, center);
    auto* codes = p.k_cache + output * kHeadDim;
    codes[lane] = encode_fp8(rounded_low, scale);
    codes[lane + kWaveSize] = encode_fp8(rounded_high, scale);
    if constexpr (ScaleDim == 128) {
        if (lane == 0) p.k_scale[output] = scale;
    } else {
        if (threadIdx.x == 0) p.k_scale[output / kCentersPerBlock] = scale;
    }
}

#pragma float_control(pop)

#endif  // __gfx938__

template<int ScaleDim>
__global__ void stage1_compress_fp8_gfx938(CompressParams p) {
#if defined(__gfx938__)
    const int request = blockIdx.x / p.tiles_per_request;
    const int tile = blockIdx.x % p.tiles_per_request;
    const int begin = p.offsets[request];
    const int end = p.offsets[request + 1];
    const int past = p.past_lens[request];
    if (begin < 0 || end < begin || end > p.total_new || end - begin > p.max_new ||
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
        pool_and_quantize<ScaleDim>(p, append, request, first_block + tile);
    }
    // A separate output tail preserves the accepted prefix across draft
    // verification. Only the final incomplete block's prefix is live.
    if (tile == 0) {
        auto* next = p.next_tail + tail_offset;
        const int tail_start = complete_blocks * kBlockTokens;
        const int tail_elements = (length - tail_start) * kHeadDim;
        for (int i = threadIdx.x; i < tail_elements; i += kThreads) {
            next[i] = append.row(tail_start + i / kHeadDim)[i % kHeadDim];
        }
    }
#else
    __builtin_trap();
#endif
}

}  // namespace

void launch_compress_fp8(const CompressParams& params, int grid, int scale_dim, hipStream_t stream) {
    if (scale_dim == 128) {
        stage1_compress_fp8_gfx938<128><<<grid, kThreads, 0, stream>>>(params);
    } else {
        stage1_compress_fp8_gfx938<512><<<grid, kThreads, 0, stream>>>(params);
    }
}

}  // namespace msa2_stage1
