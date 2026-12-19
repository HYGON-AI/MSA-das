#include <hip/hip_runtime.h>

#include "../common/msa2_stage3_launch.h"

namespace msa2_stage3 {
namespace {

constexpr int kWave = 64;
constexpr int kWaves = 4;
constexpr int kColumns = kVDim / kWave;
static_assert(kVDim == kColumns * kWave && kHeads % kWaves == 0);

template<int Splits>
__global__ __launch_bounds__(kWave * kWaves) void combine_kernel(
    const float* partial_o, const float* partial_lse, c10::BFloat16* out, float* lse) {
    const int64_t row = blockIdx.x;
    const int head = blockIdx.y * kWaves + threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const int64_t input_head = row * Splits * kHeads + head;
    const int64_t output_head = row * kHeads + head;
    const float raw_lse = partial_lse[input_head + (lane % Splits) * kHeads];
    const float local_lse = isfinite(raw_lse) ? raw_lse : -INFINITY;

    // One wave owns one head. Issue the independent, coalesced FP32 loads
    // before the LSE reduction so the split loop has no dependent loads.
    const float* parts = partial_o + input_head * kVDim + lane;
    float values[Splits][kColumns];
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        #pragma unroll
        for (int d = 0; d < kColumns; ++d)
            values[s][d] = parts[s * kHeads * kVDim + d * kWave];
    }

    float maximum = local_lse;
    #pragma unroll
    for (int delta = Splits / 2; delta > 0; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, delta, Splits));
    const bool live = maximum != -INFINITY;
    const float weight = exp2f((local_lse - (live ? maximum : 0.0f)) * kLog2E);
    float sum = weight;
    #pragma unroll
    for (int delta = Splits / 2; delta > 0; delta /= 2)
        sum += __shfl_xor(sum, delta, Splits);
    const float normalized = weight / (live ? sum : 1.0f);

    float output[kColumns]{};
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        // All subgroups calculated the same weights. Broadcast from the first.
        const float w = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(normalized), s));
        #pragma unroll
        for (int d = 0; d < kColumns; ++d) {
            // Empty or underflowed splits can contain NaNs in partial_o.
            output[d] = fmaf(w, w > 0.0f ? values[s][d] : 0.0f, output[d]);
        }
    }
    if (lse && lane == 0) lse[output_head] = live ? maximum + logf(sum) : -INFINITY;
    #pragma unroll
    for (int d = 0; d < kColumns; ++d)
        out[output_head * kVDim + d * kWave + lane] = c10::BFloat16(output[d]);
}

}  // namespace

void launch_combine(
    const float* partial_o, const float* partial_lse, c10::BFloat16* out, float* lse,
    int rows, int splits, hipStream_t stream) {
    const dim3 grid(rows, kHeads / kWaves);
    constexpr int threads = kWave * kWaves;
    switch (splits) {
        case 1: combine_kernel<1><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 2: combine_kernel<2><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 4: combine_kernel<4><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 8: combine_kernel<8><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
    }
}

}  // namespace msa2_stage3
