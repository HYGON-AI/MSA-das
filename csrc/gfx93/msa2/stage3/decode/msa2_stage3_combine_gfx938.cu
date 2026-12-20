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
    const int64_t row = blockIdx.y;
    const int head = blockIdx.x * kWaves + threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const int64_t input_head = row * Splits * kHeads + head;
    const int64_t output_head = row * kHeads + head;
    // The same LSE values apply to all 192 columns of this head.
    // Load them uniformly instead of shuffling weights across a wave.
    float exponent[Splits];
    #pragma unroll
    for (int i = 0; i < Splits; ++i) {
        const float l = partial_lse[input_head + i * kHeads];
        exponent[i] = isfinite(l) ? l : -INFINITY;
    }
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

    float maximum = exponent[0];
    #pragma unroll
    for (int i = 1; i < Splits; ++i) maximum = fmaxf(maximum, exponent[i]);
    const bool live = maximum != -INFINITY;
    // Preserve the original XOR reduction order and the FP32 weights.
    float sums[Splits];
    #pragma unroll
    for (int i = 0; i < Splits; ++i)
        sums[i] = exponent[i] = exp2f((exponent[i] - (live ? maximum : 0.0f)) * kLog2E);
    #pragma unroll
    for (int delta = Splits / 2; delta > 0; delta /= 2) {
        #pragma unroll
        for (int i = 0; i < delta; ++i) sums[i] += sums[i + delta];
    }
    const float sum = sums[0];

    float output[kColumns]{};
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        const float w = exponent[s] / (live ? sum : 1.0f);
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
    const dim3 grid(kHeads / kWaves, rows);
    constexpr int threads = kWave * kWaves;
    switch (splits) {
        case 1: combine_kernel<1><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 2: combine_kernel<2><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 4: combine_kernel<4><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 8: combine_kernel<8><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
    }
}

}  // namespace msa2_stage3
