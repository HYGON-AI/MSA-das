#include <hip/hip_runtime.h>

#include "msa2_stage3_launch.h"

namespace msa2_stage3 {
namespace {

constexpr int kWave = 64;
constexpr int kWaves = 4;
constexpr int kMaxSplits = 8;

__global__ __launch_bounds__(kWave * kWaves) void combine_kernel(
    const float* partial_o, const float* partial_lse, c10::BFloat16* out, float* lse, int splits) {
    const int64_t row = blockIdx.x;
    const int head = blockIdx.y * kWaves + threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const int split = lane % kMaxSplits;
    const float* split_lse = partial_lse + row * splits * kHeads + head;
    const float raw_lse = split < splits ? split_lse[split * kHeads] : -INFINITY;
    const float local_lse = isfinite(raw_lse) ? raw_lse : -INFINITY;
    float maximum = local_lse;
#pragma unroll
    for (int delta = kMaxSplits / 2; delta > 0; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, delta, kMaxSplits));

    const int64_t output_head = row * kHeads + head;
    float output[kVDim / kWave]{};
    float final_lse = -INFINITY;
    if (maximum != -INFINITY) {
        const float weight = exp2f((local_lse - maximum) * kLog2E);
        float sum = weight;
#pragma unroll
        for (int delta = kMaxSplits / 2; delta > 0; delta /= 2)
            sum += __shfl_xor(sum, delta, kMaxSplits);
        const float normalized_weight = weight / sum;
        final_lse = maximum + logf(sum);
        const float* parts = partial_o + (row * splits * kHeads + head) * kVDim;
        for (int s = 0; s < splits; ++s) {
            const float w = __shfl(normalized_weight, s, kMaxSplits);
            if (w > 0.0f) {
#pragma unroll
                for (int d = 0; d < kVDim / kWave; ++d)
                    output[d] += w * parts[s * kHeads * kVDim + d * kWave + lane];
            }
        }
    }
    if (lse && lane == 0) lse[output_head] = final_lse;
#pragma unroll
    for (int d = 0; d < kVDim / kWave; ++d)
        out[output_head * kVDim + d * kWave + lane] = c10::BFloat16(output[d]);
}

}  // namespace

void launch_combine(
    const float* partial_o, const float* partial_lse, c10::BFloat16* out, float* lse,
    int rows, int splits, hipStream_t stream) {
    combine_kernel<<<dim3(rows, kHeads / kWaves), kWave * kWaves, 0, stream>>>(
        partial_o, partial_lse, out, lse, splits);
}

}  // namespace msa2_stage3
