#include <hip/hip_runtime.h>

#include "../common/msa2_stage3_launch.h"

namespace msa2_stage3 {
namespace {

constexpr int kWave = 64;
constexpr int kWaves = 4;
constexpr int kStripes = kVDim / kWave;
static_assert(kVDim == kStripes * kWave);

// The 16-lane DPP row contains one S16 group or two identical S8 groups.
// At each step the data repeat every 2 * Delta lanes, so rotating by
// Delta pairs the same terms as XOR. Finish inside each four-lane quad.
template<int Delta, bool Maximum>
__device__ __forceinline__ float reduce_splits(float x) {
    constexpr int ctrl = Delta == 8 ? 0x128 : Delta == 4 ? 0x124 : Delta == 2 ? 0x4e : 0xb1;
    const float y = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), ctrl, 0xf, 0xf, true));
    const float z = Maximum ? fmaxf(x, y) : x + y;
    if constexpr (Delta > 1) return reduce_splits<Delta / 2, Maximum>(z);
    return z;
}

template<bool Mask, int Splits, int Columns>
__device__ __forceinline__ void accumulate(
    const float (&weights)[Splits], const float (&values)[Splits][Columns], float (&output)[Columns]) {
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        const float w = weights[s];
        #pragma unroll
        for (int d = 0; d < Columns; ++d) {
            // Empty or underflowed splits can contain NaNs in partial_o.
            const float v = (!Mask || w > 0.0f) ? values[s][d] : 0.0f;
            output[d] = fmaf(w, v, output[d]);
        }
    }
}

template<int Splits, int Waves = kWaves, int Pack = 1>
__global__ __launch_bounds__(kWave * Waves) void combine_kernel(
    const float* partial_o, const float* partial_lse, c10::BFloat16* out, float* lse) {
    // Pack is both the heads per wave and adjacent elements per lane in a stripe.
    static_assert(Pack == 1 || (Pack == 4 && Splits == 2));
    static_assert(kHeads % (Waves * Pack) == 0);
    constexpr int lanes = kWave / Pack;
    constexpr int columns = kStripes * Pack;
    const int64_t row = Pack == 4 ? gridDim.y - 1 - blockIdx.y : blockIdx.y;
    const int head = blockIdx.x * (Waves * Pack) + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int64_t input_head = row * Splits * kHeads + head;
    const int64_t output_head = row * kHeads + head;

    // S8/S16 load all LSEs in one instruction. For fewer splits each
    // lane computes the weights locally. Preload O before reducing.
    constexpr int count = Splits >= 8 ? 1 : Splits;
    float logits[count];
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const int split = Splits >= 8 ? lane % Splits : i;
        const float l = partial_lse[input_head + split * kHeads];
        logits[i] = isfinite(l) ? l : -INFINITY;
    }
    const float* parts = partial_o + input_head * kVDim + lane * Pack;
    float values[Splits][columns];
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        // memcpy also permits slices with only element alignment.
        #pragma unroll
        for (int d = 0; d < kStripes; ++d)
            __builtin_memcpy(values[s] + d * Pack, parts + s * kHeads * kVDim + d * kWave, Pack * sizeof(float));
    }

    float maximum, sum, weights[Splits];
    bool live, all_positive = false;
    if constexpr (Splits >= 8) {
        maximum = reduce_splits<Splits / 2, true>(logits[0]);
        live = maximum != -INFINITY;
        const float local = exp2f((logits[0] - (live ? maximum : 0.0f)) * kLog2E);
        sum = reduce_splits<Splits / 2, false>(local);
        const float weight = local / (live ? sum : 1.0f);
        all_positive = __all(weight > 0.0f);
        #pragma unroll
        for (int i = 0; i < Splits; ++i)
            weights[i] = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(weight), i));
    } else {
        maximum = logits[0];
        #pragma unroll
        for (int i = 1; i < Splits; ++i) maximum = fmaxf(maximum, logits[i]);
        live = maximum != -INFINITY;
        float sums[Splits];
        #pragma unroll
        for (int i = 0; i < Splits; ++i)
            sums[i] = weights[i] = exp2f((logits[i] - (live ? maximum : 0.0f)) * kLog2E);
        #pragma unroll
        for (int delta = Splits / 2; delta > 0; delta /= 2) {
            #pragma unroll
            for (int i = 0; i < delta; ++i) sums[i] += sums[i + delta];
        }
        sum = sums[0];
        #pragma unroll
        for (int i = 0; i < Splits; ++i) weights[i] /= live ? sum : 1.0f;
    }

    float output[columns]{};
    if (all_positive) {
        accumulate<false>(weights, values, output);
    } else {
        accumulate<true>(weights, values, output);
    }
    if (lse && lane == 0) lse[output_head] = live ? maximum + logf(sum) : -INFINITY;
    #pragma unroll
    for (int d = 0; d < kStripes; ++d) {
        c10::BFloat16 packed[Pack];
        #pragma unroll
        for (int i = 0; i < Pack; ++i) packed[i] = c10::BFloat16(output[d * Pack + i]);
        __builtin_memcpy(out + output_head * kVDim + d * kWave + lane * Pack, packed, sizeof(packed));
    }
}

}  // namespace

void launch_combine(
    const float* partial_o, const float* partial_lse, c10::BFloat16* out, float* lse,
    int rows, int splits, hipStream_t stream) {
    // Give the one-row S16 reduction 64 CTAs instead of 32. With two
    // rows the regular four-wave grid already provides this parallelism.
    if (splits == 16 && rows == 1) {
        constexpr int waves = 2;
        combine_kernel<16, waves><<<kHeads / waves, kWave * waves, 0, stream>>>(partial_o, partial_lse, out, lse);
        return;
    }
    const dim3 grid(kHeads / kWaves, rows);
    constexpr int threads = kWave * kWaves;
    // At 16 rows even the packed grid has 128 CTAs. Visit the most
    // recently written partial rows first to improve cache reuse.
    if (splits == 2 && rows >= 16) {
        constexpr int pack = 4;
        const dim3 packed_grid(kHeads / (kWaves * pack), rows);
        combine_kernel<2, kWaves, pack><<<packed_grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse);
        return;
    }
    switch (splits) {
        case 1: combine_kernel<1><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 2: combine_kernel<2><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 4: combine_kernel<4><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 8: combine_kernel<8><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
        case 16: combine_kernel<16><<<grid, threads, 0, stream>>>(partial_o, partial_lse, out, lse); break;
    }
}

}  // namespace msa2_stage3
