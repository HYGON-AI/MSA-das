#include <ATen/ATen.h>
#include <c10/hip/HIPStream.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPException.h>
#include <torch/library.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>
#include <limits>
#include "combine.h"

namespace msa2::stage3::decode {
constexpr int Heads = 128;
constexpr int ValueDim = 192;

// A small decode uses one wave per head across 64 workgroups per row.
// Once rows already fill the device, four heads share each wave.
template<int Splits, int Group>
__global__ void combine_kernel(const float* partial, const float* lse,
                               at::BFloat16* output, float* final_lse) {
    int lane = threadIdx.x % Group;
    constexpr int ValuesPerPanel = 64 / Group;
    int head = blockIdx.y * (blockDim.x / Group) + threadIdx.x / Group;
    int64_t row = blockIdx.x;
    int64_t base = row * Splits * Heads + head;
    float local = lse[base + (lane % Splits) * Heads];
    float maximum = local;
    for (int delta = Splits / 2; delta; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, delta, Splits));
    float weight = local == -INFINITY ? 0.0f : expf(local - maximum);
    float sum = weight;
    for (int delta = Splits / 2; delta; delta /= 2)
        sum += __shfl_xor(sum, delta, Splits);
    if (lane == 0)
        final_lse[row * Heads + head] = sum > 0 ? maximum + logf(sum) : -INFINITY;
    float values[3][ValuesPerPanel] = {};
    weight = sum > 0 ? weight / sum : 0;
    #pragma unroll
    for (int split = 0; split < Splits; ++split) {
        float w = __shfl(weight, split, Splits);
        if (w == 0) continue;
        const float* source = partial + (base + split * Heads) * ValueDim;
        #pragma unroll
        for (int panel = 0; panel < 3; ++panel) {
            #pragma unroll
            for (int i = 0; i < ValuesPerPanel; ++i)
                values[panel][i] = fmaf(w, source[panel * 64 + lane * ValuesPerPanel + i], values[panel][i]);
        }
    }
    at::BFloat16* dest = output + (row * Heads + head) * ValueDim;
    #pragma unroll
    for (int panel = 0; panel < 3; ++panel) {
        #pragma unroll
        for (int i = 0; i < ValuesPerPanel; ++i)
            dest[panel * 64 + lane * ValuesPerPanel + i] = at::BFloat16(values[panel][i]);
    }
}

std::tuple<at::Tensor, at::Tensor> combine(const at::Tensor& partial, const at::Tensor& lse) {
    TORCH_CHECK(partial.is_cuda() && partial.device() == lse.device(), "expected tensors on one HIP device");
    TORCH_CHECK(partial.scalar_type() == at::kFloat && lse.scalar_type() == at::kFloat,
                "expected FP32 normalized partial output and natural-log LSE");
    TORCH_CHECK(partial.dim() == 4 && partial.size(2) == Heads && partial.size(3) == ValueDim &&
                lse.sizes() == partial.sizes().slice(0, 3), "expected [R,S,128,192] and [R,S,128]");
    TORCH_CHECK(partial.is_contiguous() && lse.is_contiguous(), "expected contiguous partials");
    c10::cuda::CUDAGuard guard(partial.device());
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, partial.get_device()));
    const auto* arch = properties.gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx946", 6) == 0, "expected gfx946, got ", arch);
    auto rows = partial.size(0), splits = partial.size(1);
    TORCH_CHECK(splits == 2 || splits == 4 || splits == 8, "expected 2, 4, or 8 splits");
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "row count exceeds grid limit");
    auto output = at::empty({rows, Heads, ValueDim}, partial.options().dtype(at::kBFloat16));
    auto final_lse = at::empty({rows, Heads}, lse.options());
    if (rows != 0) {
        const bool wave_per_head = rows * 8 < properties.multiProcessorCount;
        auto stream = c10::cuda::getCurrentCUDAStream();
        #define LAUNCH(S) do { \
            if (wave_per_head) \
                combine_kernel<S,64><<<dim3(rows,64),128,0,stream.stream()>>>( \
                    partial.data_ptr<float>(), lse.data_ptr<float>(), output.data_ptr<at::BFloat16>(), final_lse.data_ptr<float>()); \
            else \
                combine_kernel<S,16><<<dim3(rows,8),256,0,stream.stream()>>>( \
                    partial.data_ptr<float>(), lse.data_ptr<float>(), output.data_ptr<at::BFloat16>(), final_lse.data_ptr<float>()); \
        } while (false)
        switch (splits) {
            case 2: LAUNCH(2); break;
            case 4: LAUNCH(4); break;
            case 8: LAUNCH(8); break;
        }
        #undef LAUNCH
        C10_HIP_CHECK(hipGetLastError());
    }
    return {output, final_lse};
}

TORCH_LIBRARY_FRAGMENT(msa2, m) {
    m.def("stage3_decode_combine(Tensor partial_o, Tensor partial_lse) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(msa2, CUDA, m) {
    m.impl("stage3_decode_combine", TORCH_FN(combine));
}
}  // namespace msa2::stage3::decode
