// MSA v1 FP32 page scores [H, K, Q] -> ascending int32 page IDs [Q, H, 16].
// gfx938 fuses forced pages, selection and the final ID sort. Other targets
// keep the original transpose -> AdaptiveTopK -> clamp/sort pipeline.

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <string>

#include <hip/hip_runtime.h>

#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "api/msa128.h"
#include "msa128_stage2_launch.h"
#include "msa128_stage2_topk_gfx938.cuh"

namespace {

using msa128_stage2::topk::kNumThreads;
using msa128_stage2::topk::kTopK;

constexpr int kTransposeTile = 32;
constexpr int kTransposeBlockRows = 8;
constexpr uint32_t kInvalidKey = 0x7fffffffu;

__device__ __forceinline__ void warp_bitonic_sort_asc32(uint32_t& key) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 2; k <= 32; k *= 2) {
#pragma unroll
        for (int j = k / 2; j > 0; j /= 2) {
            uint32_t partner = static_cast<uint32_t>(
                __shfl_xor(static_cast<int>(key), j, 32));
            const bool asc_pair = ((lane & k) == 0);
            const bool i_am_lower = ((lane & j) == 0);
            if (i_am_lower) {
                key = asc_pair ? min(key, partner) : max(key, partner);
            } else {
                key = asc_pair ? max(key, partner) : min(key, partner);
            }
        }
    }
}

// Identity: K <= 16 → [0, 1, ..., valid_count-1, -1, ...]
__global__ void identity_fill_kernel(int32_t* __restrict__ out, uint64_t elements, int valid) {
    const uint64_t offset = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int id = threadIdx.x % kTopK;
    if (offset < elements) out[offset] = id < valid ? id : -1;
}

// [Hq, K, Q] → [Hq * Q, K], force begin/end pages to FLT_MAX.
// Tile transpose copied from MSA SparseTopKTransposeKernel (32x32 +1 pad).
__global__ __launch_bounds__(kTransposeTile* kTransposeBlockRows) void transpose_force_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    uint32_t K,
    uint32_t qo,
    uint32_t force_begin,
    uint32_t force_end_start,
    uint32_t num_valid_pages) {
    __shared__ float tile[kTransposeTile][kTransposeTile + 1];

    const uint32_t q_base = blockIdx.x * kTransposeTile;
    const uint32_t k_base = blockIdx.y * kTransposeTile;
    const uint32_t head = blockIdx.z;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;

    const float* in_head = in + static_cast<size_t>(head) * K * qo;
    float* out_head = out + static_cast<size_t>(head) * qo * K;

    const uint32_t q_load = q_base + tx;
#pragma unroll
    for (int dk = 0; dk < kTransposeTile; dk += kTransposeBlockRows) {
        const uint32_t k_load = k_base + ty + dk;
        if (q_load < qo && k_load < K) {
            tile[ty + dk][tx] = in_head[static_cast<size_t>(k_load) * qo + q_load];
        }
    }
    __syncthreads();

    const uint32_t k_store = k_base + tx;
    const bool is_forced =
        (k_store < force_begin) ||
        (k_store >= force_end_start && k_store < num_valid_pages);
#pragma unroll
    for (int dq = 0; dq < kTransposeTile; dq += kTransposeBlockRows) {
        const uint32_t q_store = q_base + ty + dq;
        if (q_store < qo && k_store < K) {
            out_head[static_cast<size_t>(q_store) * K + k_store] =
                is_forced ? FLT_MAX : tile[tx][ty + dq];
        }
    }
}

// Unaligned rows on the generic path.
__global__ void transpose_force_scalar_kernel(const float* __restrict__ in,
                                              float* __restrict__ out,
                                              uint32_t K,
                                              uint32_t qo,
                                              uint32_t force_begin,
                                              uint32_t force_end_start,
                                              uint32_t num_valid_pages) {
    const uint32_t row = blockIdx.x;
    const uint32_t head = row / qo;
    const uint32_t t = row % qo;
    const float* in_head = in + static_cast<size_t>(head) * K * qo;
    float* out_row = out + static_cast<size_t>(row) * K;
    for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
        const bool is_forced =
            (k < force_begin) || (k >= force_end_start && k < num_valid_pages);
        float v = in_head[static_cast<size_t>(k) * qo + t];
        out_row[k] = is_forced ? FLT_MAX : v;
    }
}

// Clamp idx >= num_valid_pages to -1, sort valid ids ascending, -1 at tail.
// Input idx layout: row = head * Q + t. Output: [Q, H, 16].
__global__ void clamp_sort_write_kernel(const int32_t* __restrict__ idx_in,
                                        int32_t* __restrict__ out,
                                        uint32_t total_qo_len,
                                        uint32_t num_qo_heads,
                                        uint32_t num_valid_pages) {
    const uint32_t row = blockIdx.x;
    const uint32_t head = row / total_qo_len;
    const uint32_t t = row % total_qo_len;
    const int lane = threadIdx.x;

    uint32_t key = kInvalidKey;
    if (lane < kTopK) {
        int32_t idx = idx_in[static_cast<size_t>(row) * kTopK + lane];
        if (idx >= 0 && static_cast<uint32_t>(idx) < num_valid_pages) {
            key = static_cast<uint32_t>(idx);
        }
    }
    // 32-lane bitonic; lanes 16-31 keep sentinel. First wave only.
    warp_bitonic_sort_asc32(key);
    if (lane < kTopK) {
        int32_t v = (key == kInvalidKey) ? -1 : static_cast<int32_t>(key);
        out[(static_cast<size_t>(t) * num_qo_heads + head) * kTopK + lane] = v;
    }
}

void launch_identity(int32_t* out,
                     uint32_t total_qo_len,
                     uint32_t num_qo_heads,
                     uint32_t max_k_tiles,
                     uint32_t num_valid_pages,
                     hipStream_t stream) {
    // Every row has the same IDs. Coalesce 16 rows per CTA.
    constexpr int threads = 256;
    static_assert(threads % kTopK == 0);
    const uint64_t elements = uint64_t(total_qo_len) * num_qo_heads * kTopK;
    identity_fill_kernel<<<(elements + threads - 1) / threads, threads, 0, stream>>>(
        out, elements, std::min(max_k_tiles, num_valid_pages));
}

void launch_transpose_force(const float* in,
                            float* out,
                            uint32_t K,
                            uint32_t qo,
                            uint32_t num_qo_heads,
                            uint32_t force_begin,
                            uint32_t force_end_start,
                            uint32_t num_valid_pages,
                            hipStream_t stream,
                            bool allow_partial_tiles = false) {
    if (allow_partial_tiles || (qo % kTransposeTile == 0 && K % kTransposeTile == 0)) {
        dim3 block(kTransposeTile, kTransposeBlockRows);
        dim3 grid((qo + kTransposeTile - 1) / kTransposeTile,
                  (K + kTransposeTile - 1) / kTransposeTile, num_qo_heads);
        transpose_force_kernel<<<grid, block, 0, stream>>>(
            in, out, K, qo, force_begin, force_end_start, num_valid_pages);
    } else {
        const uint32_t num_rows = num_qo_heads * qo;
        transpose_force_scalar_kernel<<<num_rows, kNumThreads, 0, stream>>>(
            in, out, K, qo, force_begin, force_end_start, num_valid_pages);
    }
}

template<typename Input = msa128_stage2::gfx938::Params>
void launch_gfx938(Input p, hipStream_t stream) {
    using namespace msa128_stage2::gfx938;
    const dim3 grid(p.Q, p.H);
    // Four queries per wave amortize the sorting network when the grid
    // is large enough. Short grids need more independent waves instead.
    const int64_t rows = static_cast<int64_t>(p.Q) * p.H;
    if (p.K <= 256 && rows >= 512) {
        const dim3 groups((p.Q + 3u) / 4, p.H);
        if (p.K <= 128)
            grouped_small_kernel<2><<<groups, 64, 0, stream>>>(p);
        else
            grouped_small_kernel<4><<<groups, 64, 0, stream>>>(p);
    } else if (p.K <= 128) {
        // Check short visible prefixes in a single wave. Otherwise use
        // two waves to reduce latency on a nearly empty device.
        if (p.nvp <= 64)
            small_top16_kernel<1, true><<<grid, 64, 0, stream>>>(p);
        else if (rows < 128)
            small_top16_kernel<2><<<grid, 128, 0, stream>>>(p);
        else
            small_top16_kernel<1><<<grid, 64, 0, stream>>>(p);
    } else if (p.K <= 256) {
        small_top16_kernel<4><<<grid, 256, 0, stream>>>(p);
    } else if (p.K <= kMaxGroupedPages && rows >= 256) {
        const dim3 groups((p.Q + 7) / 8, p.H), block(256, 2);
        if (p.K <= 512)
            select_top16_kernel<8, 8><<<groups, block, 0, stream>>>(p);
        else if (p.K <= 768)
            select_top16_kernel<8, 12><<<groups, block, 0, stream>>>(p);
        else if (p.K <= 1152)
            select_top16_kernel<8, 18><<<groups, block, 0, stream>>>(p);
        else if (p.K <= 1280)
            select_top16_kernel<8, 20><<<groups, block, 0, stream>>>(p);
        else
            select_top16_kernel<8, 32><<<groups, block, 0, stream>>>(p);
    } else if (p.K <= 512) {
        select_top16_kernel<1, 2><<<grid, 256, 0, stream>>>(p);
    } else if (p.K <= 768) {
        select_top16_kernel<1, 3><<<grid, 256, 0, stream>>>(p);
    } else if (p.K <= 1280) {
        select_top16_kernel<1, 5><<<grid, 256, 0, stream>>>(p);
    } else if (p.K <= 4096) {
        select_top16_kernel<1, 16><<<grid, 256, 0, stream>>>(p);
    } else {
        select_top16_kernel<1, 24, 8><<<grid, dim3(256, 2), 0, stream>>>(p);
    }
}

}  // namespace

void msa128_select_top16(const float* scores, const int* ends, int* out, int K, int Q,
                         int nvp, int begin, int last, int width, int pitch, hipStream_t stream) {
    if (!scores) {
        launch_identity(out, Q, 4, K, nvp, stream);
    } else {
        const int suffix = last > nvp ? nvp : nvp - last;
        msa128_stage2::gfx938::GroupedParams p{
            {scores, ends, out, K, Q, 4, nvp, begin, suffix, false}, pitch, width};
        launch_gfx938(p, stream);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "MSA grouped Top16 launch failed");
}

at::Tensor msa128_stage2_topk_select(
    const at::Tensor& max_score,
    int64_t topk,
    int64_t num_valid_pages,
    int64_t force_begin_blocks,
    int64_t force_end_blocks,
    const std::optional<at::Tensor>& output,
    const std::optional<at::Tensor>& k_end) {
    TORCH_CHECK(max_score.is_cuda(), "max_score must be CUDA");
    TORCH_CHECK(max_score.scalar_type() == at::kFloat, "max_score must be float32");
    TORCH_CHECK(max_score.dim() == 3, "max_score must be 3D [Hq, max_k_tiles, total_q]");
    TORCH_CHECK(max_score.is_contiguous(), "max_score must be contiguous");
    TORCH_CHECK(topk == kTopK, "this kernel only supports topk == 16, got ", topk);

    const int64_t num_qo_heads = max_score.size(0);
    const int64_t max_k_tiles = max_score.size(1);
    const int64_t total_qo_len = max_score.size(2);

    TORCH_CHECK(num_qo_heads > 0 && max_k_tiles > 0 && total_qo_len > 0);
    TORCH_CHECK(max_k_tiles < 12288,
                "max_k_tiles=", max_k_tiles, " >= 12288: kv_len must be < ", 12288 * 128);
    if (num_valid_pages <= 0) {
        num_valid_pages = max_k_tiles;
    }
    TORCH_CHECK(num_valid_pages > 0, "num_valid_pages must be > 0");
    TORCH_CHECK(num_valid_pages <= max_k_tiles,
                "num_valid_pages=", num_valid_pages, " > max_k_tiles=", max_k_tiles);
    TORCH_CHECK(force_begin_blocks >= 0 && force_end_blocks >= 0);
    TORCH_CHECK(force_begin_blocks <= topk && force_end_blocks <= topk - force_begin_blocks,
                "force_begin + force_end exceeds topk");

    at::Tensor output_indices;
    if (output.has_value() && output->defined() && output->numel() > 0) {
        output_indices = output.value();
        TORCH_CHECK(output_indices.is_cuda() && output_indices.device() == max_score.device(),
                    "output must be on the same device as max_score");
        TORCH_CHECK(output_indices.scalar_type() == at::kInt);
        TORCH_CHECK(output_indices.dim() == 3);
        TORCH_CHECK(output_indices.size(0) == total_qo_len);
        TORCH_CHECK(output_indices.size(1) == num_qo_heads);
        TORCH_CHECK(output_indices.size(2) == topk);
        TORCH_CHECK(output_indices.is_contiguous());
    } else {
        output_indices = at::empty(
            {total_qo_len, num_qo_heads, topk},
            max_score.options().dtype(at::kInt));
    }

    const auto device = max_score.device();
    c10::cuda::CUDAGuard device_guard{device};
    hipStream_t stream = reinterpret_cast<hipStream_t>(at::cuda::getCurrentCUDAStream().stream());

    if (k_end.has_value() && k_end->defined()) {
        TORCH_CHECK(k_end->is_cuda() && k_end->device() == max_score.device());
        TORCH_CHECK(k_end->scalar_type() == at::kInt && k_end->is_contiguous());
        TORCH_CHECK(k_end->numel() == total_qo_len, "k_end must have one entry per query");
    }

    const uint32_t nvp = static_cast<uint32_t>(num_valid_pages);
    const uint32_t K = static_cast<uint32_t>(max_k_tiles);
    const uint32_t Q = static_cast<uint32_t>(total_qo_len);
    const uint32_t H = static_cast<uint32_t>(num_qo_heads);
    const uint32_t force_begin = static_cast<uint32_t>(force_begin_blocks);
    const uint32_t force_end = static_cast<uint32_t>(force_end_blocks);
    const uint32_t force_end_start = (force_end == 0 || force_end > nvp) ? nvp : (nvp - force_end);

    if (max_k_tiles <= topk) {
        launch_identity(
            output_indices.data_ptr<int32_t>(), Q, H, K, nvp, stream);
        TORCH_CHECK(hipGetLastError() == hipSuccess, "msa128_stage2 identity launch failed");
        return output_indices;
    }

    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const bool gfx938 = properties != nullptr &&
        std::string(properties->gcnArchName).rfind("gfx938", 0) == 0;
    // The generic path consumes all inputs before writing the output.
    // Keep it for overlapping, preallocated views of scores or bounds.
    const bool aliased = output.has_value() &&
        (at::get_overlap_status(output_indices, max_score) != at::MemOverlapStatus::No ||
         (k_end.has_value() && k_end->defined() &&
          at::get_overlap_status(output_indices, *k_end) != at::MemOverlapStatus::No));
    if (gfx938 && !aliased) {
        // Forced suffix pages may lie outside the device-side live interval.
        const int* ends = k_end.has_value() && k_end->defined() && force_end == 0
            ? k_end->data_ptr<int>() : nullptr;
        // Very wide prefill rows benefit from coalesced reads even after
        // accounting for a separate transpose. No TopK values/IDs are staged.
        const bool transpose = Q >= 256 && K > msa128_stage2::gfx938::kMaxGroupedPages;
        at::Tensor scores_t;
        if (transpose) {
            scores_t = at::empty_like(max_score);
            launch_transpose_force(max_score.data_ptr<float>(), scores_t.data_ptr<float>(),
                                   K, Q, H, force_begin, force_end_start, nvp, stream, true);
        }
        launch_gfx938({(transpose ? scores_t : max_score).data_ptr<float>(), ends,
                       output_indices.data_ptr<int>(), static_cast<int>(K), static_cast<int>(Q),
                       static_cast<int>(H), static_cast<int>(nvp), static_cast<int>(force_begin),
                       static_cast<int>(force_end_start), transpose}, stream);
        TORCH_CHECK(hipGetLastError() == hipSuccess, "MSA Stage2 Top16 launch failed");
        return output_indices;
    }

    const int64_t num_rows = num_qo_heads * total_qo_len;
    auto scores_t = at::empty({num_rows, max_k_tiles}, max_score.options());
    auto topk_vals = at::empty({num_rows, topk}, max_score.options());
    auto topk_idx = at::empty({num_rows, topk}, max_score.options().dtype(at::kInt));

    launch_transpose_force(
        max_score.data_ptr<float>(),
        scores_t.data_ptr<float>(),
        K,
        Q,
        H,
        force_begin,
        force_end_start,
        nvp,
        stream);

    msa128_stage2::topk::AdaptiveTopK<true, float, int32_t>(
        static_cast<int>(num_rows),
        static_cast<int32_t>(max_k_tiles),
        static_cast<int32_t>(topk),
        scores_t.data_ptr<float>(),
        topk_vals.data_ptr<float>(),
        topk_idx.data_ptr<int32_t>(),
        stream);

    clamp_sort_write_kernel<<<static_cast<uint32_t>(num_rows), 32, 0, stream>>>(
        topk_idx.data_ptr<int32_t>(),
        output_indices.data_ptr<int32_t>(),
        Q,
        H,
        nvp);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "msa128_stage2_topk_select launch failed");
    return output_indices;
}
