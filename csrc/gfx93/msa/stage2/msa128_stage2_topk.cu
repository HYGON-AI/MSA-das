// MSA Stage2: aiter topk_plain AdaptiveTopK + MSA sparse_topk_select contract.
//
// Pipeline (matches MSA python/fmha_sm100/csrc/include/sparse_topk_select.cuh):
//   max_score [Hq, K, Q] fp32
//     → identity fill when K <= 16
//     → else transpose to [Hq*Q, K], force begin/end pages to +inf
//     → AdaptiveTopK k=16 (copied BlockTopkSort)
//     → clamp idx >= num_valid_pages to -1, sort valid ids ascending, -1 tail
//     → out [Q, Hq, 16] int32

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <string>

#include <hip/hip_runtime.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "api/msa128.h"
#include "msa128_stage2_topk_plain.cuh"

namespace {

using msa128_stage2::topk::kNumThreads;
using msa128_stage2::topk::kTopK;
using msa128_stage2::topk::kWarpSize;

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
__global__ void identity_fill_kernel(int32_t* __restrict__ out,
                                     uint32_t total_qo_len,
                                     uint32_t num_qo_heads,
                                     uint32_t max_k_tiles,
                                     uint32_t num_valid_pages) {
    const uint32_t bid = blockIdx.x;
    const uint32_t qo_head_idx = bid / total_qo_len;
    const uint32_t t = bid % total_qo_len;
    int32_t* row = out + (static_cast<size_t>(t) * num_qo_heads + qo_head_idx) * kTopK;
    const uint32_t valid_count =
        (num_valid_pages < max_k_tiles) ? num_valid_pages : max_k_tiles;
    for (uint32_t i = threadIdx.x; i < kTopK; i += blockDim.x) {
        row[i] = (i < valid_count) ? static_cast<int32_t>(i) : static_cast<int32_t>(-1);
    }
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

// Fallback when Q or K is not a multiple of 32.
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
    const uint32_t num_rows = total_qo_len * num_qo_heads;
    identity_fill_kernel<<<num_rows, 32, 0, stream>>>(
        out, total_qo_len, num_qo_heads, max_k_tiles, num_valid_pages);
}

void launch_transpose_force(const float* in,
                            float* out,
                            uint32_t K,
                            uint32_t qo,
                            uint32_t num_qo_heads,
                            uint32_t force_begin,
                            uint32_t force_end_start,
                            uint32_t num_valid_pages,
                            hipStream_t stream) {
    if (qo % kTransposeTile == 0 && K % kTransposeTile == 0) {
        dim3 block(kTransposeTile, kTransposeBlockRows);
        dim3 grid(qo / kTransposeTile, K / kTransposeTile, num_qo_heads);
        transpose_force_kernel<<<grid, block, 0, stream>>>(
            in, out, K, qo, force_begin, force_end_start, num_valid_pages);
    } else {
        const uint32_t num_rows = num_qo_heads * qo;
        transpose_force_scalar_kernel<<<num_rows, kNumThreads, 0, stream>>>(
            in, out, K, qo, force_begin, force_end_start, num_valid_pages);
    }
}

struct MSAStage2ScoreRow {
    const float *data;
    int stride, force_begin, force_end_start, nvp;
    __device__ __forceinline__ float operator[](int k) const {
        return (k < force_begin || (k >= force_end_start && k < nvp))
                   ? FLT_MAX
                   : data[static_cast<int64_t>(k) * stride];
    }
};

__global__ __launch_bounds__(256, 2) void msa128_stage2_live_topk_kernel(
    const float *scores, const int *ends, int *output, int K, int Q, int H, int nvp, int fb,
    int fe_start, bool use_bounds) {
    int row = blockIdx.x, h = row / Q, q = row % Q, tid = threadIdx.x;
    MSAStage2ScoreRow input{scores + static_cast<int64_t>(h) * K * Q + q, Q, fb, fe_start, nvp};
    int limit = K;
    if (use_bounds) {
        int pages = static_cast<int>((static_cast<int64_t>(max(ends[q], 0)) + 127) / 128);
        // Preserve the full sorter when fewer than sixteen pages are visible.
        if (pages >= 16)
            limit = min(K, pages);
    }
    // The same final 64-element chunk means the wave partition and sort batch
    // counts are unchanged. Read the few remaining scores and use the full-K
    // sorter immediately, avoiding the validation scan and possible tie redo.
    if ((limit + kWarpSize - 1) / kWarpSize == (K + kWarpSize - 1) / kWarpSize)
        limit = K;
    extern __shared__ char lds[];
    __shared__ float vals[16];
    __shared__ int ids[16];
    __shared__ int num_equal, redo;
    {
        msa128_stage2::topk::BlockTopkSort<64, true, float, int> sort(16, -INFINITY, lds);
        sort(input, vals, ids, 0, limit);
    }
    __syncthreads();
    if (limit < K) {
        if (tid == 0) {
            num_equal = 0;
            redo = 0;
        }
        __syncthreads();
        float threshold = vals[15];
        int equal = 0;
        for (int i = tid; i < limit; i += blockDim.x) {
            const float value = input[i];
            equal += value == threshold;
            if (isnan(value))
                atomicExch(&redo, 1);
        }
        if (equal)
            atomicAdd(&num_equal, equal);
        __syncthreads();
        if (tid == 0) {
            int selected_equal = 0;
            for (int i = 0; i < 16; ++i)
                selected_equal += vals[i] == threshold;
            redo = redo || (!isfinite(threshold)) || num_equal > selected_equal;
        }
        __syncthreads();
        // Changing the wave partition can change tie choices. Re-run the exact
        // original full-K sorter if a tie crosses the selected frontier.
        if (redo) {
            msa128_stage2::topk::BlockTopkSort<64, true, float, int> sort(16, -INFINITY, lds);
            sort(input, vals, ids, 0, K);
        }
        __syncthreads();
    }
    if (tid < 32) {
        uint32_t key = 0x7fffffffu;
        if (tid < 16 && ids[tid] >= 0 && ids[tid] < nvp)
            key = ids[tid];
        warp_bitonic_sort_asc32(key);
        if (tid < 16)
            output[(q * H + h) * 16 + tid] = key == 0x7fffffffu ? -1 : static_cast<int>(key);
    }
}

}  // namespace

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
    TORCH_CHECK(force_begin_blocks + force_end_blocks <= topk,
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

    // Decode graph page tables can be much wider than the live context.
    // Fuse transpose/select/index sorting and read live bounds on the device.
    // SGLang adds speculative-tail slots to the 1M request pool, so its
    // fixed graph extent can contain 8193 rather than exactly 8192 pages.
    // The row accessor and full-sort fallback support the API limit (<12288).
    // Preserve the original API/output-buffer path and larger prefill shapes.
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const bool live_bounds_device = properties != nullptr &&
        std::string(properties->gcnArchName).rfind("gfx938", 0) == 0;
    if (k_end.has_value() && k_end->defined() && !output.has_value() &&
        live_bounds_device && num_qo_heads == 4 && total_qo_len <= 128 && max_k_tiles < 12288) {
        msa128_stage2_live_topk_kernel<<<H * Q, kNumThreads, 2048, stream>>>(
            max_score.data_ptr<float>(), k_end->data_ptr<int>(),
            output_indices.data_ptr<int>(), K, Q, H, nvp, force_begin,
            force_end_start, force_end == 0);
        TORCH_CHECK(hipGetLastError() == hipSuccess, "MSA Stage2 live topk launch failed");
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
