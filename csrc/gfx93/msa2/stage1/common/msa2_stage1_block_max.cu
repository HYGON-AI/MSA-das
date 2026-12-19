#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include "msa2_stage1.h"
#include "msa2_stage1_launch.h"

namespace {

using namespace msa2_stage1;

void check_tensor(
    const at::Tensor& tensor, const at::Device& device, at::ScalarType dtype,
    at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype &&
                    tensor.is_contiguous() && tensor.sizes() == shape,
                name, " must be contiguous ", dtype, " ", shape, " on ", device);
}

int checked_int(int64_t value, const char* name) {
    TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), name, " exceeds int32");
    return static_cast<int>(value);
}

int ceil_div(int number, int divisor) {
    return number / divisor + (number % divisor != 0);
}

int prefill_ctas_per_cu(const ScoreParams& params) {
    const char* value = std::getenv("MSA2_PREFILL_CTAS_PER_CU");
    if (!value || !*value) {
        // Graph-safe proxy for the work in the score grid. Small grids pay
        // for repeated Q loads on every split. Long runs benefit from more
        // splits to balance the causal tail across CUs.
        const int64_t scores = int64_t(params.total_q) * params.score_stride;
        if (scores <= (1 << 19)) return 4;
        if (scores <= (1 << 20)) return 8;
        if (scores >= (1 << 23)) return 32;
        return 16;
    }
    char* end = nullptr;
    const long target = std::strtol(value, &end, 10);
    TORCH_CHECK(*end == '\0' && target > 0 && target <= std::numeric_limits<int>::max(),
                "MSA2_PREFILL_CTAS_PER_CU must be a positive int32");
    return static_cast<int>(target);
}

void dispatch_prefill(const ScoreParams& params, int scale_dim, hipStream_t stream) {
    const int cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int64_t target = static_cast<int64_t>(cus) * prefill_ctas_per_cu(params);
    const int pages = params.score_stride / kBlocksPerPage;
    const int max_splits = std::min(pages, 65535);  // grid.y
    for (int block_m : {256, 128, 64}) {
        const int rows = block_m / kQHeads;
        const int q_tiles = ceil_div(params.total_q, rows);
        const int splits = std::min<int64_t>((target + q_tiles - 1) / q_tiles, max_splits);
        // Halving BM roughly halves the split count, saving Q reads but
        // doubling K reads. Keep the larger BM while 2 * K bytes >= Q bytes.
        const int min_pages = block_m / (2 * kCentersPerPage);
        if (block_m == 64 || (params.total_q >= rows && pages / splits >= min_pages)) {
            launch_prefill_fp8(params, block_m, splits, scale_dim, stream);
            return;
        }
    }
}

void check_device() {
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const char* arch = properties->gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx938", 6) == 0 && (arch[6] == ':' || arch[6] == '\0'),
                "MSA2 Stage1 Q8K8 requires gfx938, got ", arch);
}

void check_launch() {
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "MSA2 Stage1 launch failed: ", hipGetErrorString(error));
}

// The cache owner chooses the layout once. Both producers and consumers
// dispatch on tensor metadata only, including during graph capture.
std::pair<PageTable, int> check_cache(
    const at::Tensor& page_table, const at::Tensor& k_cache, const at::Tensor& k_scale,
    const at::Device& device) {
    TORCH_CHECK(page_table.dim() == 2, "page_table must be [batch, max_pages]");
    const int width = checked_int(page_table.size(1), "page table width");
    checked_int(static_cast<int64_t>(width) * kPageTokens, "logical token capacity");
    check_tensor(page_table, device, at::kInt, {page_table.size(0), width}, "page_table");
    TORCH_CHECK(k_cache.dim() == 3, "k_cache must be [physical_pages, 32, 128]");
    const int physical = checked_int(k_cache.size(0), "physical pages");
    check_tensor(k_cache, device, at::kFloat8_e4m3fn,
                 {physical, kCentersPerPage, kHeadDim}, "k_cache");
    TORCH_CHECK(k_scale.dim() == 2 &&
                    (k_scale.size(1) == kCentersPerPage || k_scale.size(1) == kBlocksPerPage),
                "k_scale must be [physical_pages, 32] (D128) or [physical_pages, 8] (D512)");
    check_tensor(k_scale, device, at::kFloat, {physical, k_scale.size(1)}, "k_scale");
    const int scale_dim = k_scale.size(1) == kCentersPerPage ? kHeadDim : kHeadDim * kCentersPerBlock;
    return {{page_table.data_ptr<int>(), width, physical}, scale_dim};
}

}  // namespace

at::Tensor msa2_stage1_compress_fp8(
    const at::Tensor& index_k, const at::Tensor& compress_query,
    const at::Tensor& cu_seqlens_k, const at::Tensor& past_lens,
    const at::Tensor& page_table, const at::Tensor& raw_tail,
    const at::Tensor& k_cache, const at::Tensor& k_scale, int64_t max_new_tokens) {
    TORCH_CHECK(index_k.is_cuda() && index_k.dim() == 2, "index_k must be CUDA [total_new, 128]");
    const auto device = index_k.device();
    c10::cuda::CUDAGuard guard{device};
    check_device();
    const int total_new = checked_int(index_k.size(0), "total_new");
    check_tensor(index_k, device, at::kBFloat16, {total_new, kHeadDim}, "index_k");
    check_tensor(compress_query, device, at::kBFloat16, {kHeadDim}, "compress_query");
    const auto [pages, scale_dim] = check_cache(page_table, k_cache, k_scale, device);
    const int batch = checked_int(page_table.size(0), "batch");
    check_tensor(cu_seqlens_k, device, at::kInt, {static_cast<int64_t>(batch) + 1}, "cu_seqlens_k");
    check_tensor(past_lens, device, at::kInt, {batch}, "past_lens");
    check_tensor(raw_tail, device, at::kBFloat16, {batch, kBlockTokens, kHeadDim}, "raw_tail");
    const int capacity = pages.width * kPageTokens;
    TORCH_CHECK(total_new <= static_cast<int64_t>(batch) * capacity,
                "total_new exceeds page table capacity");
    TORCH_CHECK(max_new_tokens >= -1 && max_new_tokens <= capacity,
                "max_new_tokens must be -1 or within the per-request page table capacity");
    const int max_new = max_new_tokens == -1 ? std::min(total_new, capacity) : max_new_tokens;
    TORCH_CHECK(total_new <= static_cast<int64_t>(batch) * max_new,
                "total_new exceeds batch * max_new_tokens");
    auto next_tail = at::empty_like(raw_tail);
    if (batch == 0) return next_tail;

    const int tiles = std::max(1, ceil_div(max_new, kBlockTokens));
    const int grid = checked_int(static_cast<int64_t>(batch) * tiles, "compression grid");
    const CompressParams params{
        index_k.data_ptr<c10::BFloat16>(), compress_query.data_ptr<c10::BFloat16>(),
        raw_tail.data_ptr<c10::BFloat16>(), next_tail.data_ptr<c10::BFloat16>(),
        cu_seqlens_k.data_ptr<int>(), past_lens.data_ptr<int>(),
        static_cast<uint8_t*>(k_cache.data_ptr()), k_scale.data_ptr<float>(),
        pages, total_new, max_new, tiles,
    };
    launch_compress_fp8(params, grid, scale_dim, at::cuda::getCurrentCUDAStream().stream());
    check_launch();
    return next_tail;
}

std::tuple<at::Tensor, at::Tensor> msa2_stage1_block_max_fp8(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& k_scale,
    const at::Tensor& cu_seqlens_q, const at::Tensor& seq_lens,
    const at::Tensor& page_table, int64_t max_kv_len, float sm_scale,
    int64_t init_blocks, int64_t local_blocks, bool is_prefill) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3, "q must be CUDA [total_q, 16, 128]");
    const auto device = q.device();
    c10::cuda::CUDAGuard guard{device};
    check_device();
    const int total_q = checked_int(q.size(0), "total_q");
    check_tensor(q, device, at::kFloat8_e4m3fn, {total_q, kQHeads, kHeadDim}, "q");
    const auto [pages, scale_dim] = check_cache(page_table, k_cache, k_scale, device);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % kFp8LoadBytes == 0 &&
                    reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % kFp8LoadBytes == 0,
                "q and k_cache bases must be 8-byte aligned for gfx938 Stage1 FP8 loads");
    const int batch = checked_int(page_table.size(0), "batch");
    check_tensor(cu_seqlens_q, device, at::kInt, {static_cast<int64_t>(batch) + 1}, "cu_seqlens_q");
    check_tensor(seq_lens, device, at::kInt, {batch}, "seq_lens");
    TORCH_CHECK(init_blocks >= 0 && init_blocks < kTopK &&
                    local_blocks >= 1 && local_blocks <= kTopK - init_blocks,
                "forced blocks require init_blocks >= 0, local_blocks >= 1 and a sum <= 128");
    constexpr float kLog2E = 1.4426950408889634f;
    const float alpha = sm_scale * kLog2E;
    TORCH_CHECK(sm_scale > 0 && std::isfinite(alpha), "sm_scale must give a finite positive score factor");
    const int page_capacity = pages.width * kPageTokens;
    TORCH_CHECK(max_kv_len >= -1 && max_kv_len <= page_capacity,
                "max_kv_len must be -1 or within the per-request page table capacity");
    const int capacity = max_kv_len == -1 ? page_capacity : max_kv_len;
    TORCH_CHECK(total_q <= static_cast<int64_t>(batch) * capacity,
                "total_q exceeds batch * max_kv_len");
    const int stride = ceil_div(ceil_div(capacity, kBlockTokens), kScoreAlignment) * kScoreAlignment;
    auto score = at::empty({total_q, stride}, q.options().dtype(at::kFloat));
    auto visible = at::empty({total_q}, q.options().dtype(at::kInt));
    if (total_q == 0) return {score, visible};

    const ScoreParams params{
        static_cast<const int8_t*>(q.data_ptr()), static_cast<const int8_t*>(k_cache.data_ptr()),
        k_scale.data_ptr<float>(), cu_seqlens_q.data_ptr<int>(), seq_lens.data_ptr<int>(),
        score.data_ptr<float>(), visible.data_ptr<int>(), pages, total_q,
        batch, capacity, stride, static_cast<int>(init_blocks), static_cast<int>(local_blocks), alpha,
    };
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (is_prefill) {
        dispatch_prefill(params, scale_dim, stream);
    } else {
        launch_decode_fp8(params, scale_dim, stream);
    }
    check_launch();
    return {score, visible};
}
