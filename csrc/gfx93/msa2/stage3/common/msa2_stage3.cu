#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include "msa2_stage3.h"
#include "msa2_stage3_launch.h"

namespace {

using namespace msa2_stage3;

const auto* checked_device_properties() {
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const char* arch = properties->gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx938", 6) == 0 && (arch[6] == ':' || arch[6] == '\0'),
                "MSA2 Q8KV8 attention requires gfx938, got ", arch);
    return properties;
}

int checked_int(int64_t n, const char* name) {
    TORCH_CHECK(n >= 0 && n <= std::numeric_limits<int>::max(), name, " exceeds int32");
    return static_cast<int>(n);
}

// No phase flag in the packed API. Use the same host-only decision for
// automatic KV splitting and phase dispatch, including graph capture.
bool short_query(int64_t rows, int64_t batch) {
    return rows <= 16 * batch;
}

void check_splits(int64_t splits, bool allow_auto = false) {
    TORCH_CHECK((allow_auto && splits == 0) || splits == 1 || splits == 2 || splits == 4 ||
                    splits == 8 || splits == 16,
                "num_splits must be ", allow_auto ? "0 (auto), " : "", "1, 2, 4, 8 or 16");
}

void check_launch(const char* name) {
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, name, " launch failed: ", hipGetErrorString(error));
}

void check_tensor(
    const at::Tensor& t, const at::Device& device, at::ScalarType dtype,
    at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.is_contiguous() && t.sizes() == shape,
                name, " must be contiguous ", dtype, " ", shape, " on ", device);
}

void check_scale(const at::Tensor& t, const at::Device& device, const char* name) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == at::kFloat && t.is_contiguous() && t.numel() == 1,
                name, " must be a one-element FP32 tensor on ", device);
}

at::Tensor buffer(
    const std::optional<at::Tensor>& tensor, at::TensorOptions options, at::IntArrayRef shape,
    const char* name, std::initializer_list<const at::Tensor*> inputs) {
    if (!tensor) return at::empty(shape, options);
    check_tensor(*tensor, options.device(), c10::typeMetaToScalarType(options.dtype()), shape, name);
    for (const auto* input : inputs) {
        if (input && input->defined()) at::assert_no_overlap(*tensor, *input);
    }
    return *tensor;
}

const at::Tensor* tensor_ptr(const std::optional<at::Tensor>& t) {
    return t ? &*t : nullptr;
}

float* data_or_null(const std::optional<at::Tensor>& t) {
    return t ? t->data_ptr<float>() : nullptr;
}

}  // namespace

int64_t msa2_stage3_num_splits(int64_t rows, int64_t batch, int64_t kv_tokens) {
    checked_int(rows, "query rows");
    checked_int(batch, "requests");
    TORCH_CHECK(kv_tokens >= 0, "kv_tokens must be nonnegative");
    TORCH_CHECK(rows == 0 || batch > 0, "nonempty q requires at least one request");
    if (rows == 0 || !short_query(rows, batch)) return 1;

    // Measured on 72-CU gfx938, including FP32 partial writes and Combine.
    // During graph capture use only host shape information.
    constexpr int64_t max_tokens = kTopK * kBlockTokens;
    const auto tokens = std::min(kv_tokens, max_tokens);
    const auto tiles = (tokens + kTileTokens - 1) / kTileTokens;
    if (tiles <= 1) return 1;
    // Above eight tiles S=16 saves a second KV iteration. With three
    // rows it would already issue 96 BM64 CTAs and double Combine traffic.
    if (rows <= 2 && tiles > 8) return 16;

    if (tiles < max_tokens / kTileTokens) {
        if (rows > 3 * tiles) return 1;
        if (rows <= 11 && tiles >= 8) return 8;
        return tiles >= 4 && rows <= 44 ? 4 : 2;
    }

    if (rows <= 7) return 8;
    // At R=18, S=2 fills exactly 72 BM64 CTAs with double-buffered KV.
    // Above that point S=2 loses double buffering and S=4 uses BM128.
    if (rows == 18) return 2;
    if (rows < 32) return 4;
    return rows <= 36 ? 2 : 1;
}

Msa2AttentionResult msa2_stage3_attention_fp8(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    const at::Tensor& lengths, const at::Tensor& cu_seqlens_q, const at::Tensor& seq_lens,
    const at::Tensor& q_scale, const at::Tensor& k_scale, const at::Tensor& v_scale,
    const std::optional<at::Tensor>& page_table, const std::optional<at::Tensor>& kv_indptr,
    const std::optional<at::Tensor>& p_scale, float sm_scale, int64_t num_splits, bool return_lse,
    const std::optional<at::Tensor>& out, const std::optional<at::Tensor>& out_lse,
    const std::optional<at::Tensor>& partial_o, const std::optional<at::Tensor>& partial_lse) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3, "q must be CUDA [R,128,256]");
    TORCH_CHECK(seq_lens.dim() == 1, "seq_lens must be [B]");
    TORCH_CHECK(page_table.has_value() != kv_indptr.has_value(), "pass exactly one of page_table and kv_indptr");
    TORCH_CHECK(std::isfinite(sm_scale) && sm_scale > 0.0f, "sm_scale must be finite and positive");
    check_splits(num_splits, /*allow_auto=*/true);
    TORCH_CHECK(return_lse || !out_lse, "out_lse requires return_lse=True");
    const auto device = q.device();
    c10::cuda::CUDAGuard guard{device};
    const int compute_units = checked_device_properties()->multiProcessorCount;
    const int rows = checked_int(q.size(0), "query rows");
    const int batch = checked_int(seq_lens.size(0), "requests");
    const int64_t offsets = static_cast<int64_t>(batch) + 1;
    TORCH_CHECK(rows == 0 || batch > 0, "nonempty q requires at least one request");
    check_tensor(q, device, at::kFloat8_e4m3fn, {rows, kHeads, kQkDim}, "q");
    TORCH_CHECK(kv.device() == device && kv.scalar_type() == at::kFloat8_e4m3fn && kv.dim() == 3 &&
                    kv.size(2) == kQkDim && kv.stride(2) == 1,
                "kv must be E4M3FN on q's device with rank 3 and 256 contiguous channels");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(kv.data_ptr()) % 8 == 0,
                "q and kv must be 8-byte aligned");
    int64_t width = 0;
    if (page_table) {
        TORCH_CHECK(page_table->dim() == 2, "page_table must be [B,max_pages]");
        width = page_table->size(1);
        check_tensor(*page_table, device, at::kInt, {batch, width}, "page_table");
        TORCH_CHECK(kv.size(1) == kPageTokens && kv.stride(1) == kQkDim &&
                        kv.stride(0) >= kPageTokens * kQkDim && kv.stride(0) % 16 == 0,
                    "paged kv must be [P,128,256] with strides [page_stride,256,1] and a 16-byte aligned page stride");
    } else {
        check_tensor(*kv_indptr, device, at::kInt, {offsets}, "kv_indptr");
        TORCH_CHECK(kv.size(1) == 1 && kv.is_contiguous(), "flat kv must be contiguous [Tkv,1,256]");
    }
    if (num_splits == 0) {
        // Page tables can be padded. Flat packed KV only exposes the batch mean.
        const int64_t kv_tokens = batch == 0 ? 0 : (page_table ? width * kPageTokens : kv.size(0) / batch);
        num_splits = msa2_stage3_num_splits(rows, batch, kv_tokens);
    }
    TORCH_CHECK(num_splits != 1 || (!partial_o && !partial_lse),
                "split buffers require an effective num_splits > 1");
    check_tensor(cu_seqlens_q, device, at::kInt, {offsets}, "cu_seqlens_q");
    check_tensor(seq_lens, device, at::kInt, {batch}, "seq_lens");
    // The official singleton head axis can be supplied without a copy.
    const auto ids = indices.dim() == 3 && indices.size(0) == 1 ? indices.squeeze(0) : indices;
    const auto counts = lengths.dim() == 2 && lengths.size(0) == 1 ? lengths.squeeze(0) : lengths;
    check_tensor(ids, device, at::kInt, {rows, kTopK}, "indices");
    check_tensor(counts, device, at::kInt, {rows}, "lengths");
    check_scale(q_scale, device, "q_scale");
    check_scale(k_scale, device, "k_scale");
    check_scale(v_scale, device, "v_scale");
    if (p_scale) check_scale(*p_scale, device, "p_scale");

    const auto bf16 = q.options().dtype(at::kBFloat16);
    const auto fp32 = q.options().dtype(at::kFloat);
    const auto inputs = {&q, &kv, &ids, &counts, &cu_seqlens_q, &seq_lens, &q_scale, &k_scale, &v_scale,
                         tensor_ptr(page_table), tensor_ptr(kv_indptr), tensor_ptr(p_scale)};
    auto output = buffer(out, bf16, {rows, kHeads, kVDim}, "out", inputs);
    std::optional<at::Tensor> lse;
    if (return_lse) {
        lse = buffer(out_lse, fp32, {rows, kHeads}, "out_lse", inputs);
        at::assert_no_overlap(output, *lse);
    }
    std::optional<at::Tensor> parts_o;
    std::optional<at::Tensor> parts_lse;
    if (num_splits > 1) {
        parts_o = buffer(partial_o, fp32, {rows, num_splits, kHeads, kVDim}, "partial_o", inputs);
        parts_lse = buffer(partial_lse, fp32, {rows, num_splits, kHeads}, "partial_lse", inputs);
        at::assert_no_overlap(*parts_o, *parts_lse);
        at::assert_no_overlap(output, *parts_o);
        at::assert_no_overlap(output, *parts_lse);
        if (lse) {
            at::assert_no_overlap(*lse, *parts_o);
            at::assert_no_overlap(*lse, *parts_lse);
        }
    }
    if (rows == 0) return {output, lse};
    // An empty page table may have a null data pointer, which the
    // kernel uses to identify flat KV. All logical pages are missing.
    if (page_table && width == 0) {
        output.zero_();
        if (lse) lse->fill_(-INFINITY);
        if (parts_o) parts_o->zero_();
        if (parts_lse) parts_lse->fill_(-INFINITY);
        return {output, lse};
    }

    const AttentionParams params{
        static_cast<const uint64_t*>(q.data_ptr()), static_cast<const uint64_t*>(kv.data_ptr()),
        ids.data_ptr<int>(), counts.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(), seq_lens.data_ptr<int>(),
        page_table ? page_table->data_ptr<int>() : nullptr, kv_indptr ? kv_indptr->data_ptr<int>() : nullptr,
        q_scale.data_ptr<float>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), data_or_null(p_scale),
        output.data_ptr<c10::BFloat16>(), data_or_null(lse), data_or_null(parts_o), data_or_null(parts_lse),
        kv.size(0), kv.stride(0), width, rows, batch, static_cast<int>(num_splits), sm_scale,
    };
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    // Explicit multi-split calls always require the partial-output path.
    if (params.splits > 1 || short_query(rows, batch))
        launch_decode(params, compute_units, stream);
    else
        launch_prefill(params, compute_units, stream);
    check_launch("msa2_stage3_attention_fp8");
    if (num_splits > 1) {
        launch_combine(params.partial_o, params.partial_lse, params.out, params.lse, rows, params.splits, stream);
        check_launch("msa2_stage3_combine_fp8");
    }
    return {output, lse};
}

Msa2AttentionResult msa2_stage3_combine_fp8(
    const at::Tensor& partial_o, const at::Tensor& partial_lse, bool return_lse,
    const std::optional<at::Tensor>& out, const std::optional<at::Tensor>& out_lse) {
    TORCH_CHECK(partial_o.is_cuda() && partial_o.dim() == 4, "partial_o must be CUDA [R,S,128,192]");
    TORCH_CHECK(return_lse || !out_lse, "out_lse requires return_lse=True");
    const auto device = partial_o.device();
    c10::cuda::CUDAGuard guard{device};
    checked_device_properties();
    const int rows = checked_int(partial_o.size(0), "query rows");
    const int64_t splits = partial_o.size(1);
    check_splits(splits);
    check_tensor(partial_o, device, at::kFloat, {rows, splits, kHeads, kVDim}, "partial_o");
    check_tensor(partial_lse, device, at::kFloat, {rows, splits, kHeads}, "partial_lse");
    auto output = buffer(out, partial_o.options().dtype(at::kBFloat16), {rows, kHeads, kVDim},
                         "out", {&partial_o, &partial_lse});
    std::optional<at::Tensor> lse;
    if (return_lse)
        lse = buffer(out_lse, partial_o.options(), {rows, kHeads}, "out_lse", {&partial_o, &partial_lse, &output});
    if (rows > 0) {
        launch_combine(partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(), output.data_ptr<c10::BFloat16>(),
                       data_or_null(lse), rows, static_cast<int>(splits), at::cuda::getCurrentCUDAStream().stream());
        check_launch("msa2_stage3_combine_fp8");
    }
    return {output, lse};
}
