#include "api/msa128.h"

// MSA 128/128 Stage3 host entry: shape gate, params translation, dispatch.
//
// Mirrors what dsa_mls/fwd.cu does for DSA, but for MSA shapes only. The DSA
// param adapter and dispatcher are consumed read-only; nothing here is called
// by a DSA or dense request, and `is_msa128_shape` keeps every non-MSA shape
// out before any MSA-specific translation happens.

#include <cstdlib>
#include <limits>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

#include <hip/hip_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "gfx93/prefill/sparse/dsa_mls/legacy/include/flash.h"
#include "gfx93/msa/stage3/msa128_stage3_dispatch.h"
#include "gfx93/msa/stage3/msa128_combine.h"

namespace msa128::stage3 {
namespace {

using bf16 = BFloat16;

void check_scale(const std::optional<at::Tensor>& t, const char* name) {
    if (!t.has_value() || !t->defined()) return;
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kFloat && t->numel() == 1 &&
                    t->is_contiguous(),
                name, " must be a contiguous fp32 device tensor with one element");
}

// MLS loads contiguous 32-token groups. This opt-in debug check copies the
// indices to the CPU and waits for the current stream before inspecting them.
void check_fp8_indices_if_enabled(const at::Tensor& indices) {
    const char* enabled = std::getenv("FLASH_MLA_FP8_CHECK_INDICES");
    if (enabled == nullptr || enabled[0] == '\0' || enabled[0] == '0') return;

    constexpr int64_t group_size = 32;
    TORCH_CHECK(indices.size(-1) % group_size == 0,
                "MSA128 FP8 index check requires topk % 32 == 0");
    const at::Tensor host_indices = indices.cpu().contiguous();
    const int* values = host_indices.data_ptr<int>();
    const int64_t groups = host_indices.numel() / group_size;
    for (int64_t group = 0; group < groups; ++group) {
        const int* row = values + group * group_size;
        const int64_t base = row[0];
        bool tail = false;
        for (int64_t offset = 0; offset < group_size; ++offset) {
            if (row[offset] < 0) {
                tail = true;
                continue;
            }
            TORCH_CHECK(!tail && row[offset] == base + offset,
                        "MSA128 FP8 indices are not a contiguous 32-token prefix followed by -1 "
                        "(FLASH_MLA_FP8_CHECK_INDICES), group_id=", group);
        }
    }
}

// Translate the Python-facing prefill request into the shared DSA param struct.
// Values follow the MSA 128 contract: 64 q-heads packed into the seq dimension,
// K and V as separate tensors, fp8 scales carried through.
Flash_fwd_mla_params_dsa make_prefill_params(const PrefillArgs& a, bool is_fp8,
                                             hipStream_t stream) {
    Flash_fwd_mla_params_dsa dst;
    std::memset(&dst, 0, sizeof(dst));

    const int s_q = static_cast<int>(a.q.size(0));
    const int h_q = static_cast<int>(a.q.size(1));
    const int h_kv = static_cast<int>(a.kv.size(1));
    const int topk = static_cast<int>(a.indices.size(2));

    dst.layout = 1;
    dst.b = 1;
    dst.h = 1;
    dst.h_k = h_kv;
    dst.h_h_k_ratio = dst.h / dst.h_k;
    dst.mtp = 1;
    dst.ngroups = h_q / h_kv;
    dst.topk = topk;
    dst.d = 128;
    dst.d_v = a.d_v;
    dst.scale_softmax = a.sm_scale;
    dst.scale_softmax_log2 = a.sm_scale * 1.442695041f;

    dst.cu_seqlens_q = nullptr;
    dst.cu_seqlens_k = nullptr;
    dst.cu_seqlens_k_new = nullptr;
    dst.topk_length = a.topk_length.has_value() ? a.topk_length->data_ptr<int>() : nullptr;
    dst.attn_sink = a.attn_sink.has_value() ? a.attn_sink->data_ptr<float>() : nullptr;

    dst.q_ptr = reinterpret_cast<bf16*>(a.q.data_ptr());
    dst.k_ptr = reinterpret_cast<bf16*>(a.kv.data_ptr());
    dst.v_ptr = reinterpret_cast<bf16*>(a.v.data_ptr());
    dst.o_ptr = a.out.data_ptr();
    dst.sparse_indices = a.indices.data_ptr<int>();
    dst.softmax_lse_ptr = a.lse.defined() ? a.lse.data_ptr<float>() : nullptr;
    dst.scores_max_ptr = a.max_logits.defined() ? a.max_logits.data_ptr<float>() : nullptr;
    dst.scores_sum_ptr = nullptr;

    dst.block_table = nullptr;
    dst.block_table_batch_stride = 0;
    dst.page_block_size = 0;
    dst.is_causal = false;

    dst.q_batch_stride = 0;
    dst.q_token_stride = static_cast<int>(a.q.stride(0));
    dst.q_head_stride = static_cast<int>(a.q.stride(1));
    dst.q_row_stride = dst.q_head_stride;

    dst.k_batch_stride = 0;
    dst.k_row_stride = static_cast<int>(a.kv.stride(0));
    dst.k_head_stride = static_cast<int>(a.kv.stride(1));
    dst.v_batch_stride = 0;
    dst.v_row_stride = static_cast<int>(a.v.stride(0));
    dst.v_head_stride = static_cast<int>(a.v.stride(1));

    dst.o_batch_stride = 0;
    dst.o_row_stride = h_q * a.d_v;
    dst.o_head_stride = a.d_v;

    dst.sparse_indices_batch_stride = 0;
    dst.sparse_indices_row_stride = static_cast<int>(a.indices.stride(0));
    dst.sparse_indices_head_stride = static_cast<int>(a.indices.stride(1));
    dst.sparse_indices_topk_stride = 1;

    // 128 path packs all q-heads of one token into the seq dimension, so a CTA
    // owns exactly one token worth of heads. 64:1 and 64:4 share this.
    dst.seqlen_q = s_q * h_q;
    dst.seqlen_k = static_cast<int>(a.kv.size(0));
    dst.max_seqlen = s_q;
    dst.is_bf16 = !is_fp8;
    dst.is_e4m3 = is_fp8;
    dst.is_int8 = false;
    dst.scales_q_ptr = a.q_scale.has_value() ? a.q_scale->data_ptr<float>() : nullptr;
    dst.scales_k_ptr = a.k_scale.has_value() ? a.k_scale->data_ptr<float>() : nullptr;
    dst.scales_v_ptr = a.v_scale.has_value() ? a.v_scale->data_ptr<float>() : nullptr;
    dst.scales_p_ptr = a.p_scale.has_value() ? a.p_scale->data_ptr<float>() : nullptr;
    dst.cu_count = 0;
    dst.seqlenq_ngroups_swapped = true;
    dst.is_seqlens_k_cumulative = false;
    dst.splitkv_use_fp32_as_accum = false;
    dst.num_splits = 0;
    dst.partition_size = topk;

    (void)stream;
    return dst;
}


// Decode split count. 64:1 has no splitkv kernel. For 64:4 the goal is to fill
// the device: one CTA per (batch, token) is far too few at small batch.
int msa128_default_num_splits(int b, int s_q, int h_kv, int num_sms) {
    if (h_kv != 4) return 1;
    const int64_t tasks = static_cast<int64_t>(b) * s_q;
    if (tasks <= 0) return 1;
    const int64_t target_blocks = (num_sms == 72) ? 64 : num_sms;
    int splits = 2;
    while (splits < 32 && tasks * splits < target_blocks) splits *= 2;
    return splits;
}

// FP8-specific split heuristic; keep BF16 on its existing policy.
static int msa128_fp8_decode_num_splits(int b, int s_q, int h_kv) {
    if (h_kv != 4) return 1;

    const int64_t tasks = static_cast<int64_t>(b) * s_q;
    if (tasks <= 0) return 1;
    if (tasks == 1) return 16;
    if (tasks <= 20) return 8;
    if (tasks <= 64) return 4;
    if (tasks <= 96) return 2;
    return 1;
}

// Tuning / test override. Unset on every production path.
std::optional<int> msa128_force_num_splits() {
    const char* env = std::getenv("FLASH_MLA_BF16_MSA_FORCE_SPLITS");
    if (env == nullptr || env[0] == '\0') return std::nullopt;
    const int v = std::atoi(env);
    TORCH_CHECK(v > 0, "FLASH_MLA_BF16_MSA_FORCE_SPLITS must be positive when set");
    return v;
}

}  // namespace

bool is_msa128_shape(int64_t d_qk, int64_t d_v, int64_t h_q, int64_t h_kv, int64_t topk) {
    return d_qk == 128 && d_v == 128 && h_q == 64 && (h_kv == 1 || h_kv == 4) && topk == 2048;
}

at::Tensor paged_prefill(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& selected, const at::Tensor& k_end,
    const at::Tensor& cu_q, const at::Tensor& page_table, float sm_scale,
    const at::Tensor& q_scale, const at::Tensor& k_scale,
    const at::Tensor& v_scale, const at::Tensor& p_scale) {
    TORCH_CHECK(q.is_cuda(), "MSA paged prefill requires device inputs");
    c10::cuda::CUDAGuard device_guard{q.device()};
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(std::string(props->gcnArchName).compare(0, 6, "gfx938") == 0,
                "MSA paged prefill requires gfx938");
    constexpr auto limit = std::numeric_limits<int>::max();
    for (const auto* t : {&q, &k, &v}) {
        TORCH_CHECK(t->device() == q.device() && t->scalar_type() == at::kFloat8_e4m3fn &&
                    t->dim() == 3 && t->size(2) == 128 && t->stride(2) == 1 &&
                    t->stride(0) <= limit && t->stride(1) <= limit,
                    "expected FP8 Q/K/V with contiguous head dimension 128");
    }
    const auto rows = q.size(0);
    TORCH_CHECK(rows <= limit / 64 && q.size(1) == 64 && k.size(1) == 4 &&
                k.sizes() == v.sizes() && k.size(0) > 0 && k.size(0) <= limit &&
                k.size(0) % 128 == 0, "expected Q[rows,64,128] and paged K/V[tokens,4,128]");
    for (const auto* t : {&selected, &k_end, &cu_q, &page_table}) {
        TORCH_CHECK(t->device() == q.device() && t->scalar_type() == at::kInt &&
                    t->is_contiguous(), "paged metadata must be contiguous device int32");
    }
    TORCH_CHECK(selected.sizes() == at::IntArrayRef({rows, 4, 16}) &&
                k_end.dim() == 1 && k_end.size(0) == rows &&
                cu_q.dim() == 1 && cu_q.numel() >= 2 && cu_q.numel() <= limit &&
                page_table.dim() == 2 && page_table.size(0) == cu_q.numel() - 1 &&
                page_table.size(1) > 0 && page_table.size(1) <= limit / 128,
                "invalid logical page selection or segment geometry");
    for (const auto* t : {&q_scale, &k_scale, &v_scale, &p_scale}) {
        TORCH_CHECK(t->device() == q.device() && t->scalar_type() == at::kFloat &&
                    t->numel() == 1, "expected one FP32 scale per tensor on the Q device");
    }
    auto out = at::empty(q.sizes(), q.options().dtype(at::kBFloat16));
    if (rows == 0) return out;
    // Paged prefill returns only out. V2 skips both stores for null pointers.
    at::Tensor maxima, lse;
    const PrefillArgs args{q, k, v, selected, sm_scale, 128, std::nullopt, std::nullopt,
                           q_scale, k_scale, v_scale, p_scale, out, maxima, lse};
    auto stream = reinterpret_cast<hipStream_t>(at::cuda::getCurrentCUDAStream().stream());
    flash::PagedPrefillParams params{};
    static_cast<Flash_fwd_mla_params_dsa&>(params) = make_prefill_params(args, true, stream);
    params.topk = params.partition_size = 16 * 128;
    params.cu_count = props->multiProcessorCount;
    params.k_end = k_end.data_ptr<int>();
    params.cu_q = cu_q.data_ptr<int>();
    params.page_table = page_table.data_ptr<int>();
    params.segments = page_table.size(0);
    params.pages_per_segment = page_table.size(1);
    run_msa128_fp8_prefill_64x4_dispatch<BFloat16>(params, stream);
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "MSA paged prefill launch failed: ", hipGetErrorString(error));
    return out;
}

bool prefill(const PrefillArgs& args) {
    if (!is_msa128_shape(args.q.size(-1), args.d_v, args.q.size(1), args.kv.size(1),
                         args.indices.size(2))) {
        return false;
    }
    TORCH_CHECK(args.attn_sink.has_value() == false, "MSA128 prefill does not support attn_sink");
    TORCH_CHECK(args.topk_length.has_value() == false,
                "MSA128 prefill does not support topk_length");

    const bool is_fp8 = args.q.scalar_type() == at::kFloat8_e4m3fn;
    if (is_fp8) {
        TORCH_CHECK(args.kv.dtype() == at::kFloat8_e4m3fn && args.v.dtype() == at::kFloat8_e4m3fn,
                    "MSA128 FP8 prefill requires q, kv and v all float8_e4m3fn");
        check_scale(args.q_scale, "q_scale");
        check_scale(args.k_scale, "k_scale");
        check_scale(args.v_scale, "v_scale");
        check_scale(args.p_scale, "p_scale");
        TORCH_CHECK(args.q_scale.has_value() && args.k_scale.has_value() &&
                        args.v_scale.has_value(),
                    "MSA128 FP8 prefill requires q_scale, k_scale, v_scale");
        TORCH_CHECK(args.kv.size(1) == 4, "MSA128 FP8 prefill only supports 64:4");
    }

    c10::cuda::CUDAGuard device_guard{args.q.device()};
    hipStream_t stream = reinterpret_cast<hipStream_t>(at::cuda::getCurrentCUDAStream().stream());
    if (is_fp8) check_fp8_indices_if_enabled(args.indices);

    Flash_fwd_mla_params_dsa params = make_prefill_params(args, is_fp8, stream);
    params.cu_count = static_cast<int>(at::cuda::getCurrentDeviceProperties()->multiProcessorCount);

    if (is_fp8) {
        run_msa128_fp8_prefill_64x4_dispatch<BFloat16>(params, stream);
    } else {
        // A single KV head is shared by all four groups of 16 Q heads.
        // Reuse the same masked prefill path without materializing copies.
        if (params.h_k == 1) {
            params.h_k = 4;
            params.ngroups = 16;
            params.h_h_k_ratio = 0;
            params.k_head_stride = 0;
            params.v_head_stride = 0;
            params.sparse_indices_head_stride = 0;
        }
        run_msa128_prefill_nopage_64_dispatch<BFloat16>(params, stream);
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "MSA128 Stage3 prefill launch failed: ",
                hipGetErrorString(error));
    return true;
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
decode(DecodeArgs& args,
       std::optional<at::Tensor>& tile_scheduler_metadata,
       std::optional<at::Tensor>& num_splits) {
    const int64_t d_qk = args.q.size(-1);
    const int64_t h_q = args.q.size(2);
    const int64_t h_kv = args.kv.size(2);
    const int64_t topk = args.indices.size(-1);
    if (!is_msa128_shape(d_qk, args.d_v, h_q, h_kv, topk)) {
        return {};
    }
    TORCH_CHECK(args.attn_sink.has_value() == false, "MSA128 decode does not support attn_sink");
    TORCH_CHECK(args.topk_length.has_value() == false,
                "MSA128 decode does not support topk_length");

    const bool is_fp8 = args.q.scalar_type() == at::kFloat8_e4m3fn;
    if (is_fp8) {
        TORCH_CHECK(args.kv.dtype() == at::kFloat8_e4m3fn, "MSA128 FP8 decode requires fp8 kv");
        TORCH_CHECK(args.q_scale.has_value() && args.k_scale.has_value() &&
                        args.v_scale.has_value(),
                    "MSA128 FP8 decode requires q_scale, k_scale, v_scale");
        check_scale(args.q_scale, "q_scale");
        check_scale(args.k_scale, "k_scale");
        check_scale(args.v_scale, "v_scale");
        check_scale(args.p_scale, "p_scale");
        TORCH_CHECK(h_kv == 4, "MSA128 FP8 decode only supports 64:4");
    }

    c10::cuda::CUDAGuard device_guard{args.q.device()};
    hipStream_t stream = reinterpret_cast<hipStream_t>(at::cuda::getCurrentCUDAStream().stream());
    if (is_fp8) check_fp8_indices_if_enabled(args.indices);

    const int b = static_cast<int>(args.q.size(0));
    const int s_q = static_cast<int>(args.q.size(1));
    const int d_v = args.d_v;
    auto opts = args.q.options().dtype(at::kBFloat16);

    at::Tensor out = torch::empty({b, s_q, static_cast<int64_t>(h_q), d_v}, opts);
    // Single-split kernels write [B, S, H]. Combine writes the final
    // contiguous [B, H, S] order into the same sized allocation.
    at::Tensor lse_bsh = torch::empty({b, s_q, h_q}, opts.dtype(at::kFloat));

    // MSA decode packs all h_q heads of one token into the seq dimension, so the
    // kv-head axis is the group axis and the kernel indexes heads the same way
    // the 64:1 / 64:4 prefill kernels do.
    const at::Tensor& v_cache = args.v.has_value() ? *args.v : args.kv;
    const at::Tensor indices4d = args.indices.dim() == 4 ? args.indices
                                                         : args.indices.unsqueeze(2);
    const int64_t page_block_size = args.kv.size(1);
    const int64_t padded_k_tokens = static_cast<int64_t>(args.kv.size(0)) * page_block_size;

    Flash_fwd_mla_params_dsa dst;
    std::memset(&dst, 0, sizeof(dst));
    dst.layout = 1;
    dst.b = b;
    dst.h = static_cast<int>(h_kv);
    dst.h_k = static_cast<int>(h_kv);
    dst.h_h_k_ratio = 1;
    dst.mtp = 1;
    dst.ngroups = static_cast<int>(h_q) / dst.h_k;
    dst.topk = static_cast<int>(topk);
    dst.d = 128;
    dst.d_v = d_v;
    dst.scale_softmax = args.sm_scale;
    dst.scale_softmax_log2 = args.sm_scale * 1.442695041f;
    dst.topk_length = nullptr;
    dst.attn_sink = nullptr;
    dst.q_ptr = reinterpret_cast<bf16*>(args.q.data_ptr());
    dst.k_ptr = reinterpret_cast<bf16*>(args.kv.data_ptr());
    dst.v_ptr = reinterpret_cast<bf16*>(v_cache.data_ptr());
    dst.o_ptr = out.data_ptr();
    dst.sparse_indices = const_cast<int*>(indices4d.data_ptr<int>());
    dst.softmax_lse_ptr = lse_bsh.data_ptr<float>();
    dst.scores_max_ptr = nullptr;
    dst.scores_sum_ptr = nullptr;
    dst.block_table = nullptr;
    dst.block_table_batch_stride = 0;
    dst.page_block_size = static_cast<int>(page_block_size);
    dst.is_causal = false;

    dst.q_batch_stride = static_cast<int>(args.q.stride(0));
    dst.q_token_stride = static_cast<int>(args.q.stride(1));
    dst.q_head_stride = static_cast<int>(args.q.stride(2));
    dst.q_row_stride = dst.q_head_stride;

    dst.k_batch_stride = static_cast<int>(args.kv.stride(0));
    dst.k_row_stride = static_cast<int>(args.kv.stride(1));
    dst.k_head_stride = static_cast<int>(args.kv.stride(2));

    dst.v_batch_stride = static_cast<int>(v_cache.stride(0));
    dst.v_row_stride = static_cast<int>(v_cache.stride(1));
    dst.v_head_stride = static_cast<int>(v_cache.stride(2));

    dst.o_batch_stride = static_cast<int>(out.stride(0));
    dst.o_row_stride = static_cast<int>(out.stride(1));
    dst.o_head_stride = static_cast<int>(out.stride(2));

    dst.sparse_indices_batch_stride = static_cast<int>(indices4d.stride(0));
    dst.sparse_indices_row_stride = static_cast<int>(indices4d.stride(1));
    dst.sparse_indices_head_stride = static_cast<int>(indices4d.stride(2));
    dst.sparse_indices_topk_stride = static_cast<int>(indices4d.stride(3));

    // One CTA owns one token's worth of heads: seq dimension is the head count.
    dst.seqlen_q = static_cast<int>(s_q * h_q);
    dst.seqlen_k = static_cast<int>(padded_k_tokens);
    dst.max_seqlen = s_q;
    dst.is_bf16 = !is_fp8;
    dst.is_e4m3 = is_fp8;
    dst.is_int8 = false;
    dst.scales_q_ptr = args.q_scale.has_value() ? args.q_scale->data_ptr<float>() : nullptr;
    dst.scales_k_ptr = args.k_scale.has_value() ? args.k_scale->data_ptr<float>() : nullptr;
    dst.scales_v_ptr = args.v_scale.has_value() ? args.v_scale->data_ptr<float>() : nullptr;
    dst.scales_p_ptr = args.p_scale.has_value() ? args.p_scale->data_ptr<float>() : nullptr;
    dst.cu_count = static_cast<int>(at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
    dst.seqlenq_ngroups_swapped = true;
    dst.is_seqlens_k_cumulative = false;
    dst.decode_use_c_load = padded_k_tokens > 32LL * 64 * 1024;

    int requested_num_splits =
        msa128_default_num_splits(b, s_q, static_cast<int>(h_kv), dst.cu_count);

    if (is_fp8) {
        requested_num_splits = msa128_fp8_decode_num_splits(
            b, s_q, static_cast<int>(h_kv));

        // FP8 honours an explicit num_splits tensor; env force never overrides it.
        const bool has_explicit =
            num_splits.has_value() && num_splits->defined() && num_splits->numel() == 1;
        if (has_explicit) {
            requested_num_splits = num_splits->item<int>();
        } else if (auto forced = msa128_force_num_splits(); forced.has_value()) {
            requested_num_splits = *forced;
        }
        TORCH_CHECK(requested_num_splits == 1 || requested_num_splits == 2 ||
                        requested_num_splits == 4 || requested_num_splits == 8
                        || requested_num_splits == 16,
                    "MSA128 FP8 decode only supports num_splits in {1,2,4,8,16}");
    } else if (auto forced = msa128_force_num_splits(); forced.has_value()) {
        // BF16 ignores the num_splits tensor; only the env knob overrides.
        requested_num_splits = *forced;
    }
    if (h_kv != 4) {
        TORCH_CHECK(requested_num_splits == 1, "MSA128 64:1 does not support splitkv");
    } else if (requested_num_splits != 1) {
        TORCH_CHECK(requested_num_splits == 2 || requested_num_splits == 4 ||
     requested_num_splits == 8 || requested_num_splits == 16 ||
     requested_num_splits == 32,
     "MSA128 splitkv currently only supports num_splits in {2,4,8,16,32}");
    }
    dst.num_splits = requested_num_splits;
    dst.splitkv_use_fp32_as_accum = dst.num_splits > 1;
    dst.num_sm_parts = dst.num_splits;
    dst.tile_scheduler_metadata_ptr = nullptr;
    dst.num_splits_ptr = nullptr;
    dst.partition_size = static_cast<int>(topk);
    if (dst.num_splits > 1) {
        dst.partition_size =
            std::max(64, (dst.partition_size + dst.num_splits - 1) / dst.num_splits);
        dst.partition_size = ((dst.partition_size + 63) / 64) * 64;
    }

    // splitkv writes per-split partials; the MSA combine kernel reduces them into
    // out / lse. Single-split decode writes out / lse directly.
    at::Tensor out_accum;
    at::Tensor lse_accum;
    if (dst.num_splits > 1) {
        const int total_num_splits = b * dst.num_splits;
        lse_accum = torch::empty({total_num_splits, s_q, h_q}, opts.dtype(at::kFloat));
        out_accum = torch::empty({total_num_splits, s_q, h_q, d_v}, opts.dtype(at::kFloat));
        dst.softmax_lse_ptr = lse_accum.data_ptr<float>();
        dst.oaccum_ptr = out_accum.data_ptr();
    }

    if (is_fp8) {
        run_msa128_fp8_decode_64x4_dispatch<BFloat16>(dst, stream);
    } else {
        run_msa128_prefill_nopage_64_dispatch<BFloat16>(dst, stream);
    }
    if (dst.num_splits > 1) {
        CombineParams combine_params = {};
        combine_params.b = b;
        combine_params.s_q = s_q;
        combine_params.h_q = static_cast<int>(h_q);
        combine_params.d_v = d_v;
        combine_params.lse = lse_bsh.data_ptr<float>();
        combine_params.out = out.data_ptr();
        combine_params.stride_lse_b = static_cast<int>(lse_bsh.stride(0));
        combine_params.stride_lse_s_q = 1;
        combine_params.stride_o_b = static_cast<int>(out.stride(0));
        combine_params.stride_o_s_q = static_cast<int>(out.stride(1));
        combine_params.stride_o_h_q = static_cast<int>(out.stride(2));
        combine_params.lse_accum = lse_accum.data_ptr<float>();
        combine_params.o_accum = out_accum.data_ptr<float>();
        combine_params.stride_lse_accum_split = static_cast<int>(lse_accum.stride(0));
        combine_params.stride_lse_accum_s_q = static_cast<int>(lse_accum.stride(1));
        combine_params.stride_o_accum_split = static_cast<int>(out_accum.stride(0));
        combine_params.stride_o_accum_s_q = static_cast<int>(out_accum.stride(1));
        combine_params.stride_o_accum_h_q = static_cast<int>(out_accum.stride(2));
        combine_params.tile_scheduler_metadata_ptr = nullptr;
        combine_params.num_splits_ptr = nullptr;
        combine_params.num_sm_parts = dst.num_splits;
        combine_params.attn_sink = nullptr;
        combine_params.stream = at::cuda::getCurrentCUDAStream().stream();
        combine_params.use_split_kv = true;
        combine_params.num_splits = dst.num_splits;
        combine_params.seqlens_k_ptr = nullptr;
        combine_params.partition_block_nums = 0;
        run_msa128_combine_kernel<hytlass::bfloat16_t>(combine_params);
    }

    at::Tensor lse = dst.num_splits > 1 ? lse_bsh.view({b, h_q, s_q})
                                        : lse_bsh.transpose(1, 2).contiguous();

    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "MSA128 Stage3 decode launch failed: ",
                hipGetErrorString(error));
    (void)tile_scheduler_metadata;
    (void)num_splits;
    return {out, lse, std::nullopt, std::nullopt};
}

}  // namespace msa128::stage3
