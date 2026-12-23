#pragma once

#include "common.h"
#include "msa128_pages.h"

static std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
sparse_attn_decode_interface(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    const std::optional<at::Tensor> &topk_length,
    const std::optional<at::Tensor> &attn_sink, // [h_q]
    std::optional<at::Tensor> &tile_scheduler_metadata,
    std::optional<at::Tensor> &num_splits,
    const std::optional<at::Tensor> &extra_kv,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length,
    int d_v,
    float sm_scale,
    const std::optional<at::Tensor> &v = std::nullopt,
    const std::optional<at::Tensor> &q_scale = std::nullopt,
    const std::optional<at::Tensor> &k_scale = std::nullopt,
    const std::optional<at::Tensor> &v_scale = std::nullopt,
    const std::optional<at::Tensor> &p_scale = std::nullopt,
    const std::optional<at::Tensor> &k_end = std::nullopt,
    const std::optional<at::Tensor> &page_table = std::nullopt,
    const std::optional<at::Tensor> &kv_page_indptr = std::nullopt
) {
    KU_CHECK_DEVICE(q);
    at::cuda::CUDAGuard device_guard{q.device()};
    Arch arch;
    TORCH_CHECK(arch.is_gfx93x() || arch.is_gfx92x(), "Unsupported MSA decode architecture: ", arch.archName);
    KU_CHECK_NDIM(q, 4);
    KU_CHECK_NDIM(kv, 4);
    TORCH_CHECK(indices.dim() == 3 || indices.dim() == 4,
                "MSA decode indices must be [b, s_q, topk] or [b, s_q, h_kv, topk]");
    TORCH_CHECK(!extra_kv && !extra_indices && !extra_topk_length, "MSA decode takes one KV cache");
    const auto h_kv = kv.size(2);
    const bool paged = indices.size(-1) == 16;
    const int64_t topk = paged ? 2048 : indices.size(-1);
    TORCH_CHECK(msa128::stage3::is_msa128_shape(q.size(3), d_v, q.size(2), h_kv, topk),
                "MSA decode requires d_qk=d_v=128, h_q=64, h_kv=1 or 4, and 16 pages or 2048 tokens");
    TORCH_CHECK(kv.size(3) == 128, "MSA decode requires a K head dimension of 128");
    TORCH_CHECK(indices.size(0) == q.size(0) && indices.size(1) == q.size(1),
                "MSA decode indices must match the batch and query lengths");
    const at::Tensor& values = v.has_value() ? *v : kv;
    TORCH_CHECK(values.sizes() == kv.sizes(), "MSA decode K and V must have matching shapes");
    TORCH_CHECK(q.device() == kv.device() && q.device() == values.device() && q.device() == indices.device(),
                "MSA decode tensors must be on the same device");
    TORCH_CHECK((q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kFloat8_e4m3fn) &&
                kv.scalar_type() == q.scalar_type() && values.scalar_type() == q.scalar_type(),
                "MSA decode requires matching BF16 or FP8 E4M3FN Q, K and V");
    for (const auto* scale : {&q_scale, &k_scale, &v_scale, &p_scale}) {
        if (scale->has_value()) {
            TORCH_CHECK((*scale)->device() == q.device() &&
                        (*scale)->scalar_type() == at::kFloat &&
                        (*scale)->numel() == 1 && (*scale)->is_contiguous(),
                        "MSA scales must be contiguous FP32 scalars on Q's device");
        }
    }
    KU_CHECK_DTYPE(indices, torch::kInt32);
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(values);
    const auto pages = msa128::stage3::check_page_map(
        arch, paged, q, kv, values, indices, k_end, page_table, kv_page_indptr, std::nullopt);

    // Give a shared token list a zero head stride when multiple heads use it.
    auto per_head = indices.dim() == 3 ? indices.unsqueeze(2) : indices;
    per_head = per_head.expand({q.size(0), q.size(1), h_kv, indices.size(-1)});
    msa128::stage3::DecodeArgs args{
        q, kv, per_head, topk_length, attn_sink, v,
        q_scale, k_scale, v_scale, p_scale, d_v, sm_scale, pages};
    return msa128::stage3::decode(args, tile_scheduler_metadata, num_splits);
}
