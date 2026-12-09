#pragma once

#include "common.h"
#include "msa128.h"

static std::vector<at::Tensor> sparse_attn_prefill_interface(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length,
    const std::optional<at::Tensor> &v = std::nullopt,
    const std::optional<at::Tensor> &q_scale = std::nullopt,
    const std::optional<at::Tensor> &k_scale = std::nullopt,
    const std::optional<at::Tensor> &v_scale = std::nullopt,
    const std::optional<at::Tensor> &p_scale = std::nullopt
) {
    KU_CHECK_DEVICE(q);
    at::cuda::CUDAGuard device_guard{q.device()};
    Arch arch;
    TORCH_CHECK(arch.is_gfx93x() || arch.is_gfx92x(), "Unsupported MSA prefill architecture: ", arch.archName);
    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    const auto s_q = q.size(0);
    const auto h_q = q.size(1);
    const auto h_kv = kv.size(1);
    TORCH_CHECK(msa128::stage3::is_msa128_shape(q.size(2), d_v, h_q, h_kv, indices.size(2)),
                "MSA prefill requires d_qk=d_v=128, h_q=64, h_kv=1 or 4, and topk=2048");
    KU_CHECK_SHAPE(kv, kv.size(0), h_kv, 128);
    KU_CHECK_SHAPE(indices, s_q, h_kv, 2048);
    const at::Tensor& values = v.has_value() ? *v : kv;
    TORCH_CHECK(q.device() == kv.device() && q.device() == values.device() && q.device() == indices.device(),
                "MSA prefill tensors must be on the same device");
    TORCH_CHECK(values.sizes() == kv.sizes(), "MSA prefill K and V must have matching shapes");
    TORCH_CHECK((q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kFloat8_e4m3fn) &&
                kv.scalar_type() == q.scalar_type() && values.scalar_type() == q.scalar_type(),
                "MSA prefill requires matching BF16 or FP8 E4M3FN Q, K and V");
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
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);

    auto out = torch::empty({s_q, h_q, d_v}, q.options().dtype(at::kBFloat16));
    auto max_logits = torch::empty({s_q, h_q}, q.options().dtype(at::kFloat));
    auto lse = torch::empty_like(max_logits);
    if (s_q > 0) {
        msa128::stage3::PrefillArgs args{
            q, kv, values, indices, sm_scale, d_v, attn_sink, topk_length,
            q_scale, k_scale, v_scale, p_scale, out, max_logits, lse};
        TORCH_CHECK(msa128::stage3::prefill(args), "Unsupported MSA prefill shape");
    }
    return {out, max_logits, lse};
}
