#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <tuple>

using Msa2AttentionResult = std::tuple<at::Tensor, std::optional<at::Tensor>>;

int64_t msa2_stage3_num_splits(int64_t rows, int64_t batch, int64_t kv_tokens);

Msa2AttentionResult msa2_stage3_attention_fp8(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    const at::Tensor& lengths, const at::Tensor& cu_seqlens_q, const at::Tensor& seq_lens,
    const at::Tensor& q_scale, const at::Tensor& k_scale, const at::Tensor& v_scale,
    const std::optional<at::Tensor>& page_table, const std::optional<at::Tensor>& kv_indptr,
    const std::optional<at::Tensor>& p_scale, float sm_scale, int64_t num_splits, bool return_lse,
    const std::optional<at::Tensor>& out, const std::optional<at::Tensor>& out_lse,
    const std::optional<at::Tensor>& partial_o, const std::optional<at::Tensor>& partial_lse);

Msa2AttentionResult msa2_stage3_combine_fp8(
    const at::Tensor& partial_o, const at::Tensor& partial_lse, bool return_lse,
    const std::optional<at::Tensor>& out, const std::optional<at::Tensor>& out_lse);
