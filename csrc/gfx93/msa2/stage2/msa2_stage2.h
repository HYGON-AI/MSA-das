#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> msa2_stage2_topk_select(
    const at::Tensor& score, const at::Tensor& visible_blocks,
    int64_t init_blocks, int64_t local_blocks,
    const std::optional<at::Tensor>& out_indices, const std::optional<at::Tensor>& out_lengths);

at::Tensor msa2_expand_block_indexes(
    const at::Tensor& indices, const at::Tensor& lengths, const at::Tensor& cu_seqlens_q,
    const at::Tensor& seq_lens, const at::Tensor& main_page_table);
