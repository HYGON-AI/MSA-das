#pragma once

#include <ATen/core/Tensor.h>
#include <tuple>

at::Tensor msa2_stage1_compress_fp8(
    const at::Tensor& index_k, const at::Tensor& compress_query,
    const at::Tensor& cu_seqlens_k, const at::Tensor& past_lens,
    const at::Tensor& page_table, const at::Tensor& raw_tail,
    const at::Tensor& k_cache, const at::Tensor& k_scale, int64_t max_new_tokens);

std::tuple<at::Tensor, at::Tensor> msa2_stage1_block_max_fp8(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& k_scale,
    const at::Tensor& cu_seqlens_q, const at::Tensor& seq_lens,
    const at::Tensor& page_table, int64_t max_kv_len, float sm_scale,
    int64_t init_blocks, int64_t local_blocks, bool is_prefill);
