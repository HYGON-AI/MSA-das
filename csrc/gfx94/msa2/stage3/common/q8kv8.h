#pragma once
#include <ATen/ATen.h>
#include <tuple>

namespace msa2::stage3 {
// Prepared metadata on the Q device. tokens[R,2048] are request-logical;
// page_table[B,P] or flat_offsets[B+1] is selected by the rank of KV.
// S=1 returns BF16 [R,128,192], FP32 [R,128]; S>1 returns normalized
// FP32 partials [R,S,128,192], natural LSE [R,S,128].
std::tuple<at::Tensor, at::Tensor> q8kv8_attention(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& tokens,
    const at::Tensor& lengths, const at::Tensor& request, const at::Tensor& position,
    const at::Tensor& seq_lens, const at::Tensor& address_table,
    double sm_scale, int64_t splits);
}  // namespace msa2::stage3
