#include "gfx94/msa2/stage3/common/q8kv8.h"
#include "combine.h"
#include <torch/library.h>

namespace msa2::stage3::decode {
std::tuple<at::Tensor, at::Tensor> run(
        const at::Tensor& q, const at::Tensor& kv, const at::Tensor& tokens,
        const at::Tensor& lengths, const at::Tensor& request, const at::Tensor& position,
        const at::Tensor& seq_lens, const at::Tensor& address_table,
        double sm_scale, int64_t splits) {
    TORCH_CHECK(splits == 1 || splits == 2 || splits == 4 || splits == 8, "unsupported decode split count");
    auto result = q8kv8_attention(q, kv, tokens, lengths, request, position, seq_lens,
                                  address_table, sm_scale, splits);
    if (splits == 1) return result;
    return combine(std::get<0>(result), std::get<1>(result));
}

TORCH_LIBRARY_FRAGMENT(msa2, m) {
    m.def("stage3_decode_q8kv8(Tensor q, Tensor kv, Tensor tokens, Tensor lengths, Tensor request, "
          "Tensor position, Tensor seq_lens, Tensor address_table, float sm_scale=0.0625, int splits=1) "
          "-> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(msa2, CUDA, m) {
    m.impl("stage3_decode_q8kv8", TORCH_FN(run));
}
}  // namespace msa2::stage3::decode
