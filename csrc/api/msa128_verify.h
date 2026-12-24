// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <optional>

// Owns one fixed-width graph workspace on the caller's execution stream.
// Inputs may change in place. Consume selected pages before the next select.
namespace msa128 {
class Verify8PageSelector {
public:
    Verify8PageSelector(at::Tensor ends, at::Tensor page_ids, at::Tensor scale,
                        int64_t pages_per_request);

    at::Tensor select(const at::Tensor& query, const at::Tensor& cache);
    at::Tensor select_scores(const at::Tensor& scores);

private:
    at::Tensor ends_, page_ids_, scale_, metadata_, work_prefix_, scores_, selected_;
    int pages_, queries_, batch_, padded_pages_, work_;
    at::Tensor select_scores_impl(const at::Tensor& scores, bool packed);
};

// Compact int4 descriptors per selected page. Returns int8 [B,8,64,128]
// and the dynamic float32 output scale [B*8,1] consumed by the O projection.
std::tuple<at::Tensor, at::Tensor> verify8_spans_int8(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& spans, const at::Tensor& scale,
    const std::optional<at::Tensor>& p_scale);

}  // namespace msa128
