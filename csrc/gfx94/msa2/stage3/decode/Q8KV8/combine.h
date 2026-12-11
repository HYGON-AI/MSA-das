#pragma once
#include <ATen/ATen.h>
#include <tuple>

namespace msa2::stage3::decode {
std::tuple<at::Tensor, at::Tensor> combine(const at::Tensor& partial, const at::Tensor& lse);
}
