#pragma once

// MSA 128 splitkv combine. Separate from the DSA 512 combine in
// csrc/gfx9/decode/combine/: that one is specialized for d_v == 512, this one
// for d_v == 128 and the MSA split counts (2/4/8/16/32). Nothing in the DSA or
// dense decode path reaches this symbol.

#include "params.h"

namespace msa128::stage3 {

template <typename ElementT>
void run_msa128_combine_kernel(CombineParams& params);

}  // namespace msa128::stage3
