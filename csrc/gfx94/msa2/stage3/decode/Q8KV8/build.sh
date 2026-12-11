#!/usr/bin/env bash
# Standalone build against the stage3 owner checkout or integrated tree.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
common_root=${MSA2_STAGE3_ROOT:-$(cd "$here/../.." && pwd)}
torch_root=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("torch").submodule_search_locations[0])')
abi=$(python3 -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
mkdir -p build
bash "$common_root/prefill/Q8KV8/build.sh"
hipcc -x hip --offload-arch=gfx946 -std=c++20 -O3 -fPIC -shared \
  -D_GLIBCXX_USE_CXX11_ABI="$abi" -I"$torch_root/include" -I"$torch_root/include/torch/csrc/api/include" \
  -I"$common_root/../../.." \
  "$here/decode.cu" "$here/combine.cu" \
  -L"$PWD/build" -l:msa2_stage3.so -Wl,-rpath,'$ORIGIN' \
  -L"$torch_root/lib" -Wl,-rpath,"$torch_root/lib" -ltorch_cpu -ltorch_hip -lc10 -lc10_hip \
  -o build/msa2_stage3_decode.so
