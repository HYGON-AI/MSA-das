#!/usr/bin/env bash
# Build the isolated stage library from the repo root or any working directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
read -r torch_root abi < <(python -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent,int(torch._C._GLIBCXX_USE_CXX11_ABI))')
out=${1:-build/libmsa2_stage1_prefill.so}
mkdir -p "$(dirname "$out")"
hipcc -x hip -std=c++17 -O3 --offload-arch=gfx946 -fPIC -shared \
  "-D_GLIBCXX_USE_CXX11_ABI=$abi" -I"$torch_root/include" \
  "$here/stage1_prefill.cu" -L"$torch_root/lib" -Wl,-rpath,"$torch_root/lib" \
  -ltorch_hip -ltorch_cpu -lc10_hip -lc10 -o "$out"
