#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
torch_root=$(python -c 'import importlib.util; print(importlib.util.find_spec("torch").submodule_search_locations[0])')
mkdir -p build
hipcc --offload-arch=gfx946 -std=c++17 -O3 -fPIC -shared "$here/attention.hip" \
  -Xarch_device -mllvm=-support-512-vgprs=true \
  -I"$torch_root/include" -I"$torch_root/include/torch/csrc/api/include" \
  -L"$torch_root/lib" -Wl,-rpath,"$torch_root/lib" -ltorch_cpu -ltorch_hip -lc10 -lc10_hip \
  -o build/msa2_stage3.so

# DTK revisions have used different encodings for the generic F8/F6/F4 builtin.
# Validate the emitted instruction family on the same target used for launch.
dtk=${DTK_HOME:-/opt/dtk}
"$dtk/llvm/bin/llvm-objcopy" --dump-section .hip_fatbin=build/stage3.fatbin build/msa2_stage3.so
"$dtk/llvm/bin/clang-offload-bundler" -type=o -input=build/stage3.fatbin \
    -targets=hipv4-amdgcn-amd-amdhsa--gfx946 -unbundle -output=build/stage3.hsaco
"$dtk/aillvm/bin/llvm-objdump" -d --mcpu=gfx946 build/stage3.hsaco > build/stage3.isa
grep -q 'v_mmac_f32_16x16x32_fp8_fp8' build/stage3.isa
grep -q 's_abarrier_test_wait' build/stage3.isa
if grep -Eq 'v_mmac_f32_16x16x32_fp4|s_abarrier_try_wait' build/stage3.isa; then
    exit 1
fi
