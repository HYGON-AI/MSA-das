#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

hipcc --version
aicc --version

"$PYTHON" - <<'PY'
import torch

if torch.version.hip is None:
    raise RuntimeError("Expected a HIP-enabled Torch build")
print("torch:", torch.__version__)
print("hip:", torch.version.hip)
PY

export MSA_BUILD_OPT="${MSA_BUILD_OPT:-1}"
export MSA_LOCAL_VERSION="${MSA_LOCAL_VERSION:-$(date -u +%y%m%d%H%M).g$(git rev-parse --short=6 HEAD)}"
bash build_wheel.sh

shopt -s nullglob
wheels=(dist/msa-*.whl)
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "Expected exactly one msa wheel in dist/, found ${#wheels[@]}" >&2
  exit 1
fi

torch_path=$("$PYTHON" -c "import os, torch; print(os.path.dirname(torch.__file__))")
if [[ -z "${torch_path}" || ! -d "${torch_path}/lib" ]]; then
  echo "Unable to locate the PyTorch library directory" >&2
  exit 1
fi
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${torch_path}/lib:${LD_LIBRARY_PATH}"
else
  export LD_LIBRARY_PATH="${torch_path}/lib"
fi

platform="manylinux_$(ldd --version | awk 'NR==1 {print $NF}' | tr '.' '_')_x86_64"
echo "Repairing ${wheels[0]} for ${platform}"
auditwheel show "${wheels[0]}"

excludes=(
  --exclude "libgalaxyhip.so*"
  --exclude "libMIOpen.so*"
  --exclude "librccl.so*"
  --exclude "libhipblas.so*"
  --exclude "libhipfft.so*"
  --exclude "libhiprand.so*"
  --exclude "libhipsolver.so*"
  --exclude "libhipsparse.so*"
  --exclude "libhipnn.so*"
  --exclude "librocblas.so*"
  --exclude "librocsolver.so*"
  --exclude "librocfft.so*"
  --exclude "librocrand.so*"
  --exclude "librocsparse.so*"
  --exclude "librocm_smi64.so*"
  --exclude "librocfft-device-*.so*"
  --exclude "libc10.so*"
  --exclude "libc10_hip.so*"
  --exclude "libtorch_cpu.so*"
  --exclude "libtorch_hip.so*"
  --exclude "libtorch_python.so*"
  --exclude "libtorch.so*"
  --exclude "libtorchaudio*"
  --exclude "_torchaudio*"
  --exclude "libavcodec*"
  --exclude "libavdevice*"
  --exclude "libavfilter*"
  --exclude "libavformat*"
  --exclude "libavutil*"
  --exclude "libsox*"
  --exclude "libhipblaslt.so*"
  --exclude "libnuma.so*"
)

repaired_dir="${CI_WORK_DIR}/wheelhouse"
mkdir -p "${repaired_dir}" output
auditwheel repair --plat "${platform}" --strip "${excludes[@]}" -w "${repaired_dir}" "${wheels[0]}"

repaired=("${repaired_dir}"/msa-*manylinux*.whl)
if [[ "${#repaired[@]}" -ne 1 ]]; then
  echo "Expected exactly one repaired manylinux msa wheel, found ${#repaired[@]}" >&2
  exit 1
fi

cp -- "${repaired[0]}" output/
ls -lh output/*.whl
