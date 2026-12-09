#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "Building msa wheel in ${repo_root}"
cd "${repo_root}"

export PYTHON="${PYTHON:-python}"
PYTHON_VERSION="$("${PYTHON}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

declare -A NUMPY_VERSIONS=(
  ["3.8"]="1.21.6"
  ["3.9"]="1.22.4"
  ["3.10"]="1.24.3"
  ["3.11"]="1.26.2"
  ["3.12"]="1.26.2"
  ["3.13"]="2.1.2"
  ["3.14"]="2.3.4"
)
NUMPY_VERSION="${NUMPY_VERSIONS[$PYTHON_VERSION]:-}"
PIP_CONSTRAINT="${PIP_CONSTRAINT:-$(mktemp)}"
export PIP_CONSTRAINT
printf '%s\n' "numpy${NUMPY_VERSION:+==${NUMPY_VERSION}}" > "${PIP_CONSTRAINT}"
if [[ -n "${TORCH_VERSION:-}" ]]; then
  printf 'torch==%s\n' "${TORCH_VERSION}" >> "${PIP_CONSTRAINT}"
fi
"${PYTHON}" -m pip install numpy setuptools==79.0.1 wheel packaging ninja auditwheel patchelf \
  -i https://pypi.tuna.tsinghua.edu.cn/simple/

hipcc --version

"${PYTHON}" - <<'PY'
import torch

if torch.version.hip is None:
    raise RuntimeError("Expected a HIP-enabled Torch build")
print("torch:", torch.__version__)
print("hip:", torch.version.hip)
PY

MSA_BUILD_OPT="${MSA_BUILD_OPT:-1}" bash build_wheel.sh

shopt -s nullglob
wheels=(dist/msa-*.whl)
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "Expected exactly one msa wheel in dist/, found ${#wheels[@]}" >&2
  exit 1
fi

torch_path="$("${PYTHON}" -c "import torch, os; print(os.path.dirname(torch.__file__))")"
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

auditwheel repair --plat "${platform}" --strip "${excludes[@]}" -w dist "${wheels[0]}"

repaired=(dist/msa-*manylinux*.whl)
if [[ "${#repaired[@]}" -ne 1 ]]; then
  echo "Expected exactly one repaired manylinux msa wheel in dist/, found ${#repaired[@]}" >&2
  exit 1
fi
