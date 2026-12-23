#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

mode=test
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --mode)
      if [[ "$#" -lt 2 || -z "$2" ]]; then
        echo "ERROR: --mode requires 'build' or 'test'" >&2
        exit 2
      fi
      mode="$2"
      shift 2
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "$mode" in
  build|test) ;;
  *)
    echo "ERROR: Unsupported mode '${mode}'; expected 'build' or 'test'" >&2
    exit 2
    ;;
esac

"$PYTHON" - <<'PY'
import os
import sys
import sysconfig
from pathlib import Path

assert f"{sys.version_info.major}.{sys.version_info.minor}" == os.environ["PYTHON_VERSION"], sys.version
assert Path(sysconfig.get_path("include"), "Python.h").is_file()
PY

: "${AICC_INSTALLER_URL:=${RESOURCE_SERVER_URL:+${RESOURCE_SERVER_URL%/}/ai_cc/Nightly/hcu_llvm_installer.sh}}"
: "${AICC_INSTALLER_URL:?Set AICC_INSTALLER_URL or RESOURCE_SERVER_URL}"
curl -fsSL --retry 3 --retry-delay 2 \
  -o "${CI_WORK_DIR}/hcu_llvm_installer.sh" \
  "${AICC_INSTALLER_URL}"
bash "${CI_WORK_DIR}/hcu_llvm_installer.sh" --major "${AICC_MAJOR_VERSION}" --dtk-dir "${DTK_ROOT}"
test -f "${DTK_ROOT}/hcu_llvm.info"
cat "${DTK_ROOT}/hcu_llvm.info"

printf 'torch==%s\nnumpy==%s\n' "${TORCH_VERSION}" "${NUMPY_VERSION}" > "${CI_WORK_DIR}/constraints.txt"
cat "${CI_WORK_DIR}/constraints.txt"

"$PYTHON" -m pip install --force-reinstall --no-deps --constraint "${CI_WORK_DIR}/constraints.txt" \
  --index-url "${PIP_INDEX_URL}" "torch==${TORCH_VERSION}"

if [[ "$mode" == build ]]; then
  "$PYTHON" -m pip install --upgrade --constraint "${CI_WORK_DIR}/constraints.txt" \
    "torch==${TORCH_VERSION}" "numpy==${NUMPY_VERSION}" \
    setuptools==79.0.1 wheel packaging ninja auditwheel patchelf
else
  "$PYTHON" -m pip install --upgrade --constraint "${CI_WORK_DIR}/constraints.txt" \
    "torch==${TORCH_VERSION}" "numpy==${NUMPY_VERSION}" \
    pytest rich ninja
  # Resolve the HCU Triton package against the selected Torch and DTK tags.
  "$PYTHON" .github/scripts/install-hcu-dsl.py \
    --package triton \
    --dtk-ver "${DTK_VER}" \
    --torch-version "${TORCH_VERSION}" \
    --index-url "${PIP_INDEX_URL}" \
    --constraint "${CI_WORK_DIR}/constraints.txt"
fi

"$PYTHON" -m pip check
if [[ "$mode" == test ]]; then
  "$PYTHON" -m pip show torch triton numpy pytest rich
else
  "$PYTHON" -m pip show torch numpy setuptools wheel auditwheel
fi

MODE="$mode" "$PYTHON" - <<'PY'
import os
import sys
from importlib.metadata import version
import numpy
import torch

expected_torch = os.environ["TORCH_VERSION"]
actual_torch = torch.__version__.split("+", 1)[0]
assert actual_torch == expected_torch, (actual_torch, expected_torch)
# Vendor build tags are recorded in wheel metadata, not always in torch.__version__.
torch_package_version = version("torch")
assert torch_package_version.split("+", 1)[0] == expected_torch, (torch_package_version, expected_torch)
assert numpy.__version__ == os.environ["NUMPY_VERSION"], numpy.__version__
expected_dtk_tag = f"dtk{os.environ['DTK_VER']}"
assert expected_dtk_tag in torch_package_version, (torch_package_version, expected_dtk_tag)
if os.environ["MODE"] == "test":
    import triton

    expected_torch_tag = "torch" + expected_torch.replace(".", "")
    triton_version = version("triton")
    assert expected_torch_tag in triton_version, ("triton", triton_version, expected_torch_tag)
    assert expected_dtk_tag in triton_version, ("triton", triton_version, expected_dtk_tag)
    print(f"Triton runtime: version={triton_version}; path={triton.__file__}")

print(f"Validated dependency set ({os.environ['MODE']}): torch={torch.__version__}, numpy={numpy.__version__}")
print(f"Python runtime: {sys.executable}; version={sys.version}; prefix={sys.prefix}; base_prefix={sys.base_prefix}")
print(f"Torch runtime: version={torch_package_version}; path={torch.__file__}")
PY
