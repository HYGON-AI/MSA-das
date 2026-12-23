#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# Source this file in every step: exports do not persist between Actions steps.
set -eo pipefail
export DTK_ROOT="${DTK_ROOT:-/opt/dtk}"
# shellcheck source=/dev/null
source "${DTK_ROOT}/env.sh"

# Ensure a GCC >= 9 host compiler with -std=c++20 support is active on Rocky Linux 8.
_cxx_ok() {
  local cxx="$1"
  command -v "$cxx" >/dev/null 2>&1 || return 1
  local major
  major=$("$cxx" -dumpfullversion -dumpversion 2>/dev/null | cut -d. -f1)
  [[ -n "$major" && "$major" -ge 9 ]] || return 1
  printf 'int main() { return 0; }\n' | "$cxx" -std=c++20 -x c++ -fsyntax-only - >/dev/null 2>&1
}

if ! _cxx_ok "${CXX:-g++}"; then
  for toolset in /opt/rh/gcc-toolset-13/enable /opt/rh/gcc-toolset-12/enable /opt/rh/gcc-toolset-11/enable /opt/rh/gcc-toolset-10/enable /opt/rh/gcc-toolset-9/enable; do
    if [[ -r "$toolset" ]]; then
      # shellcheck source=/dev/null
      source "$toolset"
      if _cxx_ok g++; then
        export CXX=g++
        export CC=gcc
        break
      fi
    fi
  done
fi

set -u
cd "${GITHUB_WORKSPACE:?}"
git config --global --add safe.directory "${GITHUB_WORKSPACE}"
export PYTHON="${PYTHON:-python3}"
# Keep build and correctness on the same NumPy for each Python version.
if [[ -z "${NUMPY_VERSION:-}" ]]; then
  case "${PYTHON_VERSION:?}" in
    3.10) export NUMPY_VERSION=1.25.2 ;;
    3.12) export NUMPY_VERSION=1.26.4 ;;
    *) echo "Unsupported Python ${PYTHON_VERSION}: configure a matching NumPy version in common.sh" >&2; exit 1 ;;
  esac
else
  export NUMPY_VERSION
fi
export CI_PROJECT_DIR="${GITHUB_WORKSPACE}"
export CI_JOB_ID="${GITHUB_RUN_ID:?}_${GITHUB_RUN_ATTEMPT:?}_${GITHUB_JOB:?}_${DTK_VER:?}_${PYTHON_VERSION:?}_${TORCH_VERSION:?}"
export CI_WORK_DIR="${RUNNER_TEMP:?}/msa-das-${CI_JOB_ID}"
export WHEEL_OUTPUT="${CI_PROJECT_DIR}/output/dtk${DTK_VER}/py${PYTHON_VERSION}/torch${TORCH_VERSION}"
# Cap default parallel compile jobs to avoid OOM in container pods where nproc reports host cores.
export MAX_JOBS="${MAX_JOBS:-8}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export PIP_DEFAULT_TIMEOUT=600 PIP_RETRIES=10 PIP_RESUME_RETRIES=10
: "${PYPI_URL:?Set the PYPI_URL repository variable}"
export PIP_INDEX_URL="${PYPI_URL%/}/nightly/dtk${DTK_VER}/+simple/"
# pip requires a hostname, without scheme, port or path.
export PIP_TRUSTED_HOST
PIP_TRUSTED_HOST=$("$PYTHON" -c 'import os,urllib.parse; print(urllib.parse.urlparse(os.environ["PYPI_URL"]).hostname)')
case "${DTK_VER}" in
  2604) export AICC_MAJOR_VERSION=1.0.0 ;;
  2610) export AICC_MAJOR_VERSION=2.0.0 ;;
  *) echo "Unsupported DTK ${DTK_VER}" >&2; exit 1 ;;
esac
mkdir -p "${CI_WORK_DIR}" "${WHEEL_OUTPUT}"
