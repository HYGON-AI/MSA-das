#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

runner="${CI_PROJECT_DIR}/ci_test/run_performance.py"
if [[ ! -f "${runner}" ]]; then
  echo "ERROR: Missing CI performance entrypoint: ${runner}" >&2
  exit 1
fi

shopt -s nullglob
wheels=("${WHEEL_OUTPUT}"/*.whl)
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "Expected exactly one wheel in ${WHEEL_OUTPUT}, found ${#wheels[@]}" >&2
  exit 1
fi

"$PYTHON" -m pip install --no-deps --force-reinstall "${wheels[0]}"

# Run from CI_WORK_DIR so the unbuilt repository msa/ tree cannot shadow the installed wheel.
cd "${CI_WORK_DIR}" || exit 1
"$PYTHON" - <<'PY'
import os
from pathlib import Path
import msa
import msa.cuda as native

repo_root = Path(os.environ["CI_PROJECT_DIR"]).resolve()
pkg_path = Path(msa.__file__).resolve()
ext_path = Path(native.__file__).resolve()
print("Installed msa package:", pkg_path)
print("Installed native extension:", ext_path)
if repo_root in pkg_path.parents:
    raise SystemExit(f"Imported unbuilt source package {pkg_path} instead of installed wheel")
PY

perf_dir="${WHEEL_OUTPUT}/perf"
mkdir -p "${perf_dir}"

# Dynamically discover and execute all suites registered in ci_test/run_performance.py.
echo "=== Planned ci_test performance suites ==="
"$PYTHON" "${runner}" --list | tee "${perf_dir}/performance_plan.txt"

echo "=== Running ci_test performance suites ==="
"$PYTHON" "${runner}" --output-dir "${perf_dir}" 2>&1 | tee "${perf_dir}/performance.log"
