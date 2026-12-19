#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ ! -f "${CI_PROJECT_DIR}/ci_test/run_performance.py" ]]; then
  echo "::notice::ci_test/run_performance.py not found; skipping performance suite."
  exit 0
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

status=0

echo "=== Running ci_test MSA performance suite ==="
if ! "$PYTHON" "${CI_PROJECT_DIR}/ci_test/run_performance.py" \
  --suite msa --output-dir "${perf_dir}"; then
  status=1
fi

echo "=== Running ci_test MSA2 performance suite ==="
if ! "$PYTHON" "${CI_PROJECT_DIR}/ci_test/run_performance.py" \
  --suite msa2 --output-dir "${perf_dir}"; then
  status=1
fi

exit "${status}"
