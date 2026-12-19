#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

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

status=0

if [[ -f "${CI_PROJECT_DIR}/ci_test/run_accuracy.py" ]]; then
  echo "=== Running ci_test MSA accuracy suite ==="
  if ! "$PYTHON" "${CI_PROJECT_DIR}/ci_test/run_accuracy.py" --suite msa; then
    status=1
  fi

  echo "=== Running ci_test MSA2 accuracy suite ==="
  if ! "$PYTHON" "${CI_PROJECT_DIR}/ci_test/run_accuracy.py" --suite msa2; then
    status=1
  fi
else
  log_dir="${WHEEL_OUTPUT}/logs"
  mkdir -p "${log_dir}"

  echo "=== Running MSA128 CI suite ==="
  if ! MSA128_CORRECTNESS_ONLY=1 "$PYTHON" "${CI_PROJECT_DIR}/tests/msa_test/run_msa_ci.py" \
    --junit "${log_dir}/msa_ci.xml"; then
    status=1
  fi
  if [[ -f "${log_dir}/msa_ci.xml" ]]; then
    mv -- "${log_dir}/msa_ci.xml" "${WHEEL_OUTPUT}/msa_ci.xml"
  fi

  echo "=== Running MSA2 gfx938 correctness suite ==="
  if ! PYTHONPATH="${CI_PROJECT_DIR}/tests/msa2_test/938${PYTHONPATH:+:${PYTHONPATH}}" \
    "$PYTHON" -m pytest -v --tb=short "${CI_PROJECT_DIR}/tests/msa2_test/938" \
    --junitxml="${WHEEL_OUTPUT}/msa2_938.xml"; then
    status=1
  fi
fi

exit "${status}"
