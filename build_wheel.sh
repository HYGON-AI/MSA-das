#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"

# A stale build/lib tree could otherwise contribute old asm files to the wheel.
rm -rf -- build msa.egg-info
rm -f -- dist/msa-*.whl
"$python_bin" setup.py bdist_wheel
ls -lh dist/msa-*.whl
