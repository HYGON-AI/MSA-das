#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"

if [[ "${FULL:-0}" == 1 ]]; then
    rm -rf -- build
else
    # PyTorch may nest the absolute source path under temp.<platform>-<abi>.
    for build_temp in build/temp.*; do
        [[ -d "$build_temp" ]] || continue
        find "$build_temp" -type f -name '*.o' \
            \( -path '*/csrc/api/*' -o -path '*/csrc/gfx93/msa/*' \) -delete
    done
fi

"$python_bin" setup.py build_ext --inplace --force
"$python_bin" - <<'PY'
import importlib
import os
targets = os.getenv("MSA_BUILD_ARCHS", "gfx938,gfx936,gfx928").replace(";", ",").split(",")
if any(x != "gfx946" for x in targets):
    print(importlib.import_module("msa.cuda").__file__)
if "gfx946" in targets:
    print(importlib.import_module("msa._msa2").__file__)
PY
