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
"$python_bin" -c "import msa.cuda as c; print(c.__file__)"
