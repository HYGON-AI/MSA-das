#!/usr/bin/env bash
# One application dispatch. xprof may replay it to collect the requested counters.
# HIP_VISIBLE_DEVICES=6 ./run_stage1_perf_xprof.sh prefill 1 1024 9216
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    echo "Usage: $0 [prefill|decode|compress|kernel_name] [B] [S_Q] [S_K] [128|512]"
    echo "Defaults: prefill 1 1024 9216, decode 4 1 8192, compress 1 2048 2048"
    echo "Scale group size defaults to 128. Pass 512 for one scale per block."
    echo "For compress, S_Q is the number of new K tokens per request."
}

case "${1:-prefill}" in
    prefill|stage1_prefill_fp8_gfx938)   phase=prefill; shape=(1 1024 9216) ;;
    decode|stage1_decode_fp8_gfx938)     phase=decode;   shape=(4 1 8192) ;;
    compress|stage1_compress_fp8_gfx938) phase=compress; shape=(1 2048 2048) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
batch=${2:-${shape[0]}}
sq=${3:-${shape[1]}}
sk=${4:-${shape[2]}}
scale_dim=${5:-128}
if (( $# > 5 )) || [[ $scale_dim != 128 && $scale_dim != 512 ]]; then
    usage >&2
    exit 2
fi
for size in "$batch" "$sq" "$sk"; do
    if [[ ! $size =~ ^[1-9][0-9]*$ ]]; then
        usage >&2
        exit 2
    fi
done

xprof=${XPROF_BIN:-xprof}
if [[ -z ${XPROF_BIN:-} ]] && ! command -v xprof >/dev/null; then
    xprof=/opt/rocm-6.3.3/bin/xprof
    if [[ ! -x $xprof && -x .cache/xprof/bin/xprof ]]; then
        xprof=.cache/xprof/bin/xprof
        export LD_LIBRARY_PATH="$PWD/.cache/xprof/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi
if ! command -v "$xprof" >/dev/null; then
    echo "Set XPROF_BIN to the xprof executable." >&2
    exit 1
fi

kernel="stage1_${phase}_fp8_gfx938"
label="msa2_${kernel}_b${batch}_q${sq}_kv${sk}"
if [[ $phase == prefill ]]; then
    label+="_cta${MSA2_PREFILL_CTAS_PER_CU:-auto}"
elif [[ $phase == compress ]]; then
    label="msa2_${kernel}_b${batch}_new${sq}_kv${sk}"
fi
label+="_d${scale_dim}"
out=${XPROF_OUT_DIR:-out/stage1}
mkdir -p -- "$out"
# Isolate the profiler's PID-named file from concurrent and earlier captures.
run_dir=$(mktemp -d "$out/.capture.XXXXXX")
trap 'rmdir -- "$run_dir" 2>/dev/null || true' EXIT
echo "Profiling $kernel D$scale_dim B=$batch Q=$sq KV=$sk"
"$xprof" --sections speed_of_light,memory_workload,memory_chart,occupancy,instruction_statistics,compute_workload,wave_state,cache_counter,umc_statistics,utcl2_statistics \
    --output-dir "$run_dir" --enable-sqtt --target-se 1 --target-cu 1 \
    --kernels "$kernel" \
    python tests/msa2_test/938/profile_msa2_stage1_fp8.py --phase "$phase" --b "$batch" --s_q "$sq" --s_k "$sk" --scale-dim "$scale_dim"

shopt -s nullglob
reports=("$run_dir"/*.perf)
if (( ${#reports[@]} != 1 )) || [[ ! -s ${reports[0]} ]]; then
    echo "Expected one nonempty .perf for $kernel in $run_dir, found ${#reports[@]}." >&2
    exit 1
fi
report="$out/${label}_$(date +%Y%m%d_%H%M%S)_${run_dir##*.}.perf"
mv -- "${reports[0]}" "$report"
echo "Saved $report"
