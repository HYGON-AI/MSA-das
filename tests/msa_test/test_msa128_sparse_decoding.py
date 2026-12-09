"""MSA 128 Stage3 decode UT.

Only d_qk=d_v=128, h_q=64, h_kv=4, topk=2048. 64:1 is disabled.
Does not cover DSA 512/576. Existing test_flash_mla_sparse_decoding.py is left as-is.

No FLASH_MLA_DECODE_BF16 needed: d=128 already takes the BF16 KV path.
Order: correctness first (num_runs=0), then performance (kineto + TFlops).
Includes the serving -1 padding case (one live index, rest -1) on a large KV pool.
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import dataclasses
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import rich.console
import rich.table
import torch
from msa_test_utils import msa_gfx938_available
import kernelkit as kk

from csv_generate import _reset_csv, _append_csv, dtype_to_name
import msa
import msa_lib as lib
from msa_lib import TestParam
from msa_lib import RawTestParamForDecode as RawTestParam
import msa_ref as ref

_counter = kk.Counter()

MSA_DECODE_KERNEL_CANDIDATES = [
    "flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64_h4_splitkv",
    "flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64_h4",
    "flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64",
]
MSA_COMBINE_KERNEL = "flash_fwd_mla_combine_kernel"


@dataclasses.dataclass
class Result:
    is_correct: bool
    compute_memory_ratio: float
    time_usage_per_us: float
    splitkv_time_usage_us: float
    combine_time_usage_us: float
    achieved_tflops: float
    achieved_gBps: float
    kernel_short: str = ""


def msa128_decode_flops_mem(p: TestParam, t):
    """BF16 MSA: FLOP = 2 * b * s_q * h_q * topk * (d_qk + d_v)."""
    assert p.decode
    b = p.decode.b
    indices = t.kv_scope.indices_in_kvcache
    topk = indices.shape[-1]
    num_attended = b * p.s_q * topk
    flop = 2 * p.h_q * num_attended * (p.d_qk + p.d_v)
    if indices.dim() == 4:
        num_retrieved = 0
        for h in range(indices.shape[2]):
            num_retrieved += int(indices[:, :, h, :].unique().numel())
    else:
        num_retrieved = int(indices.unique().numel())
    elem = 2
    mem_vol = (
        elem * b * p.s_q * p.h_q * p.d_qk
        + num_retrieved * elem * (p.d_qk + p.d_v)
        + elem * b * p.s_q * p.h_q * p.d_v
    )
    return flop, mem_vol


def _pick_kernel_name(kernel_names, candidates, required=True):
    for candidate in candidates:
        if any(candidate in name for name in kernel_names):
            return candidate
    if not required:
        return None
    all_names = "\n  - ".join(kernel_names)
    raise ValueError(
        "No MSA decode kernel matched.\nCandidates:\n  - "
        + "\n  - ".join(candidates)
        + f"\nAvailable:\n  - {all_names}"
    )


def _short_kernel(name: Optional[str]) -> str:
    if not name:
        return ""
    if "splitkv" in name:
        return "msa_decode_64h4_splitkv"
    if "_h4" in name:
        return "msa_decode_64h4"
    return "msa_decode_64"


def gen_testcase() -> List[RawTestParam]:
    correctness_cases = [
        RawTestParam(
            b, 64, s_q, 4, s_k, False, 2048,
            enable_attn_sink=False,
            block_size=block_size,
            d_qk=128,
            d_v=128,
            check_correctness=True,
            num_runs=0,
        )
        for b in [1, 4]
        for s_q in [1, 2]
        for s_k in [2048, 4096]
        for block_size in [128]
    ] + [
        RawTestParam(
            1, 64, 1, 4, 2048, False, 2048,
            enable_attn_sink=False,
            block_size=64,
            d_qk=128,
            d_v=128,
            check_correctness=True,
            num_runs=0,
        )
    ]
    # Framework serving: unused topk slots are -1 even when seqlen_k >= 2048.
    correctness_cases += [
        RawTestParam(
            b, 64, s_q, 4, s_k, False, 2048,
            enable_attn_sink=False,
            block_size=128,
            d_qk=128,
            d_v=128,
            check_correctness=True,
            num_runs=0,
            index_padding=pattern,
        )
        for pattern in ("all-valid", "invalid-padding")
        for b, s_q, s_k in [(1, 1, 8192), (4, 1, 16384)]
    ]

    performance_cases = [
        RawTestParam(
            b, 64, s_q, 4, s_k, False, 2048,
            enable_attn_sink=False,
            block_size=128,
            d_qk=128,
            d_v=128,
            check_correctness=False,
            num_runs=10,
        )
        for b in [1, 4, 8, 16]
        for s_q in [1, 8]
        for s_k in [2048, 32768, 147456]
    ]
    if lib.is_msa128_correctness_only():
        return correctness_cases
    return correctness_cases + performance_cases


@torch.inference_mode()
def test_flash_mla(p: TestParam) -> Result:
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()
    assert p.decode
    assert lib.is_msa128_decode_param(p)

    print("================")
    print(f"Running on {p}")
    torch.cuda.empty_cache()

    t = lib.generate_testcase_for_decode(p)
    tile_scheduler_metadata, _ = msa.get_mla_metadata()

    def run_decode():
        return lib.run_flash_mla_decode(p, t, tile_scheduler_metadata, None)

    if p.check_correctness:
        torch.cuda.synchronize()
        out_ans, _ = run_decode()
        torch.cuda.synchronize()

    performance_result = Result(True, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "")
    if p.num_runs > 0:
        result = kk.bench_kineto(run_decode, p.num_runs)
        kernel_names = result.get_kernel_names()
        active_main = _pick_kernel_name(kernel_names, MSA_DECODE_KERNEL_CANDIDATES)
        combine_name = _pick_kernel_name(kernel_names, [MSA_COMBINE_KERNEL], required=False)
        kernel_short = _short_kernel(active_main)

        main_us = result.get_kernel_time(active_main) * 1e6
        combine_us = result.get_kernel_time(combine_name) * 1e6 if combine_name else 0.0
        if kk.is_using_profiling_tools():
            e2e_us = 1e6
        elif combine_name:
            e2e_us = result.get_e2e_time(active_main, combine_name) * 1e6
        else:
            e2e_us = main_us

        flop, mem_vol = msa128_decode_flops_mem(p, t)
        e2e_s = e2e_us / 1e6
        cm_ratio = flop / mem_vol if mem_vol else 0.0
        tflops = flop / e2e_s / 1e12
        gbps = mem_vol / e2e_s / 1e9
        print(f"Decode Stage3  {kernel_short}")
        print(f"  Compute/Memory: {cm_ratio:.2f}")
        print(f"  Time (e2e): {e2e_us:.1f} us")
        print(f"  Decode kernel: {main_us:.1f} us")
        if combine_name:
            print(f"  Combine: {combine_us:.1f} us")
        print(
            f"  TFlops: {tflops:.1f}   GB/s: {gbps:.0f}   "
            f"(64:{p.h_kv}  b={p.decode.b} s_q={p.s_q} s_k={p.s_kv} topk={p.topk})"
        )
        performance_result = Result(
            True, cm_ratio, e2e_us, main_us, combine_us, tflops, gbps, kernel_short,
        )

    is_correct = True
    if p.check_correctness:
        torch.cuda.synchronize()
        with torch.profiler.record_function("reference_flash_mla"):
            out_ref, _ = ref.ref_sparse_attn_decode(p, t)
        is_correct = kk.check_is_allclose(
            "out", out_ans, out_ref, abs_tol=1e-3, rel_tol=2.01 / 128, cos_diff_tol=6e-6,
        )

    performance_result.is_correct = is_correct
    return performance_result


def get_gcn_arch_name() -> str:
    return torch.cuda.get_device_properties("cuda").gcnArchName.split(":")[0]


def geomean(values):
    if not values:
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def main():
    if not msa_gfx938_available():
        raise SystemExit(0)

    dtype = torch.bfloat16
    device = torch.device("cuda:0")
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(32)
    _reset_csv(f"{os.path.splitext(os.path.basename(__file__))[0]}_{dtype_to_name(dtype)}.csv")

    print("MSA 128 Stage3 decode: d=128, 64:4 only, topk=2048. Correctness then TFlops.")
    print("FLASH_MLA_DECODE_BF16 is not required (d=128 already uses BF16 KV).")

    raw_testcases = gen_testcase()
    testcases = [t.to_test_param() for t in raw_testcases]
    print(f"{kk.colors['CYAN_BG']}{len(testcases)} testcases to run{kk.colors['CLEAR']}")

    is_no_cooldown = lib.is_no_cooldown()
    num_testcases_len = len(str(len(testcases)))
    failed_cases = []
    results: List[Tuple[TestParam, Result]] = []
    for testcase_idx, testcase in enumerate(testcases):
        if testcase != testcases[0] and testcase.num_runs > 0 and not is_no_cooldown:
            time.sleep(0.3)
        print(f"[{testcase_idx + 1:{num_testcases_len}d}/{len(testcases)}, {testcase_idx / len(testcases) * 100:3.0f}%]  ", end="")
        result = test_flash_mla(testcase)
        results.append((testcase, result))

        if testcase.num_runs > 0:
            _append_csv({
                "b": testcase.decode.b,
                "s_q": testcase.s_q,
                "s_kv": testcase.s_kv,
                "topk": testcase.topk,
                "h_q": testcase.h_q,
                "h_kv": testcase.h_kv,
                "d_qk": testcase.d_qk,
                "d_v": testcase.d_v,
                "block_size": testcase.decode.block_size,
                "kernel": result.kernel_short,
                "compute_memory_ratio": result.compute_memory_ratio,
                "time_us": result.time_usage_per_us,
                "splitkv_time_us": result.splitkv_time_usage_us,
                "combine_time_us": result.combine_time_usage_us,
                "tflops": result.achieved_tflops,
                "gbps": result.achieved_gBps,
            })

        if not result.is_correct:
            failed_cases.append(testcase)
            sys.exit(1)

    console = rich.console.Console(width=140)
    table = rich.table.Table(show_header=True, header_style="bold cyan", title="MSA 128 Stage3 decode TFlops")
    table.add_column("h_q:h_kv")
    table.add_column("Bsz")
    table.add_column("s_q")
    table.add_column("s_k")
    table.add_column("kernel")
    table.add_column("C/M")
    table.add_column("TFlops")
    table.add_column("GB/s")
    table.add_column("e2e us")
    table.add_column("dec us")
    table.add_column("cmb us")
    table.add_column("ok")

    for testcase, result in results:
        if testcase.num_runs <= 0:
            continue
        table.add_row(
            f"64:{testcase.h_kv}",
            str(testcase.decode.b),
            str(testcase.s_q),
            str(testcase.s_kv),
            result.kernel_short,
            f"{result.compute_memory_ratio:5.1f}",
            f"{result.achieved_tflops:6.1f}",
            f"{result.achieved_gBps:6.0f}",
            f"{result.time_usage_per_us:7.1f}",
            f"{result.splitkv_time_usage_us:7.1f}",
            f"{result.combine_time_usage_us:6.1f}",
            "" if result.is_correct else "X",
        )
    console.print(table)

    num_correct_testcases = [result.is_correct for t, result in results if t.check_correctness].count(True)
    num_correctness_cases = sum(1 for t in testcases if t.check_correctness)
    if num_correct_testcases == num_correctness_cases:
        print(f"{kk.colors['GREEN_BG']}{num_correct_testcases}/{num_correctness_cases} correctness cases passed{kk.colors['CLEAR']}")
    else:
        print(f"{kk.colors['RED_BG']}{num_correct_testcases}/{num_correctness_cases} correctness cases passed{kk.colors['CLEAR']}")
        for t in failed_cases:
            print(f"\t{t},")

    perf_rows = [
        (testcase, result)
        for testcase, result in results
        if result.achieved_tflops > 0.1
    ]
    if perf_rows:
        print("\nDecode TFlops summary (64:4 only; b=1/4 are launch-bound):")
        print(f"  geomean: {geomean([r.achieved_tflops for _, r in perf_rows]):.1f}")
        print(f"  max {max(r.achieved_tflops for _, r in perf_rows):.1f}")
        by_b: Dict[int, List[float]] = {}
        by_b_us: Dict[int, List[float]] = {}
        for p, r in perf_rows:
            by_b.setdefault(p.decode.b, []).append(r.achieved_tflops)
            by_b_us.setdefault(p.decode.b, []).append(r.time_usage_per_us)
        for b, vals in sorted(by_b.items()):
            us = by_b_us[b]
            print(f"    b={b:<4d}  geomean {geomean(vals):.1f}  max {max(vals):.1f}  "
                  f"e2e {min(us):.0f}-{max(us):.0f} us")
        print("  FLOP = 2 * b * s_q * 64 * 2048 * (128+128). 64:4 may be splitkv at b<CU.")


if __name__ == "__main__":
    main()
