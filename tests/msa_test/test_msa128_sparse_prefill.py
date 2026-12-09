"""MSA 128 Stage3 prefill UT.

Only d_qk=d_v=128, h_q=64, h_kv=4, topk=2048. 64:1 is disabled.
Does not cover DSA 512/576. Existing test_flash_mla_sparse_prefill.py is left as-is.

Order: correctness first (num_runs=0), then performance (kineto + TFlops).
Includes the serving -1 padding case (one live index, rest -1) on a large KV pool.
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import math
import os
import sys
import time

import rich.console
import rich.table
import torch
from msa_test_utils import msa_gfx938_available
import kernelkit as kk

from csv_generate import _reset_csv, _append_csv, dtype_to_name
from msa_lib import TestParam
import msa_lib as lib
import msa_ref as ref

_counter = kk.Counter()

MSA_PREFILL_KERNEL_CANDIDATES = [
    "msa_prefill_nopage_64_h4bt_n32_ss",
    "msa_prefill_nopage_64_h4bt_ireg",
    "msa_prefill_nopage_64_h4bt",
    "flash_fwd_mla_decode_kernel_gfx938_msa_prefill_topk2048_fast_nopage_64_h4",
    "flash_fwd_mla_decode_kernel_gfx938_msa_prefill_topk2048_fast_nopage_64",
]


def msa128_prefill_flops_mem(p: TestParam, t):
    """BF16 MSA: FLOP = 2 * s_q * h_q * topk * (d_qk + d_v); mem counts K+V."""
    indices_valid_mask = (t.indices >= 0) & (t.indices < p.s_kv)
    num_valid_indices = int(indices_valid_mask.sum().item())
    flop = 2 * (p.s_q * p.topk) * p.h_q * (p.d_qk + p.d_v)
    mem_vol = num_valid_indices * (p.d_qk + p.d_v) * 2 + p.s_q * p.h_q * (p.d_qk + p.d_v) * 2
    return flop, mem_vol


def _pick_kernel_name(kernel_names, candidates):
    for candidate in candidates:
        if any(candidate in name for name in kernel_names):
            return candidate
    all_names = "\n  - ".join(kernel_names)
    raise ValueError(
        "No MSA prefill kernel matched.\nCandidates:\n  - "
        + "\n  - ".join(candidates)
        + f"\nAvailable:\n  - {all_names}"
    )


def _short_kernel(name: str) -> str:
    if "_h4" in name:
        return "msa_prefill_64h4"
    return "msa_prefill_64"


@torch.inference_mode()
def run_test(p: TestParam):
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()

    print("================")
    extra = f" index_padding={p.index_padding}" if p.index_padding else ""
    print(f"Running on {p}{extra}")
    torch.cuda.empty_cache()

    t = lib.generate_testcase(p)
    torch.cuda.synchronize()

    def run_prefill():
        return lib.run_flash_mla_sparse_fwd(p, t, False)

    prefill_ans_out, _, _ = run_prefill()
    torch.cuda.synchronize()

    time_us = 0.0
    tflops = 0.0
    tbps = 0.0
    kernel_short = ""
    if p.num_runs > 0:
        flop, mem_vol = msa128_prefill_flops_mem(p, t)
        bench_result = kk.bench_kineto(run_prefill, num_tests=p.num_runs)
        kernel_name = _pick_kernel_name(bench_result.get_kernel_names(), MSA_PREFILL_KERNEL_CANDIDATES)
        kernel_short = _short_kernel(kernel_name)
        prefill_ans_time = bench_result.get_kernel_time(kernel_name)
        tflops = flop / prefill_ans_time / 1e12
        tbps = mem_vol / prefill_ans_time / 1e12
        time_us = prefill_ans_time * 1e6
        print(
            f"Prefill Stage3  {kernel_short}:  {time_us:7.1f} us, "
            f"{tflops:6.1f} TFlops, {tbps:5.2f} TBps  "
            f"(64:{p.h_kv}  s_q={p.s_q} s_kv={p.s_kv} topk={p.topk})"
        )
        _append_csv({
            "s_q": p.s_q,
            "s_kv": p.s_kv,
            "topk": p.topk,
            "h_q": p.h_q,
            "h_kv": p.h_kv,
            "d_qk": p.d_qk,
            "d_v": p.d_v,
            "kernel": kernel_short,
            "time_us": time_us,
            "tflops": tflops,
            "tbps": tbps,
        })

    is_correct = True
    if p.check_correctness:
        torch.cuda.synchronize()
        _, ref_out_fp32, _, _ = ref.ref_sparse_attn_fwd(p, t)
        torch.cuda.synchronize()
        is_correct = kk.check_is_allclose(
            "out", prefill_ans_out.float(), ref_out_fp32,
            abs_tol=8e-4, rel_tol=3.01 / 128, cos_diff_tol=7e-6,
        )
    return is_correct, time_us, tflops, tbps, kernel_short


def get_gcn_arch_name() -> str:
    return torch.cuda.get_device_properties("cuda").gcnArchName.split(":")[0]


def geomean(values):
    if not values:
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


if __name__ == "__main__":
    if not msa_gfx938_available():
        raise SystemExit(0)

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    _reset_csv(f"{os.path.splitext(os.path.basename(__file__))[0]}_{dtype_to_name(dtype)}.csv")

    print("MSA 128 Stage3 prefill: same DSA interface, d=128, 64:4 only, topk=2048.")
    print("Stage3 = flash_mla_sparse_fwd: Q [s_q, 64, 128], indices [s_q, 4, 2048] (already expanded).")
    print("No bs here because DSA prefill is packed; MiniMax pages/causal/cu_seqlens belong to expand.")

    correctness_cases = [
        TestParam(s_q, s_kv, 2048, h_q=64, h_kv=4, d_qk=128, d_v=128, num_runs=0)
        for s_q in [1, 62, 213]
        for s_kv in [2048, 4096, 8192]
    ] + [
        TestParam(s_q, s_kv, 2048, h_q=64, h_kv=4, d_qk=128, d_v=128, num_runs=0)
        for s_q, s_kv in [(1024, 4096), (1024, 16384)]
    ] + [
        TestParam(4096, 8192, 2048, h_q=64, h_kv=4, d_qk=128, d_v=128, num_runs=0),
        # Framework Stage3 serving shape: Q[1024,64,128], KV[433920,4,128], indices[1024,4,2048]
        TestParam(1024, 433920, 2048, h_q=64, h_kv=4, d_qk=128, d_v=128, num_runs=0),
        # MiniMax 3.1 e2e, the stage3 after stage1 grid 8256.
        # Packed Q[4096,64,128] = 4 x q=1024. K/V[528384,4,128] = 4 x kv=132096
        # (128Ki prefix + 1024). indices[4096,4,2048]. Kernel grid [1024,4,1].
        TestParam(4096, 4 * (128 * 1024 + 1024), 2048, h_q=64, h_kv=4, d_qk=128, d_v=128, num_runs=0),
    ]
    # Framework serving: unused topk slots are -1 even when seqlen_k >= 2048.
    # all-valid: 16 pages filled. invalid-padding: one live token, rest -1 (must not VMFault / attend).
    correctness_cases += [
        TestParam(
            s_q, s_kv, 2048, h_q=64, h_kv=4, d_qk=128, d_v=128, num_runs=0,
            index_padding=pattern,
        )
        for pattern in ("all-valid", "invalid-padding")
        for s_q, s_kv in [(1, 8192), (62, 16384)]
    ]

    performance_cases = [
        TestParam(
            s_q, s_kv, 2048, h_q=64, h_kv=4, d_qk=128, d_v=128,
            check_correctness=False, num_runs=10,
        )
        for s_q in [1024, 4096]
        for s_kv in [8192, 16384, 32768, 65536]
    ] + [
        # Framework Stage3 serving shape: Q[1024,64,128], KV[433920,4,128], indices[1024,4,2048]
        TestParam(
            1024, 433920, 2048, h_q=64, h_kv=4, d_qk=128, d_v=128,
            check_correctness=False, num_runs=10,
        ),
        # MiniMax 3.1 e2e: Q[4096,64,128], K/V[528384,4,128], topk=2048.
        TestParam(
            4096, 4 * (128 * 1024 + 1024), 2048, h_q=64, h_kv=4, d_qk=128, d_v=128,
            check_correctness=False, num_runs=10,
        ),
    ]

    testcases = correctness_cases
    if not lib.is_msa128_correctness_only():
        testcases = correctness_cases + performance_cases
    is_no_cooldown = lib.is_no_cooldown()
    failed_cases = []
    results = []
    for test in testcases:
        if test != testcases[0] and test.num_runs > 0 and not is_no_cooldown:
            time.sleep(0.3)
        is_correct, time_us, tflops, tbps, kernel_short = run_test(test)
        results.append((test, is_correct, time_us, tflops, tbps, kernel_short))
        if not is_correct:
            failed_cases.append(test)

    console = rich.console.Console(width=120)
    table = rich.table.Table(show_header=True, header_style="bold cyan", title="MSA 128 Stage3 prefill TFlops")
    table.add_column("h_q:h_kv")
    table.add_column("b(packed)")
    table.add_column("s_q=total_q")
    table.add_column("s_kv")
    table.add_column("topk")
    table.add_column("kernel")
    table.add_column("TFlops")
    table.add_column("TBps")
    table.add_column("us")
    table.add_column("ok")
    for test, is_correct, time_us, tflops, tbps, kernel_short in results:
        if test.num_runs <= 0:
            continue
        table.add_row(
            f"64:{test.h_kv}",
            "1",
            str(test.s_q),
            str(test.s_kv),
            str(test.topk),
            kernel_short,
            f"{tflops:6.1f}",
            f"{tbps:5.2f}",
            f"{time_us:7.1f}",
            "" if is_correct else "X",
        )
    console.print(table)

    perf_rows = [
        (test, tflops, time_us)
        for test, _, time_us, tflops, _, _ in results
        if test.num_runs > 0 and tflops > 0.1
    ]
    if perf_rows:
        print("\nPrefill TFlops summary (64:4 only):")
        print(f"  geomean: {geomean([t for _, t, _ in perf_rows]):.1f}")
        peak = next((t for p, t, _ in perf_rows if p.s_q == 4096 and p.s_kv == 8192), 0.0)
        print(f"  max {max(t for _, t, _ in perf_rows):.1f}  s_q=4096/s_kv=8192 {peak:.1f}")
        by_skv = {}
        for p, t, _ in perf_rows:
            by_skv.setdefault(p.s_kv, []).append(t)
        for s_kv, vals in sorted(by_skv.items()):
            print(f"    s_kv={s_kv:<6d}  geomean {geomean(vals):.1f}  max {max(vals):.1f}")
        print("  FLOP = 2 * s_q * 64 * 2048 * (128+128). Occupancy knob is s_q.")

    n_correctness = sum(1 for t in testcases if t.check_correctness)
    n_passed = sum(1 for test, is_correct, *_ in results if test.check_correctness and is_correct)
    if failed_cases:
        print(f"\033[31m\033[1m{len(failed_cases)} / {len(testcases)} cases failed ({n_passed}/{n_correctness} correctness):\033[0m")
        for case in failed_cases:
            print(f"    {case}")
        sys.exit(1)
    print(f"\033[32m\033[1mAll {len(testcases)} cases passed ({n_passed}/{n_correctness} correctness)!\033[0m")
