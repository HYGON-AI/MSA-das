#!/usr/bin/env python3
"""Standalone regression test for the gfx938 MSA128 Prefill VMFault.

No pytest dependency is used.  The controller launches each GPU case in a
disposable child because an HSA VMFault terminates the calling process.  A
driver-level crash is therefore reported as an ordinary non-zero child exit
instead of killing the controller.

Results are printed to the terminal by default. Pass --output-dir to save them.

The default shape mirrors the failed 128K-prefix serving run at its first
cache-hit chunk: Q=16384, local Q64/KV4, D=128, Top16*page128=2048 indexes and
a contiguous 189952-token KV pool.

Run both the all-valid control and the -1-padding regression case::

  HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 \
    python3 test_msa_prefill_chunked.py

Run only the bug case::

  HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 \
    python3 test_msa_prefill_chunked.py \
      --case invalid-padding
"""

from __future__ import annotations

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path


# KERNEL_NAME = (
#     "flash_fwd_mla_decode_kernel_gfx938_"
#     "msa_prefill_topk2048_fast_nopage_64_h4"
# )
KERNEL_NAME = ("msa_prefill_nopage_64_h4bt")
THIS_FILE = Path(__file__).resolve()
SKIP_EXIT_CODE = 77


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone FlashMLA MSA128 Prefill VMFault regression test"
    )
    parser.add_argument(
        "--case",
        choices=("both", "all-valid", "invalid-padding"),
        default="both",
    )
    parser.add_argument("--query-len", type=int, default=16384)
    parser.add_argument("--capacity-tokens", type=int, default=189952)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, help="save case logs and summary to this directory")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def run_gpu_case(args: argparse.Namespace) -> None:
    try:
        import torch
        from msa import flash_mla_sparse_fwd
    except Exception as exc:
        print(f"SKIP: cannot import torch/msa: {exc}", flush=True)
        raise SystemExit(SKIP_EXIT_CODE)

    if not torch.cuda.is_available():
        print("SKIP: no HIP/CUDA device is visible", flush=True)
        raise SystemExit(SKIP_EXIT_CODE)

    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    arch = str(
        getattr(props, "gcnArchName", "")
        or getattr(props, "gcn_arch_name", "")
        or props.name
    )
    if "gfx938" not in arch:
        print(f"SKIP: this regression targets gfx938, got {arch}", flush=True)
        raise SystemExit(SKIP_EXIT_CODE)

    page_size = 128
    query_heads = 64
    kv_heads = 4
    head_dim = 128
    selected_tokens = 16 * page_size
    if args.capacity_tokens % page_size:
        raise ValueError("--capacity-tokens must be divisible by 128")

    device = torch.device("cuda", 0)
    q = torch.zeros(
        (args.query_len, query_heads, head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    # Product-sized contiguous allocations reproduce the serving allocation
    # geometry.  Only physical token zero is valid, so the rest need not be
    # initialized.
    k_cache = torch.empty(
        (args.capacity_tokens, kv_heads, head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    v_cache = torch.empty_like(k_cache)
    k_cache[0].zero_()
    reference_v = torch.linspace(
        -1.0, 1.0, head_dim, device=device, dtype=torch.bfloat16
    )
    v_cache[0].copy_(reference_v.expand(kv_heads, -1))

    fill_value = 0 if args.case == "all-valid" else -1
    indices = torch.full(
        (args.query_len, kv_heads, selected_tokens),
        fill_value,
        device=device,
        dtype=torch.int32,
    )
    # all-valid: 2048 copies of token zero.
    # invalid-padding: one live token followed by 2047 ignored slots.
    # Both cases must return V[0] for every query/head.
    indices[..., 0] = 0
    torch.cuda.synchronize()

    cache_bytes = k_cache.numel() * k_cache.element_size()
    report = {
        "case": args.case,
        "arch": arch,
        "kernel": KERNEL_NAME,
        "q_shape": list(q.shape),
        "kv_shape": list(k_cache.shape),
        "indices_shape": list(indices.shape),
        "valid_indices": int((indices >= 0).sum().item()),
        "invalid_indices": int((indices < 0).sum().item()),
        "one_kv_tensor_mib": round(cache_bytes / 2**20, 3),
        "k_allocation": [
            f"0x{k_cache.data_ptr():x}",
            f"0x{k_cache.data_ptr() + cache_bytes:x}",
        ],
        "v_allocation": [
            f"0x{v_cache.data_ptr():x}",
            f"0x{v_cache.data_ptr() + cache_bytes:x}",
        ],
    }
    print(json.dumps(report, indent=2), flush=True)
    print("calling flash_mla_sparse_fwd", flush=True)

    output, lse, _ = flash_mla_sparse_fwd(
        q,
        k_cache,
        indices,
        sm_scale=1.0 / math.sqrt(head_dim),
        d_v=head_dim,
        v=v_cache,
    )
    torch.cuda.synchronize()

    sample_rows = torch.tensor(
        [0, args.query_len // 2, args.query_len - 1],
        device=device,
        dtype=torch.long,
    )
    sampled = output.index_select(0, sample_rows).float()
    expected = reference_v.float().view(1, 1, head_dim).expand_as(sampled)
    max_abs = float((sampled - expected).abs().max().item())
    finite = bool(torch.isfinite(sampled).all().item())
    lse_finite = bool(torch.isfinite(lse.index_select(0, sample_rows)).all().item())
    result = {
        "output_shape": list(output.shape),
        "lse_shape": list(lse.shape),
        "sample_finite": finite,
        "sample_lse_finite": lse_finite,
        "sample_max_abs_vs_v0": max_abs,
    }
    print(json.dumps(result, indent=2), flush=True)
    if not finite or not lse_finite or max_abs > 0.01:
        raise RuntimeError(f"kernel returned an incorrect result: {result}")
    print("CASE_RESULT=PASS", flush=True)


def run_child(
    case: str, args: argparse.Namespace
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    command = [
        sys.executable,
        str(THIS_FILE),
        "--worker",
        "--case",
        case,
        "--query-len",
        str(args.query_len),
        "--capacity-tokens",
        str(args.capacity_tokens),
    ]
    print(f"\n=== case={case} ===", flush=True)
    print("command=" + " ".join(command), flush=True)
    try:
        return subprocess.run(
            command,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        return subprocess.CompletedProcess(command, 124, output + "\nTIMEOUT\n")


def controller_main(args: argparse.Namespace) -> None:
    cases = (
        ["all-valid", "invalid-padding"] if args.case == "both" else [args.case]
    )
    output_dir = args.output_dir
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    failed = False
    skipped = False

    for case in cases:
        result = run_child(case, args)
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
        if result.returncode == 0 and "CASE_RESULT=PASS" in result.stdout:
            status = "PASS"
        elif result.returncode == SKIP_EXIT_CODE:
            status = "SKIP"
            skipped = True
        else:
            status = "FAIL"
            failed = True
        entry = {"case": case, "status": status, "returncode": result.returncode}
        if output_dir is not None:
            log_path = output_dir / f"{case}.log"
            log_path.write_text(result.stdout, encoding="utf-8")
            entry["log"] = str(log_path)
        summary.append(entry)

    summary_json = json.dumps(summary, indent=2)
    print("\n=== summary ===")
    print(summary_json)
    if output_dir is not None:
        summary_path = output_dir / "summary.json"
        summary_path.write_text(summary_json + "\n", encoding="utf-8")
        print(f"summary={summary_path}")
    if failed:
        print("RESULT=FAIL")
        raise SystemExit(1)
    if skipped:
        print("RESULT=SKIP")
        raise SystemExit(SKIP_EXIT_CODE)
    print("RESULT=PASS")


def main() -> None:
    args = parse_args()
    from msa_test_utils import msa_gfx938_available
    if not msa_gfx938_available():
        if not args.worker:
            print("RESULT=SKIP", flush=True)
        raise SystemExit(SKIP_EXIT_CODE)
    if args.worker:
        if args.case == "both":
            raise ValueError("worker requires one concrete --case")
        run_gpu_case(args)
    else:
        controller_main(args)


if __name__ == "__main__":
    main()

