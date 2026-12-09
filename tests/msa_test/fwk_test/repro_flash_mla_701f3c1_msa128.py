#!/usr/bin/env python3
"""Standalone gfx938 FlashMLA MSA128 correctness/graph-capture reproducer.

Each case runs in a fresh process so an HSA VMFault is reported by the
controller instead of taking down the whole test.  This is intentionally a
plain Python program (no pytest and no SGLang dependency).
"""

from __future__ import annotations

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1]),
                  str(_Path(__file__).resolve().parents[2])]


import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path


THIS_FILE = Path(__file__).resolve()
DEFAULT_OUTPUT = THIS_FILE.parent / "results/flash-mla-701f3c1-root-cause-20260914"


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--case",
        choices=("all", "stage1-graph", "stage3-flat", "stage3-paged"),
        default="all",
    )
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def setup():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No HIP device is visible")
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    arch = str(getattr(prop, "gcnArchName", "") or prop.name)
    if "gfx938" not in arch:
        raise RuntimeError(f"This reproducer targets gfx938, got {arch}")
    return torch, arch


def stage1_graph() -> dict:
    torch, arch = setup()
    from msa import msa128_stage1_page_max

    q = torch.zeros((16, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((128, 1, 128), device="cuda", dtype=torch.bfloat16)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            eager = msa128_stage1_page_max(q, k)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    error = None
    verified_replay_scores = []
    try:
        with torch.cuda.graph(graph, stream=stream):
            output = msa128_stage1_page_max(q, k)
        for value in (0, 1, 0):
            q.fill_(value)
            k.fill_(1)
            graph.replay()
            expected = torch.full_like(output, -float("inf"))
            expected[:, 0, :] = value * 128
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
            verified_replay_scores.append(value * 128)
        torch.cuda.synchronize()
    except Exception as exc:
        error = repr(exc)
    return {
        "case": "stage1-graph",
        "arch": arch,
        "q_shape": list(q.shape),
        "k_shape": list(k.shape),
        "eager_shape": list(eager.shape),
        "capture_succeeded": error is None,
        "capture_error": error,
        "verified_replay_scores": verified_replay_scores,
        "bug_reproduced": error is not None,
    }


def stage3(layout: str, repeats: int) -> dict:
    torch, arch = setup()
    from msa import flash_mla_sparse_fwd

    q_len, kv_len, hq, hkv, d, topk = 128, 4096, 64, 4, 128, 2048
    q = torch.zeros((q_len, hq, d), device="cuda", dtype=torch.bfloat16)
    flat_k = torch.zeros((kv_len, hkv, d), device="cuda", dtype=torch.bfloat16)
    flat_v = torch.ones_like(flat_k)
    if layout == "flat":
        k, v = flat_k, flat_v
    else:
        # Native FlashMLA paged layout.  The Python wrapper flattens it before
        # entering the same h4bt Stage3 kernel.
        k = flat_k.view(kv_len // 128, 128, hkv, d)
        v = flat_v.view(kv_len // 128, 128, hkv, d)
    indices = torch.arange(topk, device="cuda", dtype=torch.int32)
    indices = indices.view(1, 1, topk).expand(q_len, hkv, topk).contiguous()
    expected_lse = math.log(topk)

    samples = []
    masks = []
    for repeat in range(repeats):
        out, max_logits, lse = flash_mla_sparse_fwd(
            q, k, indices, sm_scale=1.0 / math.sqrt(d), d_v=d, v=v
        )
        torch.cuda.synchronize()
        finite_unit = torch.isfinite(out).all(dim=-1)
        masks.append(finite_unit.cpu())
        samples.append(
            {
                "repeat": repeat,
                "finite_output_units": int(finite_unit.sum().item()),
                "total_output_units": int(finite_unit.numel()),
                "nan_values": int(torch.isnan(out).sum().item()),
                "negative_infinite_lse": int(torch.isneginf(lse).sum().item()),
                "finite_max_logits": int(torch.isfinite(max_logits).sum().item()),
                "max_abs_output_vs_one": float(
                    torch.nan_to_num((out.float() - 1).abs(), nan=0).max().item()
                ),
                "max_abs_finite_lse": float(
                    torch.nan_to_num((lse - expected_lse).abs(), nan=0, posinf=0, neginf=0)
                    .max()
                    .item()
                ),
            }
        )
    masks_equal = all(torch.equal(masks[0], mask) for mask in masks[1:])
    correct = all(
        row["finite_output_units"] == row["total_output_units"]
        and row["negative_infinite_lse"] == 0
        and row["max_abs_output_vs_one"] == 0
        for row in samples
    )
    return {
        "case": f"stage3-{layout}",
        "arch": arch,
        "q_shape": list(q.shape),
        "kv_shape": list(k.shape),
        "indices_shape": list(indices.shape),
        "indices_min": int(indices.min().item()),
        "indices_max": int(indices.max().item()),
        "expected_output": 1.0,
        "expected_max_logits": 0.0,
        "expected_lse": expected_lse,
        "same_input_addresses_across_repeats": True,
        "finite_masks_equal_across_repeats": masks_equal,
        "samples": samples,
        "correct": correct,
        "bug_reproduced": not correct,
    }


def worker(ns: argparse.Namespace) -> None:
    if ns.case == "stage1-graph":
        result = stage1_graph()
    elif ns.case == "stage3-flat":
        result = stage3("flat", ns.repeats)
    elif ns.case == "stage3-paged":
        result = stage3("paged", ns.repeats)
    else:
        raise ValueError(ns.case)
    print(json.dumps(result, indent=2), flush=True)
    print("BUG_REPRODUCED" if result["bug_reproduced"] else "BUG_NOT_REPRODUCED")


def controller(ns: argparse.Namespace) -> None:
    cases = (
        ("stage1-graph", "stage3-flat", "stage3-paged")
        if ns.case == "all"
        else (ns.case,)
    )
    ns.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for case in cases:
        cmd = [
            sys.executable,
            str(THIS_FILE),
            "--worker",
            "--case",
            case,
            "--repeats",
            str(ns.repeats),
        ]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=180,
                check=False,
            )
            output, code = proc.stdout, proc.returncode
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or "") + "\nTIMEOUT\n"
            code = 124
        log = ns.output_dir / f"{case}.log"
        log.write_text(output, encoding="utf-8")
        print(f"\n=== {case} (exit={code}) ===\n{output}", end="")
        summary.append(
            {
                "case": case,
                "exit_code": code,
                "bug_reproduced": "BUG_REPRODUCED" in output or code != 0,
                "log": str(log),
            }
        )
    path = ns.output_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nsummary={path}")


if __name__ == "__main__":
    ns = args()
    if ns.worker:
        worker(ns)
    else:
        controller(ns)

