"""MSA 128 Stage1 page-max: latency / TFlops (not the correctness UT).

Modes:

  full   Hq=64 Hkv=4   same Q/K Stage3 uses → FLOP ≈ 2× Stage3 (packed s_kv=8192)
  proxy  Hq=4  Hkv=1   official hybrid scorer
  --fw   MiniMax 3.1 e2e: 4 x q=1024, kv=128Ki+16Ki, paged K[4608,1,128,128]

Stage3 FLOP reference (64:4, topk=2048, QK+PV):
  2 * s_q * 64 * 2048 * 256

Examples:
  python3 tests/msa_test/test_msa128_stage1_prefill_bf16_bench.py --fw
  python3 tests/msa_test/test_msa128_stage1_prefill_bf16_bench.py --mode proxy --s_q 1024 --pages 3390
  python3 tests/msa_test/test_msa128_stage1_perf.py --one-launch --fw
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import argparse
import sys

import torch
from csv_generate import _append_csv, _reset_csv
from msa_test_utils import msa_gfx938_available
import kernelkit as kk

import msa

from test_msa128_stage1_prefill_bf16_acc import check_maxscore, ref_tile_max_score


STAGE1_KERNEL = "msa128_stage1_page_max"
HEAD_DIM = 128
PAGE_SIZE = 128
STAGE3_HQ = 64
STAGE3_TOPK = 2048
STAGE3_DV = 128

# MiniMax 3.1 e2e chunk (trace msa128_stage1_page_max_v6 grid 9216):
# 4 requests, q=1024 each, kv = prefix 128Ki + new 16Ki, paged proxy 4:1.
FW_BATCH = 4
FW_Q_PER_REQ = 1024
FW_KV_PER_REQ = 128 * 1024 + 16 * 1024  # 147456
FW_PAGES_PER_REQ = FW_KV_PER_REQ // PAGE_SIZE  # 1152
FW_S_Q = FW_BATCH * FW_Q_PER_REQ  # 4096
FW_PAGES = FW_BATCH * FW_PAGES_PER_REQ  # 4608
FW_H_Q = 4
FW_H_KV = 1

DEFAULT_SHAPES = (
    (1024, 8192),
    (4096, 8192),
    (4096, 16384),
    (1024, 433920),  # Framework baseline: 3390 pages
)

MODES = {
    "full": (64, 4),
    "proxy": (4, 1),
}

# Map s_kv to pages for framework case
def get_pages_for_shape(s_kv):
    if s_kv == 433920:  # Framework case
        return 3390
    return None  # Contiguous K


def get_gcn_arch_name() -> str:
    return torch.cuda.get_device_properties("cuda").gcnArchName.split(":")[0]


def parse_args():
    p = argparse.ArgumentParser(description="MSA 128 Stage1 page-max performance")
    p.add_argument("--s_q", type=int, default=None, help="single-request Q length")
    p.add_argument("--s_kv", type=int, default=None, help="visible KV tokens (default pages*128 if paged)")
    p.add_argument("--pages", type=int, default=None, help="paged K pages; implies 4D K[pages,Hkv,128,128]")
    p.add_argument(
        "--fw",
        action="store_true",
        help="MiniMax 3.1 e2e: 4 x q=1024 kv=147456, paged K[4608,1,128,128] proxy",
    )
    p.add_argument(
        "--mode",
        choices=("full", "proxy", "both"),
        default="both",
        help="full=64:4 true Q/K; proxy=4:1 hybrid scorer; both=run each",
    )
    p.add_argument("--num-runs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--one-launch",
        action="store_true",
        help="one API call, no timing (for xprof)",
    )
    p.add_argument("--check", action="store_true", help="also compare vs torch page-max")
    return p.parse_args()


def stage1_flop(s_q: int, s_kv: int, h_q: int) -> int:
    return 2 * s_q * h_q * s_kv * HEAD_DIM


def stage3_flop(s_q: int) -> int:
    return 2 * s_q * STAGE3_HQ * STAGE3_TOPK * (HEAD_DIM + STAGE3_DV)


def stage1_mem_bytes(total_q: int, total_k: int, h_q: int, h_kv: int, max_k_tiles: int, pages: int | None) -> int:
    q_b = total_q * h_q * HEAD_DIM * 2
    k_rows = pages * PAGE_SIZE if pages is not None else total_k
    k_b = k_rows * h_kv * HEAD_DIM * 2
    out_b = h_q * max_k_tiles * total_q * 4
    return q_b + k_b + out_b


def k_packed_from_paged(k_paged: torch.Tensor) -> torch.Tensor:
    # [pages, Hkv, 128, 128] -> [pages*128, Hkv, 128]
    pages, h_kv, page, d = k_paged.shape
    return k_paged.permute(0, 2, 1, 3).reshape(pages * page, h_kv, d).contiguous()


def make_inputs(s_q: int, s_kv: int, h_q: int, h_kv: int, seed: int, pages: int | None, batch: int = 1):
    """s_q / s_kv are per request. pages is the physical page pool (all requests)."""
    torch.manual_seed(seed)
    q = torch.randn(batch * s_q, h_q, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    qo = torch.full((batch,), s_q, dtype=torch.int32)
    kv = torch.full((batch,), s_kv, dtype=torch.int32)
    if pages is None:
        k = torch.randn(batch * s_kv, h_kv, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        return q, k, qo, kv, None
    k = torch.randn(pages, h_kv, PAGE_SIZE, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    n_idx = batch * ((s_kv + PAGE_SIZE - 1) // PAGE_SIZE)
    kv_indices = torch.arange(n_idx, device="cuda", dtype=torch.int32)
    return q, k, qo, kv, kv_indices


def reference_k(k, pages, s_kv, batch):
    """Identity page table, requests packed in order. Drops per-request page tail."""
    if pages is None:
        return k
    packed = k_packed_from_paged(k)
    if batch == 1:
        return packed[:s_kv]
    pages_per = (s_kv + PAGE_SIZE - 1) // PAGE_SIZE
    return torch.cat(
        [packed[b * pages_per * PAGE_SIZE : b * pages_per * PAGE_SIZE + s_kv] for b in range(batch)],
        dim=0,
    )


def run_stage1(q, k, qo, kv, kv_indices):
    return msa.msa128_stage1_page_max(
        q, k, qo, kv, causal=True, kv_indices=kv_indices, is_prefill=True,
    )


def pick_stage1_kernel_s(bench) -> float:
    names = [n for n in bench.get_kernel_names() if STAGE1_KERNEL in n]
    if not names:
        all_names = "\n  - ".join(bench.get_kernel_names())
        raise ValueError(
            f"No Stage1 kernel matched {STAGE1_KERNEL!r}.\nAvailable:\n  - {all_names}"
        )
    return bench.get_kernel_times(
        [STAGE1_KERNEL],
        allow_multiple_match=True,
    )[0]


def _layout_tag(pages: int | None) -> str:
    return f"paged:{pages}" if pages is not None else "packed"


def one_launch(s_q: int, s_kv: int, h_q: int, h_kv: int, seed: int, check: bool, pages: int | None, batch: int = 1):
    q, k, qo, kv, kv_indices = make_inputs(s_q, s_kv, h_q, h_kv, seed, pages, batch)
    torch.cuda.synchronize()
    ms = run_stage1(q, k, qo, kv, kv_indices)
    torch.cuda.synchronize()
    print(
        f"done  Stage1 {h_q}:{h_kv}  batch={batch} q/req={s_q} kv/req={s_kv}  {_layout_tag(pages)}  "
        f"Q={tuple(q.shape)} K={tuple(k.shape)}  max_score={tuple(ms.shape)}"
    )
    if check:
        ref = ref_tile_max_score(q, reference_k(k, pages, s_kv, batch), qo, kv, h_kv, ms.shape[1], causal=True)
        if not check_maxscore(f"one-launch {h_q}:{h_kv} b={batch} q={s_q} k={s_kv}", ms, ref):
            raise SystemExit(1)
        print("correctness PASS")


def bench_case(s_q: int, s_kv: int, h_q: int, h_kv: int, seed: int, num_runs: int, check: bool, pages: int | None, batch: int = 1):
    q, k, qo, kv, kv_indices = make_inputs(s_q, s_kv, h_q, h_kv, seed, pages, batch)
    torch.cuda.synchronize()
    ms = run_stage1(q, k, qo, kv, kv_indices)
    torch.cuda.synchronize()

    def _fn():
        return run_stage1(q, k, qo, kv, kv_indices)

    e2e_s = kk.bench_by_cuda_events(_fn, num_warmups_each=2, num_runs_each=num_runs)
    bench = kk.bench_kineto(_fn, num_tests=num_runs)
    kernel_s = pick_stage1_kernel_s(bench)

    total_q = batch * s_q
    flop = stage1_flop(total_q, s_kv, h_q)
    flop3 = stage3_flop(total_q)
    mem = stage1_mem_bytes(total_q, batch * s_kv, h_q, h_kv, int(ms.shape[1]), pages)
    kernel_us = kernel_s * 1e6
    e2e_us = e2e_s * 1e6
    tflops = flop / kernel_s / 1e12
    tbps = mem / kernel_s / 1e12
    ratio = flop / flop3

    ok = True
    if check:
        ref = ref_tile_max_score(
            q, reference_k(k, pages, s_kv, batch), qo, kv, h_kv, ms.shape[1], causal=True)
        ok = check_maxscore(f"{h_q}:{h_kv} b={batch} q={s_q} k={s_kv} {_layout_tag(pages)}", ms, ref)

    return {
        "h_q": h_q,
        "h_kv": h_kv,
        "batch": batch,
        "s_q": total_q,
        "s_kv": s_kv,
        "pages": pages,
        "k_shape": tuple(k.shape),
        "kernel_us": kernel_us,
        "e2e_us": e2e_us,
        "tflops": tflops,
        "tbps": tbps,
        "flop_vs_s3": ratio,
        "ok": ok,
    }


def print_table(rows):
    print()
    print(
        f"{'mode':<7} {'Hq:Hkv':<8} {'b':>3} {'s_q':>6} {'s_kv':>8} {'layout':<12} "
        f"{'kernel us':>10} {'e2e us':>10} {'TFlops':>8} {'TBps':>6} "
        f"{'FLOP/S3':>8} {'ok':>4}"
    )
    print("-" * 108)
    for r in rows:
        mode = "full" if r["h_q"] == 64 else "proxy"
        ok = "" if r["ok"] else "X"
        print(
            f"{mode:<7} {r['h_q']}:{r['h_kv']:<6} {r['batch']:3d} {r['s_q']:6d} {r['s_kv']:8d} "
            f"{_layout_tag(r['pages']):<12} "
            f"{r['kernel_us']:10.1f} {r['e2e_us']:10.1f} {r['tflops']:8.1f} "
            f"{r['tbps']:6.2f} {r['flop_vs_s3']:8.3f} {ok:>4}"
        )
    print()
    print("FLOP Stage1 = 2 * total_q * Hq * kv_per_req * 128  (full-KV QK; causal is slightly less).")
    print("FLOP Stage3 = 2 * s_q * 64 * 2048 * 256  (QK+PV, topk=2048).")
    print("kernel us = kineto sum of msa128_stage1_page_max*; e2e includes host ke / contiguous.")


def resolve_cases(args):
    if args.fw:
        if args.s_q is not None or args.s_kv is not None or args.pages is not None:
            print("--fw already sets the MiniMax e2e shape; do not pass --s_q/--s_kv/--pages", file=sys.stderr)
            raise SystemExit(2)
        if args.mode not in ("proxy", "both"):
            print("--fw is proxy-only (Hq=4,Hkv=1); ignoring --mode full", file=sys.stderr)
        return [(FW_Q_PER_REQ, FW_KV_PER_REQ, FW_H_Q, FW_H_KV, FW_PAGES, FW_BATCH)]

    if (args.s_q is None) ^ (args.s_kv is None and args.pages is None):
        print("pass --s_q with --s_kv and/or --pages, or neither for the packed sweep, or --fw", file=sys.stderr)
        raise SystemExit(2)

    pages = args.pages
    if args.s_q is None:
        modes = ("full", "proxy") if args.mode == "both" else (args.mode,)
        cases = []
        for s_q, s_kv in DEFAULT_SHAPES:
            for mode in modes:
                h_q, h_kv = MODES[mode]
                pages_for_case = get_pages_for_shape(s_kv)
                cases.append((s_q, s_kv, h_q, h_kv, pages_for_case, 1))
        if "proxy" in modes:
            cases.append((FW_Q_PER_REQ, FW_KV_PER_REQ, FW_H_Q, FW_H_KV, FW_PAGES, FW_BATCH))
        return cases

    if pages is not None:
        s_kv = args.s_kv if args.s_kv is not None else pages * PAGE_SIZE
        n_idx = (s_kv + PAGE_SIZE - 1) // PAGE_SIZE
        if n_idx > pages:
            print(f"s_kv={s_kv} needs {n_idx} pages, K only has {pages}", file=sys.stderr)
            raise SystemExit(2)
    else:
        s_kv = args.s_kv

    modes = ("full", "proxy") if args.mode == "both" else (args.mode,)
    return [(args.s_q, s_kv, *MODES[mode], pages, 1) for mode in modes]


def main():
    args = parse_args()
    if not msa_gfx938_available():
        raise SystemExit(0)

    cases = resolve_cases(args)
    if not args.one_launch:
        _reset_csv(_Path(__file__).resolve().with_suffix(".csv"))

    device = torch.device("cuda:0")
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    print("MSA 128 Stage1 page-max performance")
    print(
        f"  cases={len(cases)}  runs={0 if args.one_launch else args.num_runs}  "
        f"{'one-launch' if args.one_launch else 'kineto+events'}"
        f"{'  [fw proxy paged]' if args.fw else ''}"
    )
    for s_q, s_kv, h_q, h_kv, pages, batch in cases:
        print(f"    {h_q}:{h_kv}  batch={batch} q/req={s_q} kv/req={s_kv}  {_layout_tag(pages)}")

    rows = []
    all_ok = True
    for s_q, s_kv, h_q, h_kv, pages, batch in cases:
        torch.cuda.empty_cache()
        mode = "full" if h_q == 64 else "proxy"
        if args.one_launch:
            one_launch(s_q, s_kv, h_q, h_kv, args.seed, args.check, pages, batch)
            continue
        row = bench_case(
            s_q, s_kv, h_q, h_kv, args.seed, args.num_runs, args.check, pages, batch,
        )
        rows.append(row)
        _append_csv({
            "dtype": "bf16",
            "s_q_per_request": s_q,
            **row,
            "time_ms": row["kernel_us"] / 1000,
            "gbps": row["tbps"] * 1000,
        })
        all_ok = all_ok and row["ok"]
        print(
            f"  {mode:5} {h_q}:{h_kv}  batch={batch} q/req={s_q} kv/req={s_kv}  {_layout_tag(pages)}  "
            f"K={row['k_shape']}  kernel={row['kernel_us']:.1f} us  e2e={row['e2e_us']:.1f} us  "
            f"{row['tflops']:.1f} TFlops  FLOP/S3={row['flop_vs_s3']:.3f}"
        )

    if rows:
        print_table(rows)
        fw = next(
            (r for r in rows if r["pages"] == FW_PAGES and r["batch"] == FW_BATCH and r["h_q"] == FW_H_Q),
            None,
        )
        if fw:
            print(
                f"fw e2e  4 x q={FW_Q_PER_REQ} kv={FW_KV_PER_REQ}  "
                f"Q[{FW_S_Q},4,128] K[{FW_PAGES},1,128,128]  "
                f"kernel={fw['kernel_us']:.1f} us  e2e={fw['e2e_us']:.1f} us  "
                f"FLOP/S3={fw['flop_vs_s3']:.3f}"
            )

        peak = next(
            (r for r in rows if r["s_q"] == 4096 and r["s_kv"] == 8192 and r["h_q"] == 64),
            None,
        )
        proxy = next(
            (r for r in rows if r["s_q"] == 4096 and r["s_kv"] == 8192 and r["h_q"] == 4 and r["pages"] is None),
            None,
        )
        if peak and proxy:
            print(
                f"s_q=4096/s_kv=8192  full {peak['kernel_us']:.1f} us  "
                f"proxy {proxy['kernel_us']:.1f} us  "
                f"wall proxy/full={proxy['kernel_us'] / peak['kernel_us']:.3f}  "
                f"(FLOP proxy/full={stage1_flop(4096, 8192, 4) / stage1_flop(4096, 8192, 64):.3f})"
            )

    if args.check and not all_ok:
        print("correctness FAILED")
        raise SystemExit(1)
    if args.check and not args.one_launch:
        print("correctness PASS")


if __name__ == "__main__":
    main()
