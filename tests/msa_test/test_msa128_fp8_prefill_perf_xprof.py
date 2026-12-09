"""MSA128 FP8 prefill: one launch, no timing. For xprof.

Example:
  python3 tests/msa_test/test_msa128_fp8_prefill_perf_xprof.py
  xprof --kernels msa_prefill_nopage_64_h4bt_n32_fp8_v2 python3 tests/msa_test/test_msa128_fp8_prefill_perf_xprof.py
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import argparse
import sys

import torch
from msa_test_utils import msa_gfx938_available

from test_msa128_fp8_prefill import D, FP8, H_KV, H_Q, PREFILL_KERNEL, TOPK, prefix_indices


def parse_args():
    p = argparse.ArgumentParser(description="MSA128 FP8 prefill one launch")
    p.add_argument("--s_q", type=int, default=4096)
    # MiniMax 3.1 e2e: 4 x (q=1024, kv=128Ki+1024) packed. Grid [1024, 4, 1].
    p.add_argument("--s_kv", type=int, default=4 * (128 * 1024 + 1024))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    if not msa_gfx938_available():
        return
    from msa import flash_mla_sparse_fwd

    if args.s_kv < TOPK:
        print("s_kv must be >= 2048 so the 2048 indices stay in range", file=sys.stderr)
        raise SystemExit(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    q = (torch.randn(args.s_q, H_Q, D, generator=gen)).to(FP8).to(device)
    k = (torch.randn(args.s_kv, H_KV, D, generator=gen)).to(FP8).to(device)
    v = (torch.randn(args.s_kv, H_KV, D, generator=gen)).to(FP8).to(device)
    indices = prefix_indices(args.s_q, args.s_kv, TOPK, device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    print(
        f"MSA128 FP8 prefill  s_q={args.s_q} s_kv={args.s_kv} topk={TOPK}  (one launch)\n"
        f"kernel {PREFILL_KERNEL}"
    )
    torch.cuda.synchronize()
    flash_mla_sparse_fwd(
        q, k, indices, sm_scale=D ** -0.5, d_v=D, v=v,
        q_scale=scale, k_scale=scale, v_scale=scale, p_scale=scale,
    )
    torch.cuda.synchronize()
    print("done")


if __name__ == "__main__":
    main()
