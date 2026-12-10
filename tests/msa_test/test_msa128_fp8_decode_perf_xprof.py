"""MSA128 FP8 decode: one launch, no timing. For xprof.

Example:
  python3 tests/msa_test/test_msa128_fp8_decode_perf_xprof.py --b 64 --s_q 1 --s_k 8192 --splits 1
  python3 tests/msa_test/test_msa128_fp8_decode_perf_xprof.py --b 1 --splits 8
  xprof --kernels msa_decode_nopage_64_h4_fp8 python3 tests/msa_test/test_msa128_fp8_decode_perf_xprof.py --b 64 --splits 1
  xprof --kernels msa_decode_nopage_64_h4_splitkv_fp8 python3 tests/msa_test/test_msa128_fp8_decode_perf_xprof.py --b 1 --splits 4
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

from test_msa128_fp8_decode import (
    D, DECODE_KERNEL, FP8, H_KV, H_Q, PAGE, SPLIT_KERNEL, TOPK, prefix_indices,
)


def parse_args():
    p = argparse.ArgumentParser(description="MSA128 FP8 decode one launch")
    p.add_argument("--b", "--bs", dest="b", type=int, default=64)
    p.add_argument("--s_q", type=int, default=1)
    p.add_argument("--s_k", "--s_kv", dest="s_k", type=int, default=8192)
    p.add_argument("--splits", type=int, default=1, choices=[1, 2, 4, 8, 16])
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    if not msa_gfx938_available():
        return
    from msa import flash_mla_with_kvcache, get_mla_metadata

    if args.s_k < TOPK or args.s_k % PAGE != 0:
        print("s_k must be a multiple of 128 and >= 2048", file=sys.stderr)
        raise SystemExit(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    pages = args.s_k // PAGE
    q = (torch.randn(args.b, args.s_q, H_Q, D, generator=gen)).to(FP8).to(device)
    k = (torch.randn(pages, PAGE, H_KV, D, generator=gen)).to(FP8).to(device)
    v = (torch.randn(pages, PAGE, H_KV, D, generator=gen)).to(FP8).to(device)
    indices = prefix_indices(args.b, args.s_q, TOPK, args.s_k, device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    meta, _ = get_mla_metadata()
    kernel = DECODE_KERNEL if args.splits == 1 else SPLIT_KERNEL
    print(
        f"MSA128 FP8 decode  b={args.b} s_q={args.s_q} s_k={args.s_k} "
        f"splits={args.splits} topk={TOPK}  (one launch)\n"
        f"kernel {kernel}"
    )
    torch.cuda.synchronize()
    flash_mla_with_kvcache(
        q, k, None, None, D, meta,
        num_splits=torch.tensor([args.splits], device=device, dtype=torch.int32),
        softmax_scale=D ** -0.5,
        is_fp8_kvcache=True,
        indices=indices,
        v_cache=v,
        q_scale=scale, k_scale=scale, v_scale=scale, p_scale=scale,
    )
    torch.cuda.synchronize()
    print("done")


if __name__ == "__main__":
    main()
