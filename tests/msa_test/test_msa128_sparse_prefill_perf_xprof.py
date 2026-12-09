"""MSA 128 Stage3 prefill: one launch, no timing.

Same DSA packed interface as test_msa128_sparse_prefill.py.
Pass shapes on the command line; runs that single case once.

Example:
  python3 tests/msa_test/test_msa128_sparse_prefill_perf.py --s_q 4096 --s_kv 16384 --h_kv 4
  python3 tests/msa_test/test_msa128_sparse_prefill_perf.py --s_q 4096 --s_kv 8192 --h_kv 1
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
import kernelkit as kk

from msa_lib import TestParam
import msa_lib as lib
import msa_ref as ref

from test_msa128_sparse_prefill import get_gcn_arch_name


def parse_args():
    p = argparse.ArgumentParser(description="MSA 128 prefill Stage3 one launch")
    p.add_argument("--s_q", type=int, default=4096, help="packed total_q (DSA prefill has no bs)")
    # MiniMax 3.1 e2e: 4 x (q=1024, kv=128Ki+1024), packed into one DSA call.
    p.add_argument("--s_kv", type=int, default=4 * (128 * 1024 + 1024))
    p.add_argument("--h_kv", type=int, default=4, choices=[1, 4])
    p.add_argument("--topk", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true", help="also compare out vs golden")
    return p.parse_args()


def main():
    args = parse_args()
    if not msa_gfx938_available():
        raise SystemExit(0)
    if args.topk != 2048:
        print("MSA 128 Stage3 only supports topk=2048", file=sys.stderr)
        raise SystemExit(2)

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    param = TestParam(
        args.s_q, args.s_kv, args.topk,
        h_q=64, h_kv=args.h_kv, d_qk=128, d_v=128,
        seed=args.seed,
        check_correctness=args.check,
        num_runs=0,
    )
    print(
        f"MSA 128 prefill  64:{args.h_kv}  s_q={args.s_q} s_kv={args.s_kv} topk={args.topk}  (one launch)"
    )
    print("Stage3 = flash_mla_sparse_fwd (DSA packed). Expand is not in this path.")

    torch.cuda.empty_cache()
    t = lib.generate_testcase(param)
    torch.cuda.synchronize()
    out, _, _ = lib.run_flash_mla_sparse_fwd(param, t, False)
    torch.cuda.synchronize()
    print("done")

    if args.check:
        _, ref_out_fp32, _, _ = ref.ref_sparse_attn_fwd(param, t)
        ok = kk.check_is_allclose(
            "out", out.float(), ref_out_fp32,
            abs_tol=8e-4, rel_tol=3.01 / 128, cos_diff_tol=7e-6,
        )
        if not ok:
            print("correctness FAILED")
            raise SystemExit(1)
        print("correctness PASS")


if __name__ == "__main__":
    main()
