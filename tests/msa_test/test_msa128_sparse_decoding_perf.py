"""MSA 128 Stage3 decode: one launch, no timing.

Same path as test_msa128_sparse_decoding.py.
Pass shapes on the command line; runs that single case once.

Example:
  python3 tests/msa_test/test_msa128_sparse_decoding_perf.py --b 64 --s_q 1 --s_k 8192 --h_kv 4
  python3 tests/msa_test/test_msa128_sparse_decoding_perf.py --b 64 --h_kv 4 --splits 1
  python3 tests/msa_test/test_msa128_sparse_decoding_perf.py --b 1 --h_kv 4 --splits 8
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import argparse
import os
import sys

import torch
from msa_test_utils import msa_gfx938_available
import kernelkit as kk

from msa_lib import RawTestParamForDecode as RawTestParam
import msa
import msa_lib as lib
import msa_ref as ref

from test_msa128_sparse_decoding import get_gcn_arch_name


def parse_args():
    p = argparse.ArgumentParser(description="MSA 128 decode Stage3 one launch")
    p.add_argument("--b", "--bs", dest="b", type=int, default=64)
    p.add_argument("--s_q", type=int, default=1)
    p.add_argument("--s_k", "--s_kv", dest="s_k", type=int, default=8192)
    p.add_argument("--h_kv", type=int, default=4, choices=[1, 4])
    p.add_argument("--topk", type=int, default=2048)
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument(
        "--splits", type=int, default=None, choices=[1, 2, 4, 8, 16, 32],
        help="set FLASH_MLA_BF16_MSA_FORCE_SPLITS; omit to use heuristic",
    )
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
    if args.splits is not None and args.h_kv != 4 and args.splits != 1:
        print("splitkv only exists for 64:4; use --splits 1 or omit", file=sys.stderr)
        raise SystemExit(2)

    if args.splits is not None:
        os.environ["FLASH_MLA_BF16_MSA_FORCE_SPLITS"] = str(args.splits)
        print(f"FLASH_MLA_BF16_MSA_FORCE_SPLITS={args.splits}")
    else:
        os.environ.pop("FLASH_MLA_BF16_MSA_FORCE_SPLITS", None)
        print("FLASH_MLA_BF16_MSA_FORCE_SPLITS unset (heuristic)")

    dtype = torch.bfloat16
    device = torch.device("cuda:0")
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(32)

    raw = RawTestParam(
        args.b, 64, args.s_q, args.h_kv, args.s_k, False, args.topk,
        enable_attn_sink=False,
        block_size=args.block_size,
        d_qk=128,
        d_v=128,
        check_correctness=args.check,
        num_runs=0,
        seed=args.seed,
    )
    param = raw.to_test_param()
    if not lib.is_msa128_decode_param(param):
        print(f"not an MSA 128 decode param: {param}", file=sys.stderr)
        raise SystemExit(2)

    print(
        f"MSA 128 decode  64:{args.h_kv}  b={args.b} s_q={args.s_q} s_k={args.s_k} "
        f"topk={args.topk} block_size={args.block_size}  (one launch)"
    )

    torch.cuda.empty_cache()
    t = lib.generate_testcase_for_decode(param)
    tile_scheduler_metadata, _ = msa.get_mla_metadata()
    torch.cuda.synchronize()
    out_ans, _ = lib.run_flash_mla_decode(param, t, tile_scheduler_metadata, None)
    torch.cuda.synchronize()
    print("done")

    if args.check:
        out_ref, _ = ref.ref_sparse_attn_decode(param, t)
        ok = kk.check_is_allclose(
            "out", out_ans, out_ref, abs_tol=1e-3, rel_tol=2.01 / 128, cos_diff_tol=6e-6,
        )
        if not ok:
            print("correctness FAILED")
            raise SystemExit(1)
        print("correctness PASS")


if __name__ == "__main__":
    main()
