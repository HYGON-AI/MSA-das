"""P2: MSA 128 decode 64:4 splitkv + combine.

Same case with num_splits in {1,2,4,8} must match golden. Small batch
(b=1, s_q=1) uses the default heuristic (splits>1) without FORCE_SPLITS.
"""

import os
import sys

import torch
from msa_test_utils import msa_gfx938_available, setup_test_paths

setup_test_paths()
import kernelkit as kk

import msa
from msa_lib import RawTestParamForDecode
import msa_lib as lib
import msa_ref as ref


H_Q = 64
H_KV = 4
D = 128
TOKEN_TOPK = 2048


def _run_decode(p, t):
    meta, _ = msa.get_mla_metadata()
    return lib.run_flash_mla_decode(p, t, meta, None)


def _make_case(b, s_q, s_k, seed):
    raw = RawTestParamForDecode(
        b, H_Q, s_q, H_KV, s_k, False, TOKEN_TOPK,
        enable_attn_sink=False,
        block_size=128,
        d_qk=D,
        d_v=D,
        check_correctness=True,
        num_runs=0,
        seed=seed,
    )
    p = raw.to_test_param()
    t = lib.generate_testcase_for_decode(p)
    return p, t


def _check(name, out, ref_out):
    ok = kk.check_is_allclose(
        name, out.float(), ref_out.float(),
        abs_tol=1e-3, rel_tol=2.01 / 128, cos_diff_tol=6e-6,
    )
    print(f"  {'PASS' if ok else 'FAIL'} {name}")
    return ok


def main():
    if not msa_gfx938_available():
        return
    device = torch.device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    ok = True
    cases = [
        (1, 1, 2048, 0),
        (1, 2, 4096, 1),
        (4, 1, 2048, 2),
    ]
    for b, s_q, s_k, seed in cases:
        p, t = _make_case(b, s_q, s_k, seed)
        out_ref, _ = ref.ref_sparse_attn_decode(p, t)
        print(f"case b={b} s_q={s_q} s_k={s_k}")
        outs = {}
        for splits in (1, 2, 4, 8, 16, 32):
            os.environ["FLASH_MLA_BF16_MSA_FORCE_SPLITS"] = str(splits)
            out, _ = _run_decode(p, t)
            torch.cuda.synchronize()
            outs[splits] = out
            ok &= _check(f"splits={splits} vs golden", out, out_ref)
        os.environ.pop("FLASH_MLA_BF16_MSA_FORCE_SPLITS", None)
        ok &= _check("splits=8 vs splits=1", outs[8], outs[1])

    os.environ.pop("FLASH_MLA_BF16_MSA_FORCE_SPLITS", None)
    p, t = _make_case(1, 1, 2048, 3)
    out_ref, _ = ref.ref_sparse_attn_decode(p, t)
    out, _ = _run_decode(p, t)
    torch.cuda.synchronize()
    ok &= _check("default heuristic b=1 s_q=1 vs golden", out, out_ref)

    # seqused-style tail -1: only the first 256 of 2048 are valid, so splits 1..7
    # of num_splits=8 are empty. Must match golden, not NaN from 0*NaN combine.
    p, t = _make_case(1, 1, 2048, 4)
    # The reference must honor GPU lengths even when tensor factories default to CPU.
    t.kv_scope.topk_length = torch.tensor([256], dtype=torch.int32, device=device)
    with torch.device("cpu"):
        limited = ref.ref_sparse_attn_decode(p, t)
    t.kv_scope.topk_length = None
    t.kv_scope.indices_in_kvcache[..., 256:] = -1
    t.kv_scope.abs_indices[..., 256:] = -1
    out_ref, lse_ref = ref.ref_sparse_attn_decode(p, t)
    torch.testing.assert_close(limited, (out_ref, lse_ref), atol=0, rtol=0)
    os.environ["FLASH_MLA_BF16_MSA_FORCE_SPLITS"] = "8"
    out, _ = _run_decode(p, t)
    torch.cuda.synchronize()
    os.environ.pop("FLASH_MLA_BF16_MSA_FORCE_SPLITS", None)
    ok &= _check("splits=8 tail -1 vs golden", out, out_ref)
    if int(out.float().isnan().sum()) != 0:
        print("  FAIL splits=8 tail -1 produced NaN")
        ok = False

    # Framework serving: one live index + 2047 x -1 on a large cache (NeedIndexGuard off).
    for pattern in ("all-valid", "invalid-padding"):
        raw = RawTestParamForDecode(
            1, H_Q, 1, H_KV, 16384, False, TOKEN_TOPK,
            enable_attn_sink=False,
            block_size=128,
            d_qk=D,
            d_v=D,
            check_correctness=True,
            num_runs=0,
            seed=5,
            index_padding=pattern,
        )
        p = raw.to_test_param()
        t = lib.generate_testcase_for_decode(p)
        out_ref, _ = ref.ref_sparse_attn_decode(p, t)
        print(f"case index_padding={pattern} b=1 s_q=1 s_k=16384")
        for splits in (1, 8):
            os.environ["FLASH_MLA_BF16_MSA_FORCE_SPLITS"] = str(splits)
            out, _ = _run_decode(p, t)
            torch.cuda.synchronize()
            ok &= _check(f"{pattern} splits={splits} vs golden", out, out_ref)
            if int(out.float().isnan().sum()) != 0:
                print(f"  FAIL {pattern} splits={splits} produced NaN")
                ok = False
        os.environ.pop("FLASH_MLA_BF16_MSA_FORCE_SPLITS", None)

    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
