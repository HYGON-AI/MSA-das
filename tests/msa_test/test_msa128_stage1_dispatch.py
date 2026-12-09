"""Stage1 phase / dtype / arch routing (msa128_stage1_dispatch.h).

Every (phase, kernel override) pair must match the fp32 reference, fp8 decode / verify must
match the fp32 reference of the dequantized values, and invalid phase flags must raise.

Run: python3 test_msa128_stage1_dispatch.py
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import os
import sys

import torch

import msa
from test_msa128_stage1_prefill_bf16_acc import phase_flags, ref_tile_max_score

DEV = "cuda:0"
# phase -> MSA_STAGE1_KERNEL values valid for it ("" = dispatch default)
OVERRIDES = {
    "prefill": ("", "v10", "v6", "v6_64", "v6_pair"),
    "decode": ("", "v7", "v8", "v9"),
    "verify": ("", "v7", "v8", "v9"),  # verify runs the decode kernels
}


def _run(q, k, qt, kt, phase, kernel):
    if kernel:
        os.environ["MSA_STAGE1_KERNEL"] = kernel
    else:
        os.environ.pop("MSA_STAGE1_KERNEL", None)
    try:
        out = msa.msa128_stage1_page_max(q, k, qt, kt, causal=True, **phase_flags(phase))
        torch.cuda.synchronize()
        return out
    finally:
        os.environ.pop("MSA_STAGE1_KERNEL", None)


def test_routing():
    ok = True
    torch.manual_seed(7)
    for h_q, h_k in ((4, 1), (8, 2)):
        qo, kv = [8, 8], [1000, 2100]
        q = torch.randn(sum(qo), h_q, 128, device=DEV, dtype=torch.bfloat16)
        k = torch.randn(sum(kv), h_k, 128, device=DEV, dtype=torch.bfloat16)
        qt = torch.tensor(qo, dtype=torch.int32)
        kt = torch.tensor(kv, dtype=torch.int32)
        ref = None
        for phase, kernels in OVERRIDES.items():
            for kernel in kernels:
                if kernel in ("v6_64", "v6_pair") and (h_q, h_k) != (4, 1):
                    continue  # BM64 tile exists only for Hq=4 / Hkv=1
                if kernel == "v9" and h_q // h_k > 16:
                    continue
                out = _run(q, k, qt, kt, phase, kernel)
                if ref is None:
                    ref = ref_tile_max_score(q.float(), k.float(), qt, kt, h_k, out.shape[1], causal=True)
                finite = torch.isfinite(ref)
                good = torch.equal(torch.isfinite(out), finite) and \
                    (out[finite] - ref[finite]).abs().max().item() < 0.1
                print(f"  [{'PASS' if good else 'FAIL'}] Hq={h_q} Hkv={h_k} phase={phase} "
                      f"kernel={kernel or 'default'}")
                ok &= good
    return ok


def test_errors():
    ok = True
    q = torch.randn(8, 4, 128, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1024, 1, 128, device=DEV, dtype=torch.bfloat16)
    qt = torch.tensor([8], dtype=torch.int32)
    kt = torch.tensor([1024], dtype=torch.int32)

    def expect(label, fn, needle):
        nonlocal ok
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            good = needle in str(e)
            print(f"  [{'PASS' if good else 'FAIL'}] {label}: {str(e).splitlines()[0][:90]}")
            ok &= good
            return
        print(f"  [FAIL] {label}: no error")
        ok = False

    expect("no phase flag", lambda: msa.msa128_stage1_page_max(
        q, k, qt, kt, is_prefill=False), "exactly one of")
    expect("two phase flags", lambda: msa.msa128_stage1_page_max(
        q, k, qt, kt, is_prefill=True, is_decode=True), "exactly one of")
    return ok


def test_fp8_phases():
    """fp8 prefill / decode / verify all route to a kernel and match the dequantized reference."""
    ok = True
    torch.manual_seed(11)
    q = torch.randn(8, 4, 128, device=DEV).to(torch.float8_e4m3fn)
    k = torch.randn(1024, 1, 128, device=DEV).to(torch.float8_e4m3fn)
    qt = torch.tensor([8], dtype=torch.int32)
    kt = torch.tensor([1024], dtype=torch.int32)
    one = torch.ones(1, device=DEV)
    for k_env in ("MSA_STAGE1_FP8_KERNEL", "MSA_STAGE1_DECODE_FP8_KERNEL"):
        os.environ.pop(k_env, None)
    ref = None
    for phase in ("prefill", "decode", "verify"):
        out = msa.msa128_stage1_page_max(q, k, qt, kt, causal=True, q_scale=one,
                                               k_scale=one, **phase_flags(phase))
        torch.cuda.synchronize()
        if ref is None:
            ref = ref_tile_max_score(q.float(), k.float(), qt, kt, 1, out.shape[1], causal=True)
        finite = torch.isfinite(ref)
        good = torch.equal(torch.isfinite(out), finite) and \
            (out[finite] - ref[finite]).abs().max().item() < 0.1
        print(f"  [{'PASS' if good else 'FAIL'}] fp8 phase={phase}")
        ok &= good
    return ok


def main():
    arch = str(torch.cuda.get_device_properties(0).gcnArchName)
    if not arch.startswith("gfx938"):
        print(f"SKIP: requires gfx938, got {arch}")
        return 0
    ok = test_routing()
    ok &= test_errors()
    ok &= test_fp8_phases()
    print("ALL PASSED" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
