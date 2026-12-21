"""FLASH_MLA_FP8_CHECK_INDICES is off by default.

On: each 32-token group must be idx[base+r] == idx[base]+r, then a -1 tail.
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import os
import sys

import torch
from msa_test_utils import msa_gfx938_available

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from msa import flash_mla_sparse_fwd

FP8 = torch.float8_e4m3fn
H_Q, H_KV, D, TOPK = 64, 4, 128, 2048


def _run(indices):
    device = indices.device
    q = torch.zeros(1, H_Q, D, dtype=FP8, device=device)
    k = torch.zeros(TOPK, H_KV, D, dtype=FP8, device=device)
    v = torch.zeros(TOPK, H_KV, D, dtype=FP8, device=device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    flash_mla_sparse_fwd(
        q, k, indices, sm_scale=D ** -0.5, d_v=D, v=v,
        q_scale=scale, k_scale=scale, v_scale=scale, p_scale=scale,
    )


def main():
    if not msa_gfx938_available():
        return
    device = torch.device("cuda")
    good = torch.full((1, H_KV, TOPK), -1, dtype=torch.int32, device=device)
    good[:, :, :64] = torch.arange(64, device=device)
    bad = good.clone()
    bad[0, 0, 1] = 5

    os.environ.pop("FLASH_MLA_FP8_CHECK_INDICES", None)
    _run(bad)
    print("[default_off] broken indices did not throw  ok=True")

    os.environ["FLASH_MLA_FP8_CHECK_INDICES"] = "1"
    try:
        _run(good)
        print("[enabled_good] contiguous prefix  ok=True")
        try:
            _run(bad)
            print("[enabled_bad] expected throw  ok=False")
            sys.exit(1)
        except RuntimeError as exc:
            ok = "contiguous 32-token prefix" in str(exc)
            print(f"[enabled_bad] {exc}  ok={ok}")
            if not ok:
                sys.exit(1)
    finally:
        os.environ.pop("FLASH_MLA_FP8_CHECK_INDICES", None)
    print("==== index check summary ====")
    print("  PASS")


if __name__ == "__main__":
    main()
