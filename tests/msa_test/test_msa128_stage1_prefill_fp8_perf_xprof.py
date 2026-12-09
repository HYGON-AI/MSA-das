"""MSA 128 Stage1 page-max, FP8 prefill: single run for xprof profiling.

Usage:
  python3 tests/msa_test/test_msa128_stage1_prefill_fp8_perf_xprof.py
  MSA_STAGE1_FP8_KERNEL=v1|v2 python3 tests/msa_test/test_msa128_stage1_prefill_fp8_perf_xprof.py

MiniMax 3.1 e2e chunk (same shape as the bf16 v6 trace, grid 9216), one launch:
  4 requests, q=1024, kv=128Ki+16Ki, paged proxy 4:1.
  Q[4096,4,128]  K[4608,1,128,128]  float8_e4m3fn
  q_scale / k_scale are fp32 device scalars.
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import torch
from msa_test_utils import msa_gfx938_available
import msa

HEAD_DIM = 128
PAGE_SIZE = 128
BATCH = 4
Q_PER_REQ = 1024
KV_PER_REQ = 128 * 1024 + 16 * 1024  # 147456
PAGES_PER_REQ = KV_PER_REQ // PAGE_SIZE  # 1152
H_Q = 4
H_KV = 1
FP8 = torch.float8_e4m3fn

def main():
    if not msa_gfx938_available():
        return
    device = torch.device("cuda")
    torch.manual_seed(0)

    total_q = BATCH * Q_PER_REQ
    pages = BATCH * PAGES_PER_REQ
    q = torch.randn(total_q, H_Q, HEAD_DIM, device=device).to(FP8)
    k_paged = torch.randn(pages, H_KV, PAGE_SIZE, HEAD_DIM, device=device).to(FP8)
    page_table = torch.arange(pages, dtype=torch.int32, device=device)
    qo_lens = torch.full((BATCH,), Q_PER_REQ, dtype=torch.int32, device=device)
    kv_lens = torch.full((BATCH,), KV_PER_REQ, dtype=torch.int32, device=device)
    q_scale = torch.ones(1, dtype=torch.float32, device=device)
    k_scale = torch.ones(1, dtype=torch.float32, device=device)

    print(
        f"Running single kernel call: batch={BATCH} q/req={Q_PER_REQ} kv/req={KV_PER_REQ} "
        f"Q[{total_q},{H_Q},{HEAD_DIM}] K[{pages},{H_KV},{PAGE_SIZE},{HEAD_DIM}] paged fp8"
    )
    max_score = msa.msa128_stage1_page_max(
        q, k_paged, qo_lens, kv_lens, kv_indices=page_table,
        q_scale=q_scale, k_scale=k_scale, is_prefill=True)
    torch.cuda.synchronize()

    print(f"Output shape: {max_score.shape}")
    print("Done. Check xprof output for profiling results.")

if __name__ == "__main__":
    main()
