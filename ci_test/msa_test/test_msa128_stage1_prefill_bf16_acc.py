# SPDX-FileCopyrightText: Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: MIT
#
# Ported from MSA Stage1 Dense OnlyScore tests:
#   MSA/tests/integration/test_onlyscore_pipeline.py
#   MSA/tests/regression/test_correctness.py  (ref_tile_max_score / check_maxscore / paged)
#
# Kernel A only (output_o=False, output_maxscore=True). Not FP4 indexer.
# Full-mode O comparison is skipped: gfx938 Stage1 does not implement Full FMHA.
#
# Correctness is general Hq:Hkv (Hq % Hkv == 0). Product hybrid to keep green:
#   4:1 MQA  Q[T,4,128] × K[...,1,128]  (MSA test_proxy_kv_e2e dense pass).

"""MSA Stage1 Dense OnlyScore on gfx938."""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import math
import os
import sys

import torch
from msa_test_utils import msa_gfx938_available

import msa


def ref_tile_max_score(
    q,
    k,
    qo_segment_lens,
    kv_segment_lens,
    num_kv_heads,
    max_k_tiles,
    causal=False,
    qo_offset_tensor=None,
):
    """Reference per-tile max QK score. Output layout: [head, k_tile, token].

    Copied from MSA/tests/regression/test_correctness.py.
    """
    total_qo_len, num_qo_heads, head_dim = q.shape
    batch_size = qo_segment_lens.shape[0]
    h_r = num_qo_heads // num_kv_heads
    kv_tile_size = 128

    result = torch.full(
        (num_qo_heads, max_k_tiles, total_qo_len),
        -float("inf"),
        dtype=torch.float32,
        device=q.device,
    )

    qo_off = 0
    kv_offset = 0
    for b in range(batch_size):
        qo_len = int(qo_segment_lens[b].item())
        kv_len = int(kv_segment_lens[b].item())
        n_tiles = (kv_len + kv_tile_size - 1) // kv_tile_size

        q_seq = q[qo_off : qo_off + qo_len].float()
        k_seq = k[kv_offset : kv_offset + kv_len].float()

        causal_off = (
            int(qo_offset_tensor[b].item())
            if qo_offset_tensor is not None
            else (kv_len - qo_len)
        )

        for t in range(n_tiles):
            k_start = t * kv_tile_size
            k_end = min(k_start + kv_tile_size, kv_len)
            k_chunk = k_seq[k_start:k_end]
            k_expanded = k_chunk.repeat_interleave(h_r, dim=1)
            scores = torch.einsum("qhd,khd->qhk", q_seq, k_expanded)
            if causal:
                q_pos = torch.arange(qo_len, device=q.device).unsqueeze(1) + causal_off
                k_pos = torch.arange(k_start, k_end, device=q.device).unsqueeze(0)
                scores = scores.masked_fill(~(q_pos >= k_pos).unsqueeze(1), -float("inf"))
            tile_max = scores.max(dim=-1).values
            result[:, t, qo_off : qo_off + qo_len] = tile_max.permute(1, 0)

        qo_off += qo_len
        kv_offset += kv_len

    return result


def check_maxscore(name, max_score, ref, log=True):
    """Compare max_score against precomputed reference. From test_correctness.py."""
    valid = ref != -float("inf")
    if not valid.any():
        return True
    kv = max_score[valid]
    rv = ref[valid]
    diff = (kv - rv).abs()
    passed = torch.allclose(kv, rv, atol=1e-1, rtol=1e-1)
    torch.cuda.synchronize()
    status = "PASS" if passed else "FAIL"
    if log:
        print(f"    [{status} maxscore] {name}: max_diff={diff.max().item():.4f}")
    return passed


PHASE = os.environ.get("MSA_STAGE1_TEST_PHASE", "prefill")  # prefill | decode | verify (test-only)
def phase_flags(phase):
    """Framework-style phase flags (is_prefill / is_decode / is_verify) for a phase name."""
    return {"is_prefill": phase == "prefill", "is_decode": phase == "decode",
            "is_verify": phase == "verify"}


PHASE_FLAGS = phase_flags(PHASE)


def _align_max_k_tiles(max_kv_len: int) -> int:
    # MSA fmha_sm100_plan: ceil(ceil(max_kv_len/128)/128)*128
    tiles = math.ceil(max_kv_len / 128)
    return math.ceil(tiles / 128) * 128


def _run_onlyscore(q, k, qo_lens, kv_lens, causal=True, qo_offset=None, kv_indices=None):
    return msa.msa128_stage1_page_max(
        q,
        k,
        qo_lens,
        kv_lens,
        causal=causal,
        qo_offset=qo_offset,
        kv_indices=kv_indices,
        **PHASE_FLAGS,
    )


def test_onlyscore_basic():
    """From MSA/tests/integration/test_onlyscore_pipeline.py::test_onlyscore_basic."""
    device = "cuda:0"
    torch.manual_seed(42)

    h_q, h_k, d = 8, 8, 128
    qo_lens = [1, 4]
    kv_lens = [512, 1024]

    q = torch.randn(sum(qo_lens), h_q, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(sum(kv_lens), h_k, d, device=device, dtype=torch.bfloat16)

    qo_t = torch.tensor(qo_lens, dtype=torch.int32)
    kv_t = torch.tensor(kv_lens, dtype=torch.int32)

    ms = _run_onlyscore(q, k, qo_t, kv_t, causal=True)
    torch.cuda.synchronize()

    print(f"  max_score shape: {ms.shape if ms is not None else 'None'}")
    if ms is None:
        print("  [FAIL] max_score is None!")
        return False

    max_k_tiles = ms.shape[1]
    ref = ref_tile_max_score(q, k, qo_t, kv_t, h_k, max_k_tiles, causal=True)
    ok = check_maxscore("onlyscore_basic", ms, ref)
    if ok:
        print("  [PASS] test_onlyscore_basic")
    return ok


def test_onlyscore_sweep():
    """From MSA/tests/integration/test_onlyscore_pipeline.py::test_onlyscore_sweep.

    Dropped Hq=32 case that exceeds this kernel's Hq<=64 GQA chunk... 32 is fine.
    Kept MSA configs; skipped vs-full (no Full kernel on gfx938).
    """
    device = "cuda:0"
    configs = [
        # Official hybrid scorer: 4 q-head × 1 proxy kv-head (MQA).
        ([1], [128], 4, 1, 128, "mqa_4x1_1tok"),
        ([1], [512], 4, 1, 128, "mqa_4x1_decode"),
        # Empty waves in the final CTA must follow the same barriers
        # as active waves, including the last partially visible page.
        ([17, 65], [2051, 4129], 4, 1, 128, "mqa_4x1_partial_cta"),
        ([128], [2048], 4, 1, 128, "mqa_4x1_prefill"),
        ([1024], [4096], 4, 1, 128, "mqa_4x1_prefill_1024"),
        ([1, 256], [1024, 2048], 4, 1, 128, "mqa_4x1_mixed"),
        # MSA onlyscore_pipeline.py (MHA / other GQA; kernel still must pass).
        ([1], [128], 8, 8, 128, "single_1tok"),
        ([1], [256], 32, 4, 128, "gqa_1tok"),
        ([1, 1, 1, 1], [512, 256, 1024, 128], 8, 8, 128, "batch4_decode"),
        ([128], [2048], 8, 8, 128, "prefill_128"),
        ([256], [4096], 8, 8, 128, "prefill_256"),
        ([1, 256], [1024, 2048], 8, 8, 128, "mixed_decode_prefill"),
    ]

    all_pass = True
    for qo_lens, kv_lens, h_q, h_k, d, label in configs:
        torch.manual_seed(123)

        q = torch.randn(sum(qo_lens), h_q, d, device=device, dtype=torch.bfloat16)
        k = torch.randn(sum(kv_lens), h_k, d, device=device, dtype=torch.bfloat16)

        qo_t = torch.tensor(qo_lens, dtype=torch.int32)
        kv_t = torch.tensor(kv_lens, dtype=torch.int32)

        try:
            ms = _run_onlyscore(q, k, qo_t, kv_t, causal=True)
            if ms is None:
                print(f"  [{label}] FAIL - max_score is None")
                all_pass = False
                continue
            has_nan = bool(ms.isnan().any().item())
            non_inf = int((ms != float("-inf")).sum().item())
            if has_nan:
                print(f"  [{label}] FAIL - NaN in max_score!")
                all_pass = False
                continue
            if non_inf == 0:
                print(f"  [{label}] FAIL - all -inf!")
                all_pass = False
                continue
            ref = ref_tile_max_score(q, k, qo_t, kv_t, h_k, ms.shape[1], causal=True)
            if not check_maxscore(label, ms, ref):
                all_pass = False
            else:
                print(f"  [{label}] PASS  (non-inf={non_inf}/{ms.numel()})")
            if h_q == 4 and h_k == 1 and ms.shape[0] != 4:
                print(f"  [{label}] FAIL - hybrid max_score.head={ms.shape[0]}, want 4")
                all_pass = False
        except Exception as e:
            print(f"  [{label}] ERROR - {e}")
            all_pass = False

    return all_pass


def _run_case_paged(b, q_len, k_len, h_q, h_k, d, page_size=128, causal=True):
    """Paged shuffled page table, maxscore only.

    From MSA/tests/regression/test_correctness.py::_run_case_paged
    (Mode 2 OnlyScore; skip O / Full).
    """
    device = "cuda:0"
    dtype = torch.bfloat16
    name = f"paged b={b} q={q_len} k={k_len} h_q={h_q} h_k={h_k} d={d} ps={page_size}"

    q_bf16 = torch.randn(b, q_len, h_q, d, dtype=dtype, device=device)
    k_bf16 = torch.randn(b, k_len, h_k, d, dtype=dtype, device=device)

    qo_offset_val = k_len - q_len if causal else 0
    qo_offset_tensor = torch.full((b,), qo_offset_val, dtype=torch.int32) if causal else None

    pages_per_seq = (k_len + page_size - 1) // page_size
    padded_len = pages_per_seq * page_size
    total_pages = b * pages_per_seq

    k_bf16_padded = k_bf16
    if padded_len > k_len:
        pad = torch.zeros(b, padded_len - k_len, h_k, d, dtype=dtype, device=device)
        k_bf16_padded = torch.cat([k_bf16, pad], dim=1)
    k_pages_nhd = k_bf16_padded.reshape(b, pages_per_seq, page_size, h_k, d).reshape(
        total_pages, page_size, h_k, d
    )
    k_pages = k_pages_nhd.transpose(1, 2).contiguous()

    perm = torch.randperm(total_pages, device=device, dtype=torch.int64)
    k_paged_bf16 = torch.empty_like(k_pages)
    k_paged_bf16[perm] = k_pages
    kv_indices = perm.to(torch.int32)

    q_fi = q_bf16.reshape(b * q_len, h_q, d)
    k_paged_for_ref = k_paged_bf16

    # k_paged[perm] restores logical page order. Gather in one kernel; a Python
    # page loop does not finish the MiniMax e2e case (4 * 1152 pages).
    k_logical = k_paged_for_ref[perm].transpose(1, 2).reshape(b, padded_len, h_k, d)
    k_ref_contig = k_logical[:, :k_len]

    qo_lens = torch.full((b,), q_len, dtype=torch.int32)
    kv_lens = torch.full((b,), k_len, dtype=torch.int32)
    q_ref_flat = q_fi
    k_ref_flat = k_ref_contig.reshape(b * k_len, h_k, d)

    ms = _run_onlyscore(
        q_fi,
        k_paged_bf16,
        qo_lens,
        kv_lens,
        causal=causal,
        qo_offset=qo_offset_tensor,
        kv_indices=kv_indices,
    )
    torch.cuda.synchronize()
    max_k_tiles = ms.shape[1]
    ms_ref = ref_tile_max_score(
        q_ref_flat.float(),
        k_ref_flat.float(),
        qo_lens,
        kv_lens,
        h_k,
        max_k_tiles,
        causal=True,
    ) if causal else None
    if ms_ref is None:
        print(f"  [SKIP] {name}")
        return True
    return check_maxscore(name + " ms_only", ms, ms_ref)


def test_mask_mapping():
    """Exact check of the per-lane S column -> token mapping behind the causal / k_end mask.

    Q is all ones and K token t (position inside its page) is 1 in dims [0, t), so
    score(t) = t exactly (bf16 x bf16 -> fp32). With k_end = e the page max is exactly the
    largest visible in-page position, so sweeping e over every position of several pages (and
    a partial last page) fails on any wrong column mapping or mask edge.
    """
    ok = True
    for h_q, h_k in ((4, 1), (8, 2)):
        for kv_len in (384, 300):  # full pages, and a partial last page
            q_len = kv_len  # one query per k_end value 1..kv_len
            q = torch.ones(q_len, h_q, 128, device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(kv_len, device="cuda") % 128
            dims = torch.arange(128, device="cuda")
            k1 = (dims[None, :] < pos[:, None]).to(torch.bfloat16)
            k = k1[:, None, :].expand(kv_len, h_k, 128).contiguous()
            k_end = torch.arange(1, q_len + 1, dtype=torch.int32, device="cuda")
            qt = torch.tensor([q_len], dtype=torch.int32)
            kt = torch.tensor([kv_len], dtype=torch.int32)
            ms = msa.msa128_stage1_page_max(q, k, qt, kt, k_end=k_end, **PHASE_FLAGS)
            torch.cuda.synchronize()
            n_pages = (kv_len + 127) // 128
            e = k_end.long()
            exp = torch.full((n_pages, q_len), -float("inf"), device="cuda")
            for p in range(n_pages):
                last = torch.clamp(e - 1, max=min(kv_len, (p + 1) * 128) - 1) - p * 128
                exp[p] = torch.where(last >= 0, last.float(), torch.full_like(last.float(), -float("inf")))
            got = ms[:, :n_pages, :]
            bad = ~((got == exp[None]) | (torch.isinf(got) & torch.isinf(exp[None])))
            good = not bool(bad.any())
            print(("[PASS] " if good else "[FAIL] ") + f"mask mapping Hq={h_q} Hkv={h_k} kv={kv_len}"
                  + ("" if good else f": {int(bad.sum())} wrong entries"))
            ok &= good
    return ok


def main():
    if not msa_gfx938_available():
        return
    print("=== OnlyScore Pipeline Tests (ported from MSA) ===")
    all_pass = True

    print("\n--- test_mask_mapping ---")
    all_pass &= test_mask_mapping()

    print("\n--- test_onlyscore_basic ---")
    all_pass &= test_onlyscore_basic()

    print("\n--- test_onlyscore_sweep ---")
    all_pass &= test_onlyscore_sweep()

    print("\n--- paged shuffled (test_correctness._run_case_paged Mode 2) ---")
    paged_cases = [
        # Official hybrid: 4:1 MQA paged proxy K.
        (1, 8, 512, 4, 1),
        (1, 1, 512, 4, 1),
        (1, 128, 2048, 4, 1),
        (4, 128, 2048, 4, 1),
        # MSA onlyscore paged MHA (keep).
        (1, 256, 512, 8, 8),
        (1, 1, 512, 8, 8),
        (4, 128, 2048, 8, 8),
        (32, 1, 512, 8, 8),
        # MiniMax 3.1 e2e chunk (trace grid 9216): bs4, q=1024, kv=128Ki+16Ki, paged 4:1.
        (4, 1024, 128 * 1024 + 16 * 1024, 4, 1),
    ]
    for b, q, k, hq, hk in paged_cases:
        torch.manual_seed(0)
        ok = _run_case_paged(b, q, k, hq, hk, 128, page_size=128, causal=True)
        print(("[PASS] " if ok else "[FAIL] ") + f"paged b={b} q={q} k={k} h_q={hq} h_k={hk}")
        all_pass &= ok

    print(f"\n{'ALL PASSED' if all_pass else 'SOME FAILED'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
