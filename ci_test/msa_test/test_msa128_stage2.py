# SPDX-FileCopyrightText: Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: MIT
#
# Ported from MSA Stage2 sparse_topk_select tests:
#   MSA/tests/smoke/test_sparse_topk_forced.py
#   MSA/tests/smoke/test_proxy_kv_smoke.py  (verify_topk_selection)
#   MSA/tests/integration/test_proxy_kv_e2e.py  (verify_topk_selection)
#
# gfx938: no SM100 skip. Kernel is aiter topk_plain + MSA Stage2 contract.

"""MSA Stage2 page topk on gfx938."""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import math
import sys

import torch
from msa_test_utils import msa_gfx938_available

import msa

_INVALID = 0x7FFFFFFF


def sparse_topk_select(
    max_score,
    topk=16,
    num_valid_pages=None,
    force_begin_blocks=0,
    force_end_blocks=0,
):
    return msa.msa128_stage2_topk_select(
        max_score,
        topk,
        num_valid_pages=num_valid_pages,
        force_begin_blocks=force_begin_blocks,
        force_end_blocks=force_end_blocks,
    )


def verify_topk_selection(max_score, kv_block_indexes, topk, atol=1e-4):
    """Kernel-selected score multiset vs torch.topk on the same max_score.

    Copied from MSA/tests/integration/test_proxy_kv_e2e.py.
    """
    s_THK = max_score.permute(2, 0, 1).contiguous()
    ref_topk = torch.topk(s_THK, k=topk, dim=-1)
    ref_scores, _ = torch.sort(ref_topk.values, dim=-1)

    valid_mask = kv_block_indexes >= 0
    safe_idx = torch.where(valid_mask, kv_block_indexes, torch.zeros_like(kv_block_indexes))
    kernel_scores = torch.gather(s_THK, -1, safe_idx.long())
    kernel_scores = torch.where(
        valid_mask, kernel_scores, torch.full_like(kernel_scores, float("-inf"))
    )
    kernel_scores, _ = torch.sort(kernel_scores, dim=-1)

    both_finite = kernel_scores.isfinite() & ref_scores.isfinite()
    diff = (kernel_scores - ref_scores).abs()
    diff_finite = torch.where(both_finite, diff, torch.zeros_like(diff))
    max_diff = diff_finite.max().item() if both_finite.any() else 0.0
    n_inf_mismatch = (kernel_scores.isfinite() != ref_scores.isfinite()).sum().item()
    return (max_diff < atol) and (n_inf_mismatch == 0), max_diff, n_inf_mismatch


def test_forced_blocks(
    num_qo_heads=4,
    max_k_tiles=256,
    total_qo_len=8,
    topk=16,
    num_valid_pages=200,
    force_begin=3,
    force_end=2,
    seed=42,
):
    """Core test: forced blocks must appear even with worst scores."""
    torch.manual_seed(seed)
    dev = torch.device("cuda")

    max_score = torch.randn(
        num_qo_heads, max_k_tiles, total_qo_len, device=dev, dtype=torch.float32
    )
    max_score[:, num_valid_pages:, :] = float("-inf")
    max_score[:, :force_begin, :] = -1e10
    max_score[:, num_valid_pages - force_end : num_valid_pages, :] = -1e10

    result = sparse_topk_select(
        max_score,
        topk,
        num_valid_pages=num_valid_pages,
        force_begin_blocks=force_begin,
        force_end_blocks=force_end,
    )
    assert result.shape == (total_qo_len, num_qo_heads, topk)
    assert result.dtype == torch.int32

    result_cpu = result.cpu()
    for t in range(total_qo_len):
        for h in range(num_qo_heads):
            row = set(result_cpu[t, h].tolist())
            row.discard(-1)
            for idx in range(force_begin):
                assert idx in row, (
                    f"[FAIL] force_begin idx={idx} missing from row (t={t}, h={h}): {sorted(row)}"
                )
            for idx in range(num_valid_pages - force_end, num_valid_pages):
                assert idx in row, (
                    f"[FAIL] force_end idx={idx} missing from row (t={t}, h={h}): {sorted(row)}"
                )
    print(
        f"  [PASS] force_begin={force_begin}, force_end={force_end}, "
        f"max_k={max_k_tiles}, nvp={num_valid_pages}"
    )


def test_forced_zero_is_noop(
    num_qo_heads=4,
    max_k_tiles=256,
    total_qo_len=8,
    topk=16,
    num_valid_pages=200,
    seed=42,
):
    """force_begin=0, force_end=0 must match default."""
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    max_score = torch.randn(
        num_qo_heads, max_k_tiles, total_qo_len, device=dev, dtype=torch.float32
    )
    max_score[:, num_valid_pages:, :] = float("-inf")

    result_noop = sparse_topk_select(max_score, topk, num_valid_pages=num_valid_pages)
    result_zero = sparse_topk_select(
        max_score,
        topk,
        num_valid_pages=num_valid_pages,
        force_begin_blocks=0,
        force_end_blocks=0,
    )
    assert torch.equal(result_noop, result_zero), (
        "[FAIL] force_begin=0, force_end=0 differs from default"
    )
    print("  [PASS] force_begin=0, force_end=0 == no-force (bitwise identical)")


def test_forced_ascending_order(
    num_qo_heads=4,
    max_k_tiles=512,
    total_qo_len=4,
    topk=16,
    num_valid_pages=400,
    force_begin=4,
    force_end=3,
    seed=123,
):
    """Output must still be in ascending order with forced blocks."""
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    max_score = torch.randn(
        num_qo_heads, max_k_tiles, total_qo_len, device=dev, dtype=torch.float32
    )
    max_score[:, num_valid_pages:, :] = float("-inf")
    max_score[:, :force_begin, :] = -1e10
    max_score[:, num_valid_pages - force_end : num_valid_pages, :] = -1e10

    result = sparse_topk_select(
        max_score,
        topk,
        num_valid_pages=num_valid_pages,
        force_begin_blocks=force_begin,
        force_end_blocks=force_end,
    )
    result_cpu = result.cpu()
    for t in range(total_qo_len):
        for h in range(num_qo_heads):
            row = result_cpu[t, h].tolist()
            valid = [x for x in row if x >= 0]
            assert valid == sorted(valid), f"[FAIL] row not ascending at (t={t}, h={h}): {row}"
    print(
        f"  [PASS] ascending order preserved with force_begin={force_begin}, "
        f"force_end={force_end}"
    )


def test_forced_with_xor_fast_path(
    num_qo_heads=4,
    max_k_tiles=256,
    total_qo_len=32,
    topk=16,
    num_valid_pages=224,
    force_begin=2,
    force_end=3,
    seed=77,
):
    """Aligned Q/K (multiples of 32) hit the tiled transpose path."""
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    assert total_qo_len % 32 == 0 and max_k_tiles % 32 == 0
    max_score = torch.randn(
        num_qo_heads, max_k_tiles, total_qo_len, device=dev, dtype=torch.float32
    )
    max_score[:, num_valid_pages:, :] = float("-inf")
    max_score[:, :force_begin, :] = -1e10
    max_score[:, num_valid_pages - force_end : num_valid_pages, :] = -1e10

    result = sparse_topk_select(
        max_score,
        topk,
        num_valid_pages=num_valid_pages,
        force_begin_blocks=force_begin,
        force_end_blocks=force_end,
    )
    result_cpu = result.cpu()
    for t in range(total_qo_len):
        for h in range(num_qo_heads):
            row = set(result_cpu[t, h].tolist())
            row.discard(-1)
            for idx in range(force_begin):
                assert idx in row, f"[FAIL] tiled path: begin idx={idx} missing"
            for idx in range(num_valid_pages - force_end, num_valid_pages):
                assert idx in row, f"[FAIL] tiled path: end idx={idx} missing"
    print(
        f"  [PASS] tiled transpose: force_begin={force_begin}, force_end={force_end}, "
        f"qo={total_qo_len}, K={max_k_tiles}"
    )


def test_forced_large_k(
    num_qo_heads=4,
    max_k_tiles=4096,
    total_qo_len=4,
    topk=16,
    num_valid_pages=4000,
    force_begin=2,
    force_end=4,
    seed=99,
):
    """Large K to stress streaming bitonic chunks."""
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    max_score = torch.randn(
        num_qo_heads, max_k_tiles, total_qo_len, device=dev, dtype=torch.float32
    )
    max_score[:, num_valid_pages:, :] = float("-inf")
    max_score[:, :force_begin, :] = -1e10
    max_score[:, num_valid_pages - force_end : num_valid_pages, :] = -1e10

    result = sparse_topk_select(
        max_score,
        topk,
        num_valid_pages=num_valid_pages,
        force_begin_blocks=force_begin,
        force_end_blocks=force_end,
    )
    result_cpu = result.cpu()
    for t in range(total_qo_len):
        for h in range(num_qo_heads):
            row = set(result_cpu[t, h].tolist())
            row.discard(-1)
            for idx in range(force_begin):
                assert idx in row, f"[FAIL] large_k: begin idx={idx} missing"
            for idx in range(num_valid_pages - force_end, num_valid_pages):
                assert idx in row, f"[FAIL] large_k: end idx={idx} missing"
    print(f"  [PASS] large K={max_k_tiles}: force_begin={force_begin}, force_end={force_end}")


def test_identity_short_k():
    """max_k_tiles <= 16 fills [0..valid-1, -1...]."""
    dev = torch.device("cuda")
    max_score = torch.randn(2, 8, 3, device=dev, dtype=torch.float32)
    result = sparse_topk_select(max_score, 16, num_valid_pages=5)
    assert result.shape == (3, 2, 16)
    expect = [0, 1, 2, 3, 4] + [-1] * 11
    for t in range(3):
        for h in range(2):
            assert result[t, h].tolist() == expect
    print("  [PASS] identity K=8 nvp=5")


def test_verify_topk_no_force():
    """Score multiset matches torch.topk (MSA e2e verify_topk_selection)."""
    torch.manual_seed(7)
    dev = torch.device("cuda")
    H, K, T, topk, nvp = 4, 128, 6, 16, 100
    max_score = torch.randn(H, K, T, device=dev, dtype=torch.float32)
    max_score[:, nvp:, :] = float("-inf")
    result = sparse_topk_select(max_score, topk, num_valid_pages=nvp)
    ok, max_diff, n_inf = verify_topk_selection(max_score, result, topk)
    assert ok, f"[FAIL] verify_topk_selection max_diff={max_diff} inf_mismatch={n_inf}"
    print(f"  [PASS] verify_topk_selection max_diff={max_diff:.6e}")


def ref_stage2(max_score, topk=16, num_valid_pages=None, force_begin=0, force_end=0):
    """PyTorch golden for MSA Stage2 contract (force → topk → clamp → sort)."""
    h, k_tiles, t = max_score.shape
    nvp = k_tiles if num_valid_pages is None else int(num_valid_pages)
    if k_tiles <= topk:
        valid = min(k_tiles, nvp)
        out = torch.full((t, h, topk), -1, dtype=torch.int32, device=max_score.device)
        if valid > 0:
            out[:, :, :valid] = torch.arange(valid, device=max_score.device, dtype=torch.int32)
        return out

    s = max_score.clone()
    if force_begin > 0:
        s[:, :force_begin, :] = float("inf")
    if force_end > 0:
        s[:, nvp - force_end : nvp, :] = float("inf")
    idx = torch.topk(s.permute(2, 0, 1).contiguous(), k=topk, dim=-1).indices.to(torch.int32)
    idx = torch.where(idx >= nvp, torch.full_like(idx, -1), idx)
    keys = torch.where(idx < 0, torch.full_like(idx, _INVALID), idx)
    keys, _ = torch.sort(keys, dim=-1)
    return torch.where(keys >= _INVALID, torch.full_like(keys, -1), keys)


def assert_row_contract(result, nvp, topk=16):
    """Ascending valid ids, -1 only at tail, values in [0, nvp)."""
    assert result.dtype == torch.int32
    assert result.shape[-1] == topk
    cpu = result.cpu()
    for t in range(cpu.shape[0]):
        for h in range(cpu.shape[1]):
            row = cpu[t, h].tolist()
            valid = [x for x in row if x >= 0]
            pad = [x for x in row if x < 0]
            assert all(x == -1 for x in pad), f"non -1 pad at (t={t},h={h}): {row}"
            assert row == valid + pad, f"-1 not at tail (t={t},h={h}): {row}"
            assert valid == sorted(valid), f"not ascending (t={t},h={h}): {row}"
            assert all(0 <= x < nvp for x in valid), f"OOB id (t={t},h={h}): {row}"
            assert len(valid) == len(set(valid)), f"duplicate ids (t={t},h={h}): {row}"


def test_clamp_invalid_pages():
    """Selected pad tiles (>= nvp) become -1 at the tail."""
    torch.manual_seed(1)
    dev = torch.device("cuda")
    H, K, T, topk, nvp = 2, 64, 4, 16, 10
    max_score = torch.full((H, K, T), -1e3, device=dev, dtype=torch.float32)
    max_score[:, :nvp, :] = torch.randn(H, nvp, T, device=dev)
    max_score[:, nvp:, :] = float("-inf")
    result = sparse_topk_select(max_score, topk, num_valid_pages=nvp)
    result_cpu = result.cpu()
    for t in range(T):
        for h in range(H):
            row = result_cpu[t, h].tolist()
            valid = [x for x in row if x >= 0]
            pad = [x for x in row if x < 0]
            assert all(0 <= x < nvp for x in valid)
            assert all(x == -1 for x in pad)
            assert valid == sorted(valid)
            assert row == valid + pad
    print("  [PASS] clamp idx>=nvp to -1, sorted to tail")


def _unique_scores(h, k_tiles, t, nvp, device, seed):
    """Every live page has a unique score so index sets are unambiguous."""
    torch.manual_seed(seed)
    max_score = torch.full((h, k_tiles, t), float("-inf"), device=device, dtype=torch.float32)
    for qi in range(t):
        for hi in range(h):
            perm = torch.randperm(nvp, device=device)
            vals = torch.linspace(-10.0, 10.0, nvp, device=device)
            max_score[hi, :nvp, qi] = vals[perm]
    return max_score


def test_unique_matches_ref():
    """No ties: kernel indices must equal the PyTorch golden after sort."""
    dev = torch.device("cuda")
    cases = [
        (4, 64, 5, 40, 0, 0, 1),
        (8, 128, 7, 100, 0, 0, 2),  # unaligned Q (scalar transpose)
        (4, 256, 32, 200, 0, 0, 3),  # tiled transpose
        (4, 17, 3, 17, 0, 0, 4),  # just above identity
        (64, 128, 1, 80, 0, 0, 5),  # decode Q=1, Hq=64
        (4, 256, 8, 200, 3, 2, 6),  # force + unique
        (4, 100, 9, 90, 1, 0, 7),  # unaligned K
    ]
    for h, k_tiles, t, nvp, fb, fe, seed in cases:
        max_score = _unique_scores(h, k_tiles, t, nvp, dev, seed)
        got = sparse_topk_select(
            max_score, 16, num_valid_pages=nvp, force_begin_blocks=fb, force_end_blocks=fe
        )
        ref = ref_stage2(max_score, 16, nvp, fb, fe)
        assert_row_contract(got, nvp)
        assert torch.equal(got, ref), (
            f"[FAIL] unique vs ref H={h} K={k_tiles} Q={t} nvp={nvp} "
            f"force={fb}/{fe}\n got={got[0,0].tolist()} ref={ref[0,0].tolist()}"
        )
        print(f"  [PASS] unique==ref H={h} K={k_tiles} Q={t} nvp={nvp} force={fb}/{fe}")


def test_score_multiset_sweep():
    """Random scores: selected score multiset matches torch.topk (ties allowed)."""
    torch.manual_seed(11)
    dev = torch.device("cuda")
    cases = [
        (1, 32, 1, 32),
        (4, 33, 3, 20),
        (8, 256, 16, 128),
        (16, 512, 2, 400),
        (4, 2048, 4, 1500),
        (64, 256, 2, 200),
    ]
    for h, k_tiles, t, nvp in cases:
        max_score = torch.randn(h, k_tiles, t, device=dev, dtype=torch.float32)
        max_score[:, nvp:, :] = float("-inf")
        got = sparse_topk_select(max_score, 16, num_valid_pages=nvp)
        assert_row_contract(got, nvp)
        ok, max_diff, n_inf = verify_topk_selection(max_score, got, 16)
        assert ok, (
            f"[FAIL] sweep H={h} K={k_tiles} Q={t} nvp={nvp} "
            f"max_diff={max_diff} inf={n_inf}"
        )
        print(f"  [PASS] sweep H={h} K={k_tiles} Q={t} nvp={nvp} max_diff={max_diff:.3e}")


def test_identity_edges():
    """K<=16 identity: K=1, K=16, nvp < K, nvp == K."""
    dev = torch.device("cuda")
    for k_tiles, nvp, expect_n in [(1, 1, 1), (16, 16, 16), (16, 9, 9), (12, 12, 12)]:
        max_score = torch.randn(3, k_tiles, 2, device=dev, dtype=torch.float32)
        got = sparse_topk_select(max_score, 16, num_valid_pages=nvp)
        ref = ref_stage2(max_score, 16, nvp)
        assert torch.equal(got, ref), f"[FAIL] identity K={k_tiles} nvp={nvp}"
        assert_row_contract(got, nvp)
        assert (got >= 0).sum(dim=-1).min().item() == expect_n
        print(f"  [PASS] identity K={k_tiles} nvp={nvp} valid={expect_n}")


def test_nvp_less_than_topk():
    """Fewer live pages than 16: pad -1, never emit pad tiles."""
    torch.manual_seed(3)
    dev = torch.device("cuda")
    h, k_tiles, t, nvp = 4, 64, 5, 7
    max_score = torch.randn(h, k_tiles, t, device=dev, dtype=torch.float32)
    max_score[:, nvp:, :] = float("-inf")
    got = sparse_topk_select(max_score, 16, num_valid_pages=nvp)
    assert_row_contract(got, nvp)
    n_valid = (got >= 0).sum(dim=-1)
    assert torch.all(n_valid == nvp), f"expected {nvp} valid, got {n_valid.unique().tolist()}"
    ok, max_diff, n_inf = verify_topk_selection(max_score, got, 16)
    assert ok, f"[FAIL] nvp<16 max_diff={max_diff} inf={n_inf}"
    print(f"  [PASS] nvp=7 < topk=16  max_diff={max_diff:.3e}")


def test_default_nvp_is_max_k_tiles():
    """Omitting num_valid_pages equals passing max_k_tiles."""
    torch.manual_seed(4)
    dev = torch.device("cuda")
    max_score = torch.randn(3, 64, 4, device=dev, dtype=torch.float32)
    a = sparse_topk_select(max_score, 16)
    b = sparse_topk_select(max_score, 16, num_valid_pages=64)
    assert torch.equal(a, b)
    assert_row_contract(a, 64)
    print("  [PASS] default nvp == max_k_tiles")


def test_preallocated_output():
    """output= reuses the caller buffer."""
    torch.manual_seed(5)
    dev = torch.device("cuda")
    max_score = torch.randn(2, 64, 3, device=dev, dtype=torch.float32)
    out = torch.empty(3, 2, 16, device=dev, dtype=torch.int32)
    ret = msa.msa128_stage2_topk_select(
        max_score, 16, num_valid_pages=40, output=out
    )
    assert ret.data_ptr() == out.data_ptr()
    assert_row_contract(ret, 40)
    print("  [PASS] preallocated output")


def test_all_equal_live_pages():
    """All live pages same score: 16 in-range ids, no pad tiles, no dups."""
    dev = torch.device("cuda")
    h, k_tiles, t, nvp = 2, 64, 2, 20
    max_score = torch.full((h, k_tiles, t), float("-inf"), device=dev, dtype=torch.float32)
    max_score[:, :nvp, :] = 0.0
    got = sparse_topk_select(max_score, 16, num_valid_pages=nvp)
    assert_row_contract(got, nvp)
    assert torch.all((got >= 0).sum(dim=-1) == 16)
    print("  [PASS] equal live scores emit 16 distinct in-range ids")


def test_force_overlaps_topk_slots():
    """force_begin+force_end == 16: output is exactly those pages, sorted."""
    torch.manual_seed(8)
    dev = torch.device("cuda")
    h, k_tiles, t, nvp, fb, fe = 3, 128, 4, 80, 9, 7
    max_score = torch.randn(h, k_tiles, t, device=dev, dtype=torch.float32)
    max_score[:, nvp:, :] = float("-inf")
    max_score[:, :fb, :] = -1e10
    max_score[:, nvp - fe : nvp, :] = -1e10
    got = sparse_topk_select(
        max_score, 16, num_valid_pages=nvp, force_begin_blocks=fb, force_end_blocks=fe
    )
    expect = list(range(fb)) + list(range(nvp - fe, nvp))
    cpu = got.cpu()
    for qi in range(t):
        for hi in range(h):
            assert cpu[qi, hi].tolist() == expect, (
                f"[FAIL] force-all-16 (t={qi},h={hi}): {cpu[qi, hi].tolist()} != {expect}"
            )
    print("  [PASS] force 9+7=16 fills the row exactly")


def test_stage1_to_stage2():
    """Stage1 max_score → Stage2: contract + score multiset."""
    if not msa_gfx938_available():
        return
    device = "cuda:0"
    torch.manual_seed(42)
    h_q, h_k, d = 8, 8, 128
    qo_lens = [1, 4]
    kv_lens = [512, 1024]
    q = torch.randn(sum(qo_lens), h_q, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(sum(kv_lens), h_k, d, device=device, dtype=torch.bfloat16)
    qo_t = torch.tensor(qo_lens, dtype=torch.int32, device=device)
    kv_t = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    ms = msa.msa128_stage1_page_max(q, k, qo_t, kv_t, causal=True, is_prefill=True)
    nvp = math.ceil(max(kv_lens) / 128)
    got = sparse_topk_select(ms, 16, num_valid_pages=nvp)
    assert got.shape == (sum(qo_lens), h_q, 16)
    assert_row_contract(got, nvp)
    ok, max_diff, n_inf = verify_topk_selection(ms, got, 16)
    assert ok, f"[FAIL] stage1→2 max_diff={max_diff} inf={n_inf}"
    print(
        f"  [PASS] stage1→2 shape={tuple(got.shape)} nvp={nvp} "
        f"max_k_tiles={ms.shape[1]} max_diff={max_diff:.3e}"
    )


if __name__ == "__main__":
    print("=== MSA Stage2 topk (gfx938) ===")
    test_identity_short_k()
    test_identity_edges()
    test_forced_zero_is_noop()
    test_forced_blocks()
    test_forced_blocks(force_begin=1, force_end=0, seed=10)
    test_forced_blocks(force_begin=0, force_end=5, seed=20)
    test_forced_blocks(force_begin=8, force_end=8, seed=30)
    test_forced_ascending_order()
    test_forced_with_xor_fast_path()
    test_forced_large_k()
    test_force_overlaps_topk_slots()
    test_verify_topk_no_force()
    test_clamp_invalid_pages()
    test_nvp_less_than_topk()
    test_default_nvp_is_max_k_tiles()
    test_preallocated_output()
    test_all_equal_live_pages()
    test_unique_matches_ref()
    test_score_multiset_sweep()
    test_stage1_to_stage2()
    print("\nAll Stage2 tests PASSED!")
    sys.exit(0)
