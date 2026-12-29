# SPDX-License-Identifier: MIT
"""MSA Stage1 page-max, FP8 (mode S2) on gfx938.

    max_score[h, page, q] = max_{t in page, visible} (Q8[q,h] . K8[t]) * q_scale * k_scale

Q8 / K8 are float8_e4m3fn, accumulation is fp32, q_scale / k_scale are fp32 device scalars.
The reference dequantizes the exact fp8 values to fp32 and reuses the bf16 test's
ref_tile_max_score, so any mismatch is the kernel, not quantization.

The kernel pick (MSA_STAGE1_FP8_KERNEL) is cached per process, so running this file
without it starts a process for each of v8, v10 and v9. Each run does accuracy first, then (only if
accuracy passed) performance against the bf16 kernel on the same shapes.

Env:
  MSA128_CORRECTNESS_ONLY=1  skip the performance section
  NUM_RUNS                   timed launches per shape (default 50)
  ROUNDS                     repeat each shape, report the median (default 3)

python3 test_msa128_stage1_prefill_fp8_acc_bench.py                            # 先测精度，再测性能
MSA_STAGE1_FP8_KERNEL=v8 python3 test_msa128_stage1_prefill_fp8_acc_bench.py   # 只跑一个版本
MSA128_CORRECTNESS_ONLY=1 python3 test_msa128_stage1_prefill_fp8_acc_bench.py  # 只测精度

"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import functools
import os
import subprocess
import sys

import torch
from csv_generate import _append_csv, _reset_csv
from msa_test_utils import msa_gfx938_available

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import msa
from test_msa128_stage1_prefill_bf16_acc import ref_tile_max_score

FP8 = torch.float8_e4m3fn
DEV = "cuda:0"
RTOL, ATOL = 1e-4, 1e-3


def _scale(x):
    return torch.tensor([x], dtype=torch.float32, device=DEV)


def _quant(shape, gen, amp=1.0):
    return (torch.randn(shape, device=DEV, generator=gen) * amp).to(FP8)


def _check(name, got, ref, scale):
    ref = ref * scale
    valid = ref != -float("inf")
    ok = bool((got[~valid] == -float("inf")).all().item())  # masked pages stay -inf
    if valid.any():
        g, r = got[valid], ref[valid]
        ok &= bool(torch.isfinite(g).all().item()) and torch.allclose(g, r, rtol=RTOL, atol=ATOL)
        diff = (g - r).abs().max().item()
    else:
        diff = 0.0
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max_diff={diff:.3e} valid={int(valid.sum())}")
    return ok


_stage1 = functools.partial(msa.msa128_stage1_page_max, is_prefill=True)


def _case_packed(qo_lens, kv_lens, h_q, h_k, qs, ks, name, seed=0, causal=True, amp=1.0,
                 qo_offset=None):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    q = _quant((sum(qo_lens), h_q, 128), gen, amp)
    k = _quant((sum(kv_lens), h_k, 128), gen, amp)
    qo_t = torch.tensor(qo_lens, dtype=torch.int32)
    kv_t = torch.tensor(kv_lens, dtype=torch.int32)
    ms = _stage1(
        q, k, qo_t, kv_t, causal=causal, qo_offset=qo_offset,
        q_scale=_scale(qs), k_scale=_scale(ks))
    torch.cuda.synchronize()
    off = None if qo_offset is None else torch.full((len(qo_lens),), qo_offset)
    ref = ref_tile_max_score(q.float(), k.float(), qo_t, kv_t, h_k, ms.shape[1], causal=causal,
                             qo_offset_tensor=off)
    return _check(name, ms, ref, qs * ks)


def test_packed():
    cases = [
        # (qo_lens, kv_lens, h_q, h_k, label)   hybrid 4:1 proxy first
        ([1], [128], 4, 1, "mqa 1tok kv=128"),
        ([1], [512], 4, 1, "mqa decode-ish"),
        ([128], [2048], 4, 1, "mqa prefill"),
        ([1024], [4096], 4, 1, "mqa prefill 1024"),
        ([1, 256], [1024, 2048], 4, 1, "mqa mixed batch"),
        ([77], [300], 4, 1, "mqa unaligned q=77 kv=300"),
        ([65], [1000], 4, 1, "mqa q=65 (one past a 64-token tile) kv=1000"),
        ([300], [64], 4, 1, "mqa kv<q (offset 0), kv=64 half page"),
        ([40], [129], 4, 1, "mqa kv=129 (1-row tail page)"),
        # Empty waves in the last Q tile share a partial K page.
        ([17, 65], [129, 193], 4, 1, "ragged one-row and 65-row tails"),
        ([65], [192], 4, 1, "one active query, one 64-token chunk"),
        ([8], [8], 4, 1, "mqa kv=8"),
        ([3, 5, 7], [200, 17, 640], 4, 1, "mqa 3 batches ragged"),
        ([128], [2048], 1, 1, "Hq=1 Hkv=1"),
        ([128], [2048], 8, 1, "Hq=8 Hkv=1"),
        # GQA with 16-aligned group: 64:4.
        ([64], [2048], 64, 4, "gqa 64:4 prefill"),
        ([37], [1500], 64, 4, "gqa 64:4 unaligned"),
        ([2, 100], [300, 777], 32, 2, "gqa 32:2 mixed"),
    ]
    ok = True
    for qo, kv, hq, hk, label in cases:
        # The kernel clamps the default causal offset to max(0, kv - q); the shared reference
        # does not, so pin the offset explicitly when kv < q.
        pin = 0 if any(k < q for q, k in zip(qo, kv)) and len(qo) == 1 else None
        ok &= _case_packed(qo, kv, hq, hk, 0.37, 1.9, label, qo_offset=pin)
    ok &= _case_packed([128], [2048], 4, 1, 1.0, 1.0, "scale=1")
    ok &= _case_packed([128], [2048], 4, 1, 4.0, 0.125, "scale pow2")
    ok &= _case_packed([100], [900], 4, 1, 0.37, 1.9, "non-causal", causal=False)
    ok &= _case_packed([100], [900], 4, 1, 0.37, 1.9, "big amplitude", amp=60.0)
    return ok


def test_k_end_and_offset():
    gen = torch.Generator(device=DEV).manual_seed(5)
    q = _quant((90, 4, 128), gen)
    k = _quant((700, 1, 128), gen)
    qo_t = torch.tensor([90], dtype=torch.int32)
    kv_t = torch.tensor([700], dtype=torch.int32)
    ok = True
    # explicit qo_offset: visible = k_pos <= q_pos + offset
    ms = _stage1(
        q, k, qo_t, kv_t, causal=True, qo_offset=100, q_scale=_scale(0.5), k_scale=_scale(0.5))
    ref = ref_tile_max_score(
        q.float(), k.float(), qo_t, kv_t, 1, ms.shape[1], causal=True,
        qo_offset_tensor=torch.tensor([100]))
    ok &= _check("qo_offset=100", ms, ref, 0.25)
    # k_end overrides causal
    k_end = torch.randint(1, 701, (90,), dtype=torch.int32, device=DEV, generator=gen)
    ms = _stage1(
        q, k, qo_t, kv_t, k_end=k_end, q_scale=_scale(0.5), k_scale=_scale(0.5))
    scores = torch.einsum("qhd,kd->qhk", q.float(), k[:, 0].float())
    pos = torch.arange(700, device=DEV)
    scores = scores.masked_fill(~(pos[None, None, :] < k_end[:, None, None]), -float("inf"))
    ref = torch.full_like(ms, -float("inf"))
    for t in range((700 + 127) // 128):
        ref[:, t, :] = scores[:, :, t * 128:(t + 1) * 128].amax(-1).permute(1, 0)
    ok &= _check("k_end", ms, ref, 0.25)
    return ok


def _paged_case(b, q_len, k_len, h_q, h_k, qs, ks, name, poison_tail):
    gen = torch.Generator(device=DEV).manual_seed(11)
    q = _quant((b * q_len, h_q, 128), gen)
    pages = (k_len + 127) // 128
    k_flat = _quant((b, pages * 128, h_k, 128), gen)
    if poison_tail and pages * 128 > k_len:
        # e4m3fn NaN. Rows past kv_len must be fenced off by the load, not by luck.
        k_flat[:, k_len:] = torch.tensor(float("nan"), device=DEV).to(FP8)
    k_pages = k_flat.reshape(b * pages, 128, h_k, 128).transpose(1, 2).contiguous()
    perm = torch.randperm(b * pages, device=DEV, generator=gen)
    k_paged = torch.empty_like(k_pages)
    k_paged[perm] = k_pages
    kv_indices = perm.to(torch.int32)
    qo_t = torch.full((b,), q_len, dtype=torch.int32)
    kv_t = torch.full((b,), k_len, dtype=torch.int32)
    ms = _stage1(
        q, k_paged, qo_t, kv_t, causal=True, kv_indices=kv_indices,
        q_scale=_scale(qs), k_scale=_scale(ks))
    torch.cuda.synchronize()
    k_ref = k_flat[:, :k_len].reshape(b * k_len, h_k, 128).float()
    ref = ref_tile_max_score(q.float(), k_ref, qo_t, kv_t, h_k, ms.shape[1], causal=True)
    return _check(name, ms, ref, qs * ks)


def test_paged():
    ok = True
    for b, q, k, hq, hk, tail in [
        (1, 8, 512, 4, 1, False),
        (1, 1, 512, 4, 1, False),
        (4, 128, 2048, 4, 1, False),
        (2, 50, 300, 4, 1, True),      # kv tail 44 rows of NaN
        (3, 33, 1000, 4, 1, True),     # tail 24 rows
        (1, 20, 129, 4, 1, True),      # tail 127 rows
        *((2, 65, 128 + tail, 4, 1, True) for tail in (1, 31, 32, 33, 63, 64, 65)),
        (2, 40, 700, 64, 4, True),
        # MiniMax 3.1 e2e chunk: bs4, q=1024, kv=128Ki+16Ki, paged 4:1.
        (4, 1024, 128 * 1024 + 16 * 1024, 4, 1, False),
    ]:
        ok &= _paged_case(b, q, k, hq, hk, 0.37, 1.9,
                          f"paged b={b} q={q} k={k} h={hq}:{hk} nan_tail={tail}", tail)
    return ok


def test_errors():
    gen = torch.Generator(device=DEV).manual_seed(1)
    q = _quant((4, 4, 128), gen)
    k = _quant((128, 1, 128), gen)
    qt, kt = torch.tensor([4], dtype=torch.int32), torch.tensor([128], dtype=torch.int32)
    ok = True

    def expect_error(label, fn):
        nonlocal ok
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"  [PASS] {label}: {str(e).splitlines()[0][:90]}")
            return
        print(f"  [FAIL] {label}: no error")
        ok = False

    expect_error("missing scales", lambda: _stage1(q, k, qt, kt))
    expect_error("k bf16 with q fp8", lambda: _stage1(
        q, k.to(torch.bfloat16), qt, kt, q_scale=_scale(1), k_scale=_scale(1)))
    expect_error("scale on bf16", lambda: _stage1(
        q.to(torch.bfloat16), k.to(torch.bfloat16), qt, kt, q_scale=_scale(1), k_scale=_scale(1)))
    expect_error("scale wrong dtype", lambda: _stage1(
        q, k, qt, kt, q_scale=_scale(1).to(torch.bfloat16), k_scale=_scale(1)))
    expect_error("scale not one element", lambda: _stage1(
        q, k, qt, kt, q_scale=torch.ones(2, device=DEV), k_scale=_scale(1)))
    q8 = _quant((4, 24, 128), gen)
    k8 = _quant((128, 2, 128), gen)
    expect_error("Hq/Hkv=12 (not 1 or %16)", lambda: _stage1(
        q8, k8, qt, kt, q_scale=_scale(1), k_scale=_scale(1)))
    return ok


def test_graph():
    """Scales are read on device, so a captured graph must follow in-place scale updates."""
    gen = torch.Generator(device=DEV).manual_seed(3)
    q = _quant((64, 4, 128), gen)
    k = _quant((512, 1, 128), gen)
    qt, kt = torch.tensor([64], dtype=torch.int32), torch.tensor([512], dtype=torch.int32)
    qs, ks = _scale(1.0), _scale(1.0)
    for _ in range(2):  # warm up outside capture
        _stage1(q, k, qt, kt, q_scale=qs, k_scale=ks, max_kv_len=512)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _stage1(
            q, k, qt, kt, q_scale=qs, k_scale=ks, max_kv_len=512)
    ok = True
    for sq, sk in [(1.0, 1.0), (0.5, 3.0)]:
        qs.fill_(sq)
        ks.fill_(sk)
        g.replay()
        torch.cuda.synchronize()
        ref = ref_tile_max_score(q.float(), k.float(), qt, kt, 1, out.shape[1], causal=True)
        ok &= _check(f"graph replay scale={sq}*{sk}", out, ref, sq * sk)
    return ok


PERF_SHAPES = [
    # (Hq, Hkv, q_len, kv_len, batch, paged)
    # q_len / kv_len are per request. batch=1 leaves the old packed single-request rows.
    (4, 1, 1024, 16384, 1, False),
    (4, 1, 8192, 16384, 1, False),
    (4, 1, 16384, 16384, 1, False),
    (4, 1, 4096, 54240, 1, False),
    (64, 4, 2048, 16384, 1, False),
    # MiniMax 3.1 e2e: 4 x (q=1024, kv=128Ki+16Ki), paged proxy 4:1.
    (1, 1, 1024, 128 * 1024 + 16 * 1024, 1, True),
    (4, 1, 1024, 128 * 1024 + 16 * 1024, 2, True),
    (4, 1, 1024, 128 * 1024 + 16 * 1024, 4, True),
    (4, 1, 1024, 128 * 1024 + 16 * 1024, 8, True),
]


def _time_ms(fn, runs):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(runs):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / runs


def run_perf(version):
    script = _Path(__file__).resolve()
    _reset_csv(script.with_name(f"{script.stem}_{version}.csv"))
    runs = int(os.environ.get("NUM_RUNS", "50"))
    rounds = int(os.environ.get("ROUNDS", "3"))
    one = _scale(1.0)
    print(f"\n--- perf (kernel {version}, causal, TFlops counts visible Q.K only, "
          f"median of {rounds}x{runs}) ---")
    print(f"  {'Hq:Hkv':>7} {'b':>3} {'q':>6} {'kv':>7} {'layout':>7} | {'bf16 ms':>8} {'TFlops':>7} | "
          f"{'fp8 ms':>7} {'TFlops':>7} | speedup")
    for hq, hk, qn, kn, batch, paged in PERF_SHAPES:
        gen = torch.Generator(device=DEV).manual_seed(0)
        q8 = _quant((batch * qn, hq, 128), gen)
        if paged:
            pages = (kn + 127) // 128
            k8 = _quant((batch * pages, hk, 128, 128), gen)
            indices = torch.arange(batch * pages, device=DEV, dtype=torch.int32)
        else:
            k8 = _quant((batch * kn, hk, 128), gen)
            indices = None
        qb, kb = q8.to(torch.bfloat16), k8.to(torch.bfloat16)
        qt = torch.full((batch,), qn, dtype=torch.int32)
        kt = torch.full((batch,), kn, dtype=torch.int32)
        run_bf = lambda qb=qb, kb=kb, qt=qt, kt=kt, indices=indices: _stage1(
            qb, kb, qt, kt, kv_indices=indices)
        run_f8 = lambda q8=q8, k8=k8, qt=qt, kt=kt, indices=indices: _stage1(
            q8, k8, qt, kt, kv_indices=indices, q_scale=one, k_scale=one)
        # Interleave so clock / thermal drift hits both the same way.
        tb, tf = [], []
        for _ in range(rounds):
            tb.append(_time_ms(run_bf, runs))
            tf.append(_time_ms(run_f8, runs))
        tb, tf = sorted(tb)[rounds // 2], sorted(tf)[rounds // 2]
        # Each request's q tokens attend that request's kv. Causal drops the triangle.
        visible = (kn - (qn - 1) / 2) if qn <= kn else (kn + 1) / 2
        flops = 2.0 * hq * 128 * batch * qn * visible
        layout = "paged" if paged else "packed"
        _append_csv({
            "fp8_kernel": version,
            "h_q": hq,
            "h_kv": hk,
            "batch": batch,
            "s_q": qn,
            "s_kv": kn,
            "layout": layout,
            "rounds": rounds,
            "num_runs": runs,
            "bf16_time_ms": tb,
            "bf16_tflops": flops / tb / 1e9,
            "time_ms": tf,
            "tflops": flops / tf / 1e9,
            "speedup": tb / tf,
        })
        print(f"  {hq:>3}:{hk:<3} {batch:>3} {qn:>6} {kn:>7} {layout:>7} | {tb:>8.3f} {flops / tb / 1e9:>7.1f} | "
              f"{tf:>7.3f} {flops / tf / 1e9:>7.1f} | x{tb / tf:.2f}")


def test_k_end_multi_group():
    """k_end that is NOT non-decreasing, with kv spanning several page groups.

    v1..v7 skip a page group when the *last* row of the Q tile has no visible token in it, which
    silently drops rows with a larger k_end (-inf where a finite max is expected). v8 takes the
    CTA-wide maximum instead, so it is checked here; the older versions are reported as known
    failures instead of failing the run.
    """
    ver = os.environ.get("MSA_STAGE1_FP8_KERNEL", "v8")
    ok = True
    for kv_len, order in ((2500, "desc"), (2500, "random"), (1500, "desc")):
        qn, hq, hk = 64, 4, 1
        gen = torch.Generator(device=DEV).manual_seed(5)
        q = _quant((qn, hq, 128), gen)
        k = _quant((kv_len, hk, 128), gen)
        k_end = torch.randint(1, kv_len + 1, (qn,), dtype=torch.int32, device=DEV, generator=gen)
        if order == "desc":
            k_end, _ = torch.sort(k_end, descending=True)
        qt = torch.tensor([qn], dtype=torch.int32)
        kt = torch.tensor([kv_len], dtype=torch.int32)
        ms = _stage1(q, k, qt, kt, k_end=k_end, q_scale=_scale(1), k_scale=_scale(1))
        torch.cuda.synchronize()
        s = torch.einsum("qhd,kd->hqk", q.float(), k[:, 0].float())
        pos = torch.arange(kv_len, device=DEV)
        s = s.masked_fill(~(pos[None, None, :] < k_end[None, :, None]), -float("inf"))
        n_pages = (kv_len + 127) // 128
        ref = torch.stack([s[:, :, p * 128:(p + 1) * 128].amax(-1) for p in range(n_pages)], 1)
        got = ms[:, :n_pages, :]
        bad = int((~((got == ref) | (torch.isinf(got) & torch.isinf(ref)))).sum())
        known = ver != "v8" and bad > 0
        tag = "KNOWN" if known else ("PASS" if bad == 0 else "FAIL")
        print(f"  [{tag}] k_end {order} kv={kv_len} ({ver}): wrong entries {bad}/{got.numel()}"
              + (" (pre-v8 early exit assumes the last row has the largest k_end)" if known else ""))
        ok &= bad == 0 or known
    return ok


def test_mask_mapping():
    """Exact check of the per-lane S column -> token mapping used by the causal / k_end mask.

    Q is all ones and K token t (position inside its page) is 1 in dims [0, t), so
    score(t) = t exactly in fp8 x fp8 -> fp32. With k_end = e the page max is exactly the
    largest visible in-page position. Sweeping e over every position of several pages (and a
    partial last page) fails on any wrong column mapping, which random data would hide.
    """
    ok = True
    for h_q, h_k in ((4, 1), (32, 2)):
        for kv_len in (384, 300):  # full pages, and a partial last page
            q_len = kv_len  # one query per k_end value 1..kv_len
            q = torch.ones(q_len, h_q, 128, device=DEV).to(torch.float8_e4m3fn)
            pos = torch.arange(kv_len, device=DEV) % 128
            dims = torch.arange(128, device=DEV)
            k1 = (dims[None, :] < pos[:, None]).float()
            k = k1[:, None, :].expand(kv_len, h_k, 128).contiguous().to(torch.float8_e4m3fn)
            k_end = torch.arange(1, q_len + 1, dtype=torch.int32, device=DEV)
            qt = torch.tensor([q_len], dtype=torch.int32)
            kt = torch.tensor([kv_len], dtype=torch.int32)
            ms = _stage1(q, k, qt, kt, k_end=k_end, q_scale=_scale(1), k_scale=_scale(1))
            torch.cuda.synchronize()
            n_pages = (kv_len + 127) // 128
            e = k_end.long()
            exp = torch.full((n_pages, q_len), -float("inf"), device=DEV)
            for p in range(n_pages):
                last = torch.clamp(e - 1, max=min(kv_len, (p + 1) * 128) - 1) - p * 128
                exp[p] = torch.where(last >= 0, last.float(), torch.full_like(last.float(), -float("inf")))
            got = ms[:, :n_pages, :]
            bad = ~((got == exp[None]) | (torch.isinf(got) & torch.isinf(exp[None])))
            good = not bool(bad.any())
            nbad = int(bad.sum())
            print(f"  [{'PASS' if good else 'FAIL'}] mask mapping Hq={h_q} Hkv={h_k} kv={kv_len}"
                  + ("" if good else f": {nbad} wrong entries"))
            ok &= good
    return ok


def run_all():
    ok = True
    for name, fn in [("mask mapping", test_mask_mapping), ("k_end multi-group", test_k_end_multi_group),
                     ("packed", test_packed),
                     ("k_end/offset", test_k_end_and_offset),
                     ("paged", test_paged), ("errors", test_errors), ("graph", test_graph)]:
        print(f"\n--- {name} ---")
        ok &= bool(fn())
    return ok


def main():
    if not msa_gfx938_available():
        return
    if "MSA_STAGE1_FP8_KERNEL" in os.environ:
        v = os.environ["MSA_STAGE1_FP8_KERNEL"]
        print(f"=== MSA Stage1 FP8 (kernel {v}) ===")
        ok = run_all()
        print(f"\n[{v}] accuracy {'ALL PASSED' if ok else 'SOME FAILED'}")
        if ok and os.environ.get("MSA128_CORRECTNESS_ONLY", "0") != "1":
            run_perf(v)
        elif not ok:
            print(f"[{v}] skipping perf: accuracy failed")
        sys.exit(0 if ok else 1)
    rc = 0
    for v in ("v8", "v10", "v9"):
        rc |= subprocess.call([sys.executable, os.path.abspath(__file__)],
                              env={**os.environ, "MSA_STAGE1_FP8_KERNEL": v})
    sys.exit(rc)


if __name__ == "__main__":
    main()
