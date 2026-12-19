"""Prefill 64:4 FP8 vs torch (Mode C + scalar scale), then TFlops / TBps.

Correctness shapes match the BF16 prefill UT, plus the FP8 boundary cases
(scale, NaN tail, partial page, causal half-group, full mask).
Indices stay a contiguous 32-token prefix: that is what MLS loads.
BF16's random topk and all-slots-equal-to-0 are not legal FP8 index patterns.
Performance shapes match the BF16 prefill UT, including the 433920 serving KV.

Usage (run from anywhere; card comes from HIP_VISIBLE_DEVICES):
  python3 test_msa128_fp8_prefill.py                      # correctness, then perf of default kernel (v2/2)
  MSA128_CORRECTNESS_ONLY=1 python3 test_msa128_fp8_prefill.py
  MSA128_FP8_PREFILL_KERNEL=v1 python3 test_msa128_fp8_prefill.py          # correctness + perf of v1
  MSA128_FP8_PREFILL_KERNEL=v2 MSA128_FP8_PREFILL_SLOTS=4 python3 ...      # v2 with 4 slots
  PERF_CONFIGS=v1,v2/2,v2/3,v2/4 ROUNDS=3 python3 test_msa128_fp8_prefill.py   # A/B table
Env:
  MSA128_FP8_PREFILL_KERNEL  v1 | v2 (default v2)        -- used for correctness
  MSA128_FP8_PREFILL_SLOTS   2 | 3 | 4 (default 2)        -- v2 LDS ring slots per warp
  PERF_CONFIGS               comma list of v1 / v2/N; perf only, interleaved per round
  ROUNDS                     perf rounds (default 1); table shows median (min..max)
  NUM_RUNS                   launches per shape timed by kineto (default 30)
  NO_COOLDOWN=1              drop the 0.3 s sleep between shapes
MSA128_CORRECTNESS_ONLY=1 skips the performance section.
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import math
import os
import sys
import time


import torch
from csv_generate import _append_csv, _reset_csv
from msa_test_utils import msa_gfx938_available
import kernelkit as kk
import rich.console
import rich.table

FP8 = torch.float8_e4m3fn
H_Q, H_KV, D, TOPK = 64, 4, 128, 2048
NGROUPS = H_Q // H_KV
PREFILL_KERNEL = "msa_prefill_nopage_64_h4bt_n32_fp8"


def _ref_online(scores, v, p_s, v_s):
    """scores [..., ntok], v [ntok, D]. Same running-max rule as the token loop."""
    block = 128
    lead = scores.shape[:-1]
    acc = torch.zeros(*lead, D, dtype=torch.float32, device=scores.device)
    row_max = torch.full((*lead, 1), float("-inf"), device=scores.device)
    row_sum = torch.zeros(*lead, 1, dtype=torch.float32, device=scores.device)
    ntok = scores.shape[-1]
    for b0 in range(0, ntok, block):
        s_blk = scores[..., b0:b0 + block]
        v_blk = v[b0:b0 + block]
        m_blk = s_blk.amax(dim=-1, keepdim=True)
        m_new = torch.maximum(row_max, m_blk)
        m_new = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
        scale = torch.exp(row_max - m_new)
        scale = torch.where(torch.isfinite(row_max), scale, torch.zeros_like(scale))
        acc = acc * scale
        row_sum = row_sum * scale
        p_hat = torch.exp(s_blk - m_new)
        p_hat = torch.where(torch.isfinite(p_hat), p_hat, torch.zeros_like(p_hat))
        row_sum = row_sum + p_hat.sum(dim=-1, keepdim=True)
        p8 = (p_hat * p_s).to(FP8).float()
        acc = acc + torch.matmul(p8, v_blk)
        row_max = m_new
    inv = torch.where(row_sum > 0, (v_s / p_s) / row_sum, torch.zeros_like(row_sum))
    out = acc * inv
    safe_sum = row_sum.squeeze(-1).clamp(min=0)
    lse = torch.where(
        safe_sum > 0,
        row_max.squeeze(-1) + torch.log(safe_sum),
        torch.full(lead, float("-inf"), device=scores.device),
    )
    return out, lse


def ref_fp8_prefill(q8, k8, v8, indices, sm_scale, q_s, k_s, v_s, p_s):
    s_q = q8.shape[0]
    s_kv = k8.shape[0]
    qf = q8.float()
    kf = k8.float()
    vf = v8.float()
    # One index row per kv head, shared by every query token. One GEMM per head.
    if bool((indices == indices[:1]).all()):
        out = torch.empty(s_q, H_Q, D, dtype=torch.float32, device=q8.device)
        lse = torch.empty(s_q, H_Q, dtype=torch.float32, device=q8.device)
        for hkv in range(H_KV):
            heads = slice(hkv * NGROUPS, (hkv + 1) * NGROUPS)
            idx = indices[0, hkv]
            valid = (idx >= 0) & (idx < s_kv)
            gathered_k = kf[idx.clamp(min=0), hkv]
            gathered_v = vf[idx.clamp(min=0), hkv]
            scores = torch.matmul(qf[:, heads], gathered_k.T) * (sm_scale * q_s * k_s)
            scores = scores.masked_fill(~valid.view(1, 1, -1), float("-inf"))
            o_h, l_h = _ref_online(scores, gathered_v, p_s, v_s)
            out[:, heads] = o_h
            lse[:, heads] = l_h
        return out, lse

    out = torch.zeros(s_q, H_Q, D, dtype=torch.float32, device=q8.device)
    lse = torch.zeros(s_q, H_Q, dtype=torch.float32, device=q8.device)
    for t in range(s_q):
        for hkv in range(H_KV):
            heads = slice(hkv * NGROUPS, (hkv + 1) * NGROUPS)
            idx = indices[t, hkv]
            valid = (idx >= 0) & (idx < s_kv)
            gathered_k = kf[idx.clamp(min=0), hkv]
            gathered_v = vf[idx.clamp(min=0), hkv]
            scores = torch.matmul(qf[t, heads], gathered_k.T) * (sm_scale * q_s * k_s)
            scores = scores.masked_fill(~valid[None, :], float("-inf"))
            o_h, l_h = _ref_online(scores, gathered_v, p_s, v_s)
            out[t, heads] = o_h
            lse[t, heads] = l_h
    return out, lse


def prefix_indices(s_q, s_kv, n_valid, device):
    indices = torch.full((s_q, H_KV, TOPK), -1, dtype=torch.int32, device=device)
    span = min(n_valid, s_kv, TOPK)
    if span > 0:
        indices[:, :, :span] = torch.arange(span, device=device)
    return indices


def paged_indices(s_q, s_kv, valid_pages, last_page_n, device):
    """Expand-like: 16 slots x 128; missing pages stay -1; last page may be a prefix."""
    indices = torch.full((s_q, H_KV, TOPK), -1, dtype=torch.int32, device=device)
    for t in range(s_q):
        for h in range(H_KV):
            for slot, phys in enumerate(valid_pages):
                n = 128 if slot < len(valid_pages) - 1 else last_page_n
                base = phys * 128
                n = max(0, min(n, max(0, s_kv - base), 128))
                if n > 0:
                    indices[t, h, slot * 128:slot * 128 + n] = torch.arange(
                        base, base + n, device=device)
    return indices


def causal_prefix_indices(s_q, s_kv, n_valid_per_token, device):
    indices = torch.full((s_q, H_KV, TOPK), -1, dtype=torch.int32, device=device)
    for t in range(s_q):
        span = min(n_valid_per_token[t], s_kv, TOPK)
        if span > 0:
            ar = torch.arange(span, device=device)
            for h in range(H_KV):
                indices[t, h, :span] = ar
    return indices


def random_prefix_indices(s_q, s_kv, device, seed=7, full_ratio=0.6):
    """16 random pages per (token, kv_head); each 32-token group keeps a random
    valid prefix (full with prob full_ratio, else 0..32, 0 = all -1)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_pages = s_kv // 128
    pages = torch.stack([torch.randperm(n_pages, generator=gen)[:16] for _ in range(s_q * H_KV)])
    idx = (pages.view(s_q, H_KV, 16, 1) * 128 + torch.arange(128)).view(s_q, H_KV, 64, 32)
    nv = torch.randint(0, 33, (s_q, H_KV, 64, 1), generator=gen)
    nv = torch.where(torch.rand(nv.shape, generator=gen) < full_ratio, torch.full_like(nv, 32), nv)
    idx = torch.where(torch.arange(32) < nv, idx, torch.full_like(idx, -1))
    return idx.reshape(s_q, H_KV, TOPK).int().to(device)


def _fp8_randn(rows, rest, gen, device, scale=1.5):
    out = torch.empty(rows, *rest, dtype=FP8, device=device)
    step = 8192
    for i in range(0, rows, step):
        n = min(step, rows - i)
        out[i:i + n] = (torch.randn(n, *rest, generator=gen) * scale).to(FP8).to(device)
    return out


def run_case(name, s_q, s_kv, indices, nan_from, q_s, k_s, v_s, p_s, seed,
             expect_o_zero=False):
    from msa import flash_mla_sparse_fwd

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = _fp8_randn(s_q, (H_Q, D), gen, device)
    k = _fp8_randn(s_kv, (H_KV, D), gen, device)
    v = _fp8_randn(s_kv, (H_KV, D), gen, device)
    if nan_from is not None and 0 <= nan_from < s_kv:
        k[nan_from:] = 0x7F
        v[nan_from:] = 0x7F
    sm_scale = D ** -0.5
    q_scale = torch.tensor([q_s], dtype=torch.float32, device=device)
    k_scale = torch.tensor([k_s], dtype=torch.float32, device=device)
    v_scale = torch.tensor([v_s], dtype=torch.float32, device=device)
    p_scale = torch.tensor([p_s], dtype=torch.float32, device=device)
    out, _, lse = flash_mla_sparse_fwd(
        q, k, indices, sm_scale=sm_scale, d_v=D, v=v,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    ref_o, ref_lse = ref_fp8_prefill(q, k, v, indices, sm_scale, q_s, k_s, v_s, p_s)
    o_err = (out.float() - ref_o).abs().max().item()
    lse_err = (lse - ref_lse).abs().max().item()
    finite = bool(torch.isfinite(out.float()).all())
    ref_max = max(1e-6, ref_o.abs().max().item())
    o_rel = o_err / ref_max
    o_tol = 5e-2
    lse_ok = (not torch.isfinite(ref_lse).any()) or lse_err <= 1e-4
    if expect_o_zero:
        o_ok = (out.float().abs().max().item() == 0.0) and (not torch.isfinite(lse).any())
        ok = finite and o_ok
    else:
        ok = finite and o_rel <= o_tol and lse_ok
    print(f"[{name}] O max_abs_err={o_err:.3e} rel={o_rel:.3e} ref_max={ref_max:.3e} "
          f"LSE max_abs_err={lse_err:.3e} finite={finite} ok={ok}")
    return ok


def flops_and_bytes(s_q, indices, s_kv):
    """FLOP counts every topk slot. Bytes: Q fp8, O bf16, gathered K/V fp8."""
    valid = (indices >= 0) & (indices < s_kv)
    n_valid = int(valid.sum().item())
    flop = 2 * s_q * H_Q * TOPK * (D + D)
    nbytes = n_valid * (D + D) * 1 + s_q * H_Q * D * 1 + s_q * H_Q * D * 2
    return flop, nbytes


def run_perf(s_q, s_kv, num_runs=10):
    from msa import flash_mla_sparse_fwd

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(s_q * 100000 + s_kv)
    q = _fp8_randn(s_q, (H_Q, D), gen, device, scale=1.0)
    k = _fp8_randn(s_kv, (H_KV, D), gen, device, scale=1.0)
    v = _fp8_randn(s_kv, (H_KV, D), gen, device, scale=1.0)
    indices = prefix_indices(s_q, s_kv, TOPK, device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    sm_scale = D ** -0.5

    def launch():
        return flash_mla_sparse_fwd(
            q, k, indices, sm_scale=sm_scale, d_v=D, v=v,
            q_scale=scale, k_scale=scale, v_scale=scale, p_scale=scale,
        )

    flop, nbytes = flops_and_bytes(s_q, indices, s_kv)
    bench = kk.bench_kineto(launch, num_tests=num_runs)
    kernel_s = bench.get_kernel_time(PREFILL_KERNEL)
    tflops = flop / kernel_s / 1e12
    tbps = nbytes / kernel_s / 1e12
    time_us = kernel_s * 1e6
    print(
        f"Prefill FP8  {PREFILL_KERNEL}:  {time_us:7.1f} us, "
        f"{tflops:6.1f} TFlops, {tbps:5.2f} TBps  "
        f"(s_q={s_q} s_kv={s_kv} topk={TOPK})"
    )
    return time_us, tflops, tbps


def geomean(values):
    if not values:
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def correctness_only():
    return os.environ.get("MSA128_CORRECTNESS_ONLY", "").lower() in ["1", "true", "yes", "y"]


def median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# dispatch.h reads these two env vars on every launch, so switching them in
# this process is enough; no rebuild, no subprocess.
def kernel_config_tag():
    ver = os.environ.get("MSA128_FP8_PREFILL_KERNEL", "") or "v2"
    if ver in ("v1", "1"):
        return "v1"
    return f"v2/{os.environ.get('MSA128_FP8_PREFILL_SLOTS', '') or '2'}"


def set_kernel_config(cfg):
    """cfg: 'v1' | 'v2' | 'v2/2' | 'v2/3' | 'v2/4'."""
    ver, _, slots = cfg.partition("/")
    os.environ["MSA128_FP8_PREFILL_KERNEL"] = ver
    if slots:
        os.environ["MSA128_FP8_PREFILL_SLOTS"] = slots
    else:
        os.environ.pop("MSA128_FP8_PREFILL_SLOTS", None)


def perf_configs():
    """PERF_CONFIGS=v1,v2/2,v2/3 runs an A/B; unset = whatever the env selects."""
    env = os.environ.get("PERF_CONFIGS", "").strip()
    if not env:
        return [kernel_config_tag()]
    return [c.strip() for c in env.split(",") if c.strip()]


def main():
    if not msa_gfx938_available():
        return
    device = torch.device("cuda")
    results = {}

    results["full"] = run_case(
        "full", 4, 2048, prefix_indices(4, 2048, 2048, device), None,
        1.0, 1.0, 1.0, 1.0, 1)
    results["scale"] = run_case(
        "scale", 4, 2048, prefix_indices(4, 2048, 2048, device), None,
        1.25, 0.75, 1.5, 16.0, 2)
    results["tail20_nan"] = run_case(
        "tail20_nan", 4, 2048, prefix_indices(4, 2048, 20, device), 20,
        1.0, 1.0, 1.0, 1.0, 3)
    results["tail9_nan"] = run_case(
        "tail9_nan", 2, 2048, prefix_indices(2, 2048, 9, device), 9,
        1.0, 1.0, 1.0, 1.0, 4)
    results["seqlen_k_512"] = run_case(
        "seqlen_k_512", 4, 512, prefix_indices(4, 512, 512, device), None,
        1.0, 1.0, 1.0, 1.0, 5)
    results["seqlen_k_1000"] = run_case(
        "seqlen_k_1000", 4, 1000, prefix_indices(4, 1000, 1000, device), 1000,
        1.0, 1.0, 1.0, 1.0, 6)
    results["padding_pages"] = run_case(
        "padding_pages", 4, 2048,
        paged_indices(4, 2048, valid_pages=[0, 1, 3, 6, 8], last_page_n=128, device=device),
        None, 1.0, 1.0, 1.0, 1.0, 7)
    results["causal_half"] = run_case(
        "causal_half", 4, 2048,
        causal_prefix_indices(4, 2048, [41, 100, 9, 160], device), 160,
        1.0, 1.0, 1.0, 1.0, 8)
    results["full_mask"] = run_case(
        "full_mask", 2, 2048, prefix_indices(2, 2048, 0, device), None,
        1.0, 1.0, 1.0, 1.0, 9, expect_o_zero=True)

    # Same (s_q, s_kv) grid as test_msa128_sparse_prefill.py. Prefix length is
    # min(s_kv, 2048): 16 full pages when the cache is long enough.
    shape_cases = [
        (s_q, s_kv)
        for s_q in (1, 62, 213)
        for s_kv in (2048, 4096, 8192)
    ] + [
        (1024, 4096), (1024, 16384), (4096, 8192),
        (62, 16384), (1024, 433920),
        # MiniMax 3.1 e2e: packed Q 4096, K/V 4 x (128Ki+1024) = 528384, topk 2048.
        (4096, 4 * (128 * 1024 + 1024)),
    ]
    for i, (s_q, s_kv) in enumerate(shape_cases):
        name = f"sq{s_q}_skv{s_kv}"
        results[name] = run_case(
            name, s_q, s_kv, prefix_indices(s_q, s_kv, TOPK, device), None,
            1.0, 1.0, 1.0, 1.0, 20 + i)
    # BF16 invalid-padding: one live token, the other 2047 slots are -1.
    for i, (s_q, s_kv) in enumerate(((1, 8192), (62, 16384))):
        name = f"pad1_sq{s_q}_skv{s_kv}"
        results[name] = run_case(
            name, s_q, s_kv, prefix_indices(s_q, s_kv, 1, device), None,
            1.0, 1.0, 1.0, 1.0, 40 + i)
    # Random pages + random partial prefix per 32-token group (incl. empty groups).
    results["random_prefix_sq256"] = run_case(
        "random_prefix_sq256", 256, 16384, random_prefix_indices(256, 16384, device),
        None, 1.0, 1.0, 1.0, 1.0, 50)

    print(f"==== prefill correctness ({kernel_config_tag()}) ====")
    for k, v in results.items():
        print(f"  {k:22s} {'PASS' if v else 'FAIL'}")
    if not all(results.values()):
        sys.exit(1)
    if correctness_only():
        print("MSA128_CORRECTNESS_ONLY=1, skip prefill FP8 TFlops")
        return

    perf_cases = [
        (s_q, s_kv)
        for s_q in (1024, 4096, 8192)
        for s_kv in (16384, 65536)
    ] + [
        (1024, 433920),
        (4096, 4 * (128 * 1024 + 1024)),
    ]
    configs = perf_configs()
    rounds = int(os.environ.get("ROUNDS", "1"))
    num_runs = int(os.environ.get("NUM_RUNS", "30"))
    no_cooldown = os.environ.get("NO_COOLDOWN", "").lower() in ["1", "yes", "y"]
    print(f"perf: configs={configs} rounds={rounds} num_runs={num_runs} "
          f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES', '')}")
    # tflops[cfg][(s_q, s_kv)] = [round1, round2, ...]; configs interleave
    # inside each round so drift on the card hits every config alike.
    tflops = {cfg: {shape: [] for shape in perf_cases} for cfg in configs}
    _reset_csv(_Path(__file__).resolve().with_suffix(".csv"))
    for r in range(rounds):
        for cfg in configs:
            set_kernel_config(cfg)
            print(f"-- round {r + 1}/{rounds}  {kernel_config_tag()}")
            for i, (s_q, s_kv) in enumerate(perf_cases):
                if i and not no_cooldown:
                    time.sleep(0.3)
                time_us, tf, tbps = run_perf(s_q, s_kv, num_runs=num_runs)
                _append_csv({
                    "dtype": "fp8",
                    "s_q": s_q,
                    "s_kv": s_kv,
                    "topk": TOPK,
                    "h_q": H_Q,
                    "h_kv": H_KV,
                    "d_qk": D,
                    "d_v": D,
                    "kernel_config": kernel_config_tag(),
                    "round": r + 1,
                    "num_runs": num_runs,
                    "time_ms": time_us / 1000,
                    "tflops": tf,
                    "gbps": tbps * 1000,
                })
                tflops[cfg][(s_q, s_kv)].append(tf)

    console = rich.console.Console(width=140)
    table = rich.table.Table(show_header=True, header_style="bold cyan",
                             title=f"MSA128 FP8 prefill TFlops (median of {rounds} rounds, min..max)")
    table.add_column("s_q")
    table.add_column("s_kv")
    for cfg in configs:
        table.add_column(cfg)
    for shape in perf_cases:
        cells = []
        for cfg in configs:
            v = tflops[cfg][shape]
            cells.append(f"{median(v):6.1f}" + (f" ({min(v):.1f}..{max(v):.1f})" if len(v) > 1 else ""))
        table.add_row(str(shape[0]), str(shape[1]), *cells)
    console.print(table)
    for cfg in configs:
        meds = [median(tflops[cfg][shape]) for shape in perf_cases]
        print(f"Prefill FP8 TFlops [{cfg}] geomean {geomean(meds):.1f}  max {max(meds):.1f}")
    print("FLOP = 2 * s_q * 64 * 2048 * (128+128). Bytes = Q fp8 + O bf16 + gathered K/V fp8.")


if __name__ == "__main__":
    main()
