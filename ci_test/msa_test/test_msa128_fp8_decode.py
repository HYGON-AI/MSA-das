"""Decode 64:4 FP8 vs torch (paged KV), then TFlops / GB/s.

Correctness shapes match the BF16 decode UT (b, s_q, s_k, page 128 and page 64,
all-valid 2048 prefix, one-live-token padding), plus FP8 splitkv.
Indices stay a contiguous prefix. Performance shapes match the BF16 grid
b in {1,4,16,64} x s_k in {2048,8192,32768}, and also bench splits 2/4/8.
splits>1 time is e2e of the FP8 kernel plus the unchanged BF16 combine.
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
PAGE = 128
DECODE_KERNEL = "msa_decode_nopage_64_h4_fp8"
SPLIT_KERNEL = "msa_decode_nopage_64_h4_splitkv_fp8"
COMBINE_KERNEL = "flash_fwd_mla_combine_kernel"


def flat_kv(pages):
    nb, psz, h, d = pages.shape
    return pages.reshape(nb * psz, h, d)


def prefix_indices(b, s_q, n_valid, s_kv, device):
    indices = torch.full((b, s_q, H_KV, TOPK), -1, dtype=torch.int32, device=device)
    span = min(n_valid, s_kv, TOPK)
    if span > 0:
        indices[:, :, :, :span] = torch.arange(span, device=device)
    return indices


def partition_tokens(n_splits):
    part = max(64, (TOPK + n_splits - 1) // n_splits)
    return ((part + 63) // 64) * 64


def online_split(scores, v, v_s, p_s):
    block = 64
    acc = torch.zeros(NGROUPS, D, dtype=torch.float32, device=scores.device)
    row_max = torch.full((NGROUPS, 1), float("-inf"), device=scores.device)
    row_sum = torch.zeros(NGROUPS, 1, dtype=torch.float32, device=scores.device)
    ntok = scores.shape[1]
    for b0 in range(0, ntok, block):
        s_blk = scores[:, b0:b0 + block]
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
        acc = acc + p8 @ v_blk
        row_max = m_new
    inv = torch.where(row_sum > 0, (v_s / p_s) / row_sum, torch.zeros_like(row_sum))
    out = acc * inv
    safe_sum = row_sum.squeeze(-1).clamp(min=0)
    lse = torch.where(
        safe_sum > 0,
        row_max.squeeze(-1) + torch.log(safe_sum),
        torch.full((NGROUPS,), float("-inf"), device=scores.device),
    )
    return out, lse


def combine_splits(partial_o, partial_lse):
    finite = torch.isfinite(partial_lse)
    masked = torch.where(finite, partial_lse, torch.full_like(partial_lse, float("-inf")))
    m = masked.amax(dim=0)
    all_bad = ~torch.isfinite(m)
    m_safe = torch.where(all_bad, torch.zeros_like(m), m)
    w = torch.where(finite, torch.exp(partial_lse - m_safe[None, :]), torch.zeros_like(partial_lse))
    sum_w = w.sum(dim=0)
    global_lse = torch.where(
        sum_w > 0,
        m_safe + torch.log(sum_w.clamp(min=1e-30)),
        torch.full_like(m, float("-inf")),
    )
    scale = torch.exp(partial_lse - global_lse[None, :])
    scale = torch.where(torch.isfinite(scale), scale, torch.zeros_like(scale))
    out = (scale[:, :, None] * partial_o).sum(dim=0)
    out = torch.where(all_bad[:, None], torch.zeros_like(out), out)
    return out, global_lse


def ref_fp8_decode(q8, k_pages, v_pages, indices, sm_scale, q_s, k_s, v_s, p_s, n_splits):
    b, s_q, _, _ = q8.shape
    kf = flat_kv(k_pages).float()
    vf = flat_kv(v_pages).float()
    qf = q8.float()
    out = torch.zeros(b, s_q, H_Q, D, dtype=torch.float32, device=q8.device)
    lse = torch.zeros(b, H_Q, s_q, dtype=torch.float32, device=q8.device)
    s_kv = kf.shape[0]
    part = partition_tokens(n_splits)
    for bi in range(b):
        for t in range(s_q):
            for hkv in range(H_KV):
                heads = slice(hkv * NGROUPS, (hkv + 1) * NGROUPS)
                idx = indices[bi, t, hkv]
                valid = (idx >= 0) & (idx < s_kv)
                idx_v = idx.clamp(min=0)
                k = kf[idx_v, hkv]
                v = vf[idx_v, hkv]
                q = qf[bi, t, heads]
                scores = (q @ k.T) * (sm_scale * q_s * k_s)
                scores = scores.masked_fill(~valid[None, :], float("-inf"))
                pos = []
                plse = []
                for sp in range(n_splits):
                    c0 = sp * part
                    c1 = min(TOPK, c0 + part)
                    if c0 >= TOPK:
                        pos.append(torch.zeros(NGROUPS, D, device=q8.device))
                        plse.append(torch.full((NGROUPS,), float("-inf"), device=q8.device))
                    else:
                        o_s, l_s = online_split(scores[:, c0:c1], v[c0:c1], v_s, p_s)
                        pos.append(o_s)
                        plse.append(l_s)
                o_h, l_h = combine_splits(torch.stack(pos, 0), torch.stack(plse, 0))
                out[bi, t, heads] = o_h
                lse[bi, heads, t] = l_h
    return out, lse


def run_case(name, b, s_q, n_valid, q_s, k_s, v_s, p_s, seed, expect_masked=False, n_splits=1,
             s_k=2048, page=PAGE):
    from msa import flash_mla_with_kvcache, get_mla_metadata

    device = torch.device("cuda")
    if s_k % page != 0:
        raise ValueError(f"s_k={s_k} is not a multiple of page={page}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pages = s_k // page
    q = (torch.randn(b, s_q, H_Q, D, generator=gen) * 1.5).to(FP8).to(device)
    k = (torch.randn(pages, page, H_KV, D, generator=gen) * 1.5).to(FP8).to(device)
    v = (torch.randn(pages, page, H_KV, D, generator=gen) * 1.5).to(FP8).to(device)
    indices = prefix_indices(b, s_q, n_valid, s_k, device)
    sm_scale = D ** -0.5
    q_scale = torch.tensor([q_s], dtype=torch.float32, device=device)
    k_scale = torch.tensor([k_s], dtype=torch.float32, device=device)
    v_scale = torch.tensor([v_s], dtype=torch.float32, device=device)
    p_scale = torch.tensor([p_s], dtype=torch.float32, device=device)
    meta, _ = get_mla_metadata()
    ns = torch.tensor([n_splits], device=device, dtype=torch.int32)
    out, lse = flash_mla_with_kvcache(
        q, k, None, None, D, meta,
        num_splits=ns,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        v_cache=v,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    ref_o, ref_lse = ref_fp8_decode(q, k, v, indices, sm_scale, q_s, k_s, v_s, p_s, n_splits)
    o_err = (out.float() - ref_o).abs().max().item()
    lse_err = (lse - ref_lse).abs().max().item()
    finite = bool(torch.isfinite(out.float()).all())
    ref_max = max(1e-6, ref_o.abs().max().item())
    o_rel = o_err / ref_max
    if expect_masked:
        lse_ok = bool(torch.isneginf(lse).all() and torch.isneginf(ref_lse).all())
        ok = finite and o_err <= 1e-5 and lse_ok
    else:
        lse_ok = bool(torch.isfinite(lse).all() and torch.isfinite(ref_lse).all() and lse_err <= 1e-4)
        ok = finite and o_rel <= 5e-2 and lse_ok
    print(f"[{name}] O max_abs_err={o_err:.3e} rel={o_rel:.3e} LSE err={lse_err:.3e} ok={ok}")
    return ok


def flops_and_bytes(b, s_q, indices):
    """FLOP counts every topk slot. K/V bytes are unique fp8 rows per kv head."""
    flop = 2 * b * s_q * H_Q * TOPK * (D + D)
    n_retrieved = 0
    for h in range(indices.shape[2]):
        col = indices[:, :, h, :]
        n_retrieved += int(col[col >= 0].unique().numel())
    nbytes = (
        1 * b * s_q * H_Q * D
        + n_retrieved * 1 * (D + D)
        + 2 * b * s_q * H_Q * D
    )
    return flop, nbytes


def run_perf(b, s_q, s_k, n_splits, num_runs=10):
    from msa import flash_mla_with_kvcache, get_mla_metadata

    device = torch.device("cuda")
    pages = s_k // PAGE
    q = torch.randn(b, s_q, H_Q, D, device=device).to(FP8)
    k = torch.randn(pages, PAGE, H_KV, D, device=device).to(FP8)
    v = torch.randn(pages, PAGE, H_KV, D, device=device).to(FP8)
    indices = prefix_indices(b, s_q, TOPK, s_k, device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    sm_scale = D ** -0.5
    meta, _ = get_mla_metadata()
    ns = torch.tensor([n_splits], device=device, dtype=torch.int32)

    def launch():
        return flash_mla_with_kvcache(
            q, k, None, None, D, meta,
            num_splits=ns,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            v_cache=v,
            q_scale=scale, k_scale=scale, v_scale=scale, p_scale=scale,
        )

    flop, nbytes = flops_and_bytes(b, s_q, indices)
    bench = kk.bench_kineto(launch, num_tests=num_runs)
    kernel = SPLIT_KERNEL if n_splits > 1 else DECODE_KERNEL
    main_s = bench.get_kernel_time(kernel)
    names = bench.get_kernel_names()
    combine_s = bench.get_kernel_time(COMBINE_KERNEL) if any(COMBINE_KERNEL in n for n in names) else 0.0
    if combine_s > 0 and not kk.is_using_profiling_tools():
        e2e_s = bench.get_e2e_time(kernel, COMBINE_KERNEL)
    else:
        e2e_s = main_s
    tflops = flop / e2e_s / 1e12
    gbps = nbytes / e2e_s / 1e9
    print(
        f"Decode FP8  splits={n_splits}  e2e {e2e_s * 1e6:7.1f} us  "
        f"kernel {main_s * 1e6:7.1f} us  combine {combine_s * 1e6:6.1f} us  "
        f"{tflops:6.1f} TFlops  {gbps:7.0f} GB/s  "
        f"(b={b} s_q={s_q} s_k={s_k})"
    )
    return e2e_s * 1e6, main_s * 1e6, combine_s * 1e6, tflops, gbps


def geomean(values):
    if not values:
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def correctness_only():
    return os.environ.get("MSA128_CORRECTNESS_ONLY", "").lower() in ["1", "true", "yes", "y"]


def main():
    if not msa_gfx938_available():
        return
    results = {
        "b1_s1_full": run_case("b1_s1_full", 1, 1, 2048, 1.0, 1.0, 1.0, 1.0, 11),
        "b1_s2_full": run_case("b1_s2_full", 1, 2, 2048, 1.0, 1.0, 1.0, 1.0, 12),
        "scale": run_case("scale", 1, 1, 2048, 1.25, 0.75, 1.5, 16.0, 13),
        "seqlen_512": run_case("seqlen_512", 1, 1, 512, 1.0, 1.0, 1.0, 1.0, 14),
        "b2_s1": run_case("b2_s1", 2, 1, 2048, 1.0, 1.0, 1.0, 1.0, 15),
        "full_mask": run_case("full_mask", 1, 1, 0, 1.0, 1.0, 1.0, 1.0, 16, expect_masked=True),
        "split2": run_case("split2", 1, 1, 2048, 1.0, 1.0, 1.0, 1.0, 11, n_splits=2),
        "split4": run_case("split4", 1, 1, 2048, 1.25, 0.75, 1.5, 16.0, 13, n_splits=4),
        "split8": run_case("split8", 1, 2, 2048, 1.0, 1.0, 1.0, 1.0, 12, n_splits=8),
        "split8_tail": run_case("split8_tail", 1, 1, 512, 1.0, 1.0, 1.0, 1.0, 14, n_splits=8),
        "split4_mask": run_case("split4_mask", 1, 1, 0, 1.0, 1.0, 1.0, 1.0, 16, expect_masked=True, n_splits=4),
    }
    # Same grid as test_msa128_sparse_decoding.py. page=64 is the extra BF16 case.
    seed = 30
    for b in (1, 4):
        for s_q in (1, 2):
            for s_k in (2048, 4096):
                name = f"b{b}_sq{s_q}_sk{s_k}"
                results[name] = run_case(name, b, s_q, TOPK, 1.0, 1.0, 1.0, 1.0, seed, s_k=s_k, page=128)
                seed += 1
    results["page64"] = run_case("page64", 1, 1, TOPK, 1.0, 1.0, 1.0, 1.0, seed, s_k=2048, page=64)
    seed += 1
    for b, s_q, s_k in ((1, 1, 8192), (4, 1, 16384)):
        results[f"all_b{b}_sk{s_k}"] = run_case(
            f"all_b{b}_sk{s_k}", b, s_q, TOPK, 1.0, 1.0, 1.0, 1.0, seed, s_k=s_k)
        seed += 1
        results[f"pad1_b{b}_sk{s_k}"] = run_case(
            f"pad1_b{b}_sk{s_k}", b, s_q, 1, 1.0, 1.0, 1.0, 1.0, seed, s_k=s_k)
        seed += 1
    print("==== decode correctness (includes splitkv) ====")
    for k, v in results.items():
        print(f"  {k:22s} {'PASS' if v else 'FAIL'}")
    if not all(results.values()):
        sys.exit(1)
    if correctness_only():
        print("MSA128_CORRECTNESS_ONLY=1, skip decode FP8 TFlops")
        return

    perf_cases = [
        (b, q, s_k, sp)
        for b in (1, 4, 6, 8, 12, 16, 20)
        for q in (1, 8)
        for s_k in (147456,)
        for sp in (1, 2, 4, 8, 16)
    ]
    _reset_csv(_Path(__file__).resolve().with_suffix(".csv"))
    rows = []
    no_cooldown = os.environ.get("NO_COOLDOWN", "").lower() in ["1", "yes", "y"]
    for i, (b, s_q, s_k, splits) in enumerate(perf_cases):
        if i and not no_cooldown:
            time.sleep(0.3)
        e2e_us, main_us, combine_us, tflops, gbps = run_perf(b, s_q, s_k, splits)
        rows.append((b, s_q, s_k, splits, e2e_us, main_us, combine_us, tflops, gbps))
        _append_csv({
            "dtype": "fp8",
            "b": b,
            "s_q": s_q,
            "s_kv": s_k,
            "topk": TOPK,
            "h_q": H_Q,
            "h_kv": H_KV,
            "d_qk": D,
            "d_v": D,
            "splits": splits,
            "kernel": SPLIT_KERNEL if splits > 1 else DECODE_KERNEL,
            "time_ms": e2e_us / 1000,
            "splitkv_time_us": main_us,
            "combine_time_us": combine_us,
            "tflops": tflops,
            "gbps": gbps,
        })

    console = rich.console.Console(width=120)
    table = rich.table.Table(show_header=True, header_style="bold cyan", title="MSA128 FP8 decode TFlops")
    table.add_column("Bsz")
    table.add_column("s_q")
    table.add_column("s_k")
    table.add_column("splits")
    table.add_column("TFlops")
    table.add_column("GB/s")
    table.add_column("e2e us")
    table.add_column("dec us")
    table.add_column("cmb us")
    for b, s_q, s_k, splits, e2e_us, main_us, combine_us, tflops, gbps in rows:
        table.add_row(
            str(b), str(s_q), str(s_k), str(splits),
            f"{tflops:6.1f}", f"{gbps:7.0f}",
            f"{e2e_us:7.1f}", f"{main_us:7.1f}", f"{combine_us:6.1f}",
        )
    console.print(table)
    print(f"Decode FP8 TFlops geomean {geomean([r[-2] for r in rows]):.1f}  "
          f"max {max(r[-2] for r in rows):.1f}")
    print("FLOP = 2 * b * s_q * 64 * 2048 * (128+128). Bytes = Q fp8 + O bf16 + unique K/V fp8 per kv head.")
    print("splits>1: TFlops/GB/s use e2e (FP8 splitkv kernel + combine).")


if __name__ == "__main__":
    main()
