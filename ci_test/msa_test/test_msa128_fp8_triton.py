"""HIP MSA128 FP8 vs a Triton Mode C kernel.

Triton matches the kernel contract, not a normalized-P softmax:
  S = dot(Q8, K8) * (sm_scale * q_scale * k_scale)     # fp32 acc
  online softmax in BLOCK_N (128 prefill / 64 decode)
  P8 = (exp(S - max) * p_scale).to(e4m3)               # unnormalized
  O = dot(P8, V8) / sum * (v_scale / p_scale)
Splitkv resets the running max at each partition, then combines in fp32.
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

if __name__ == "__main__" and not msa_gfx938_available():
    raise SystemExit(0)

import triton
import triton.language as tl

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from msa import flash_mla_sparse_fwd, flash_mla_with_kvcache, get_mla_metadata

FP8 = torch.float8_e4m3fn
H_Q, H_KV, D, TOPK = 64, 4, 128, 2048
NGROUPS = H_Q // H_KV
PAGE = 128


@triton.jit
def _mode_c(
    q_ptr, k_ptr, v_ptr, idx_ptr, o_ptr, lse_ptr, p_scratch,
    sm_qk, p_scale, v_over_p,
    stride_q_b, stride_q_s, stride_q_h,
    stride_k_t, stride_k_h,
    stride_v_t, stride_v_h,
    stride_i_b, stride_i_s, stride_i_h, stride_i_k,
    stride_o_b, stride_o_s, stride_o_h,
    stride_lse_b, stride_lse_h, stride_lse_s,
    stride_ps_b, stride_ps_s, stride_ps_h,
    s_kv, col_begin, col_end,
    BLOCK_N: tl.constexpr, DIM: tl.constexpr, GROUP: tl.constexpr,
):
    # One program owns one kv head: 16 query heads x d. M=1 fp8 dots do not
    # lower on this gfx938 Triton; kpack=2 keeps the 16-row fp8 dot in
    # row-major fp32 (kpack=1 returns a scrambled mmac tile).
    bi = tl.program_id(0)
    s = tl.program_id(1)
    hkv = tl.program_id(2)
    offs_d = tl.arange(0, DIM)
    rows = tl.arange(0, GROUP)

    q = tl.load(
        q_ptr + bi * stride_q_b + s * stride_q_s
        + (hkv * GROUP + rows)[:, None] * stride_q_h + offs_d[None, :])
    m_i = tl.full([GROUP], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([GROUP], dtype=tl.float32)
    acc = tl.zeros([GROUP, DIM], dtype=tl.float32)

    for start in tl.static_range(0, 2048, BLOCK_N):
        if start < col_end and start + BLOCK_N > col_begin:
            offs = start + tl.arange(0, BLOCK_N)
            in_split = (offs >= col_begin) & (offs < col_end)
            idx = tl.load(
                idx_ptr + bi * stride_i_b + s * stride_i_s + hkv * stride_i_h + offs * stride_i_k,
                mask=in_split, other=-1)
            valid = in_split & (idx >= 0) & (idx < s_kv)
            idx_c = tl.where(valid, idx, 0)
            k = tl.load(
                k_ptr + hkv * stride_k_h + offs_d[:, None] + idx_c[None, :] * stride_k_t,
                mask=valid[None, :], other=0.0)
            qk = tl.dot(q, k, out_dtype=tl.float32)
            qk = tl.where(valid[None, :], qk * sm_qk, float("-inf"))

            m_blk = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            safe_new = tl.where(m_new > -1.0e30, m_new, 0.0)
            safe_old = tl.where(m_i > -1.0e30, m_i, 0.0)
            alpha = tl.where(m_i > -1.0e30, tl.exp(safe_old - safe_new), 0.0)
            p_hat = tl.exp(qk - safe_new[:, None])
            p_hat = tl.where(qk > -1.0e30, p_hat, 0.0)
            l_i = l_i * alpha + tl.sum(p_hat, axis=1)
            p8 = (p_hat * p_scale).to(tl.float8e4nv)
            # A register fp8 cast does not carry the mmac operand layout, so the
            # following dot reads scrambled P. Store and reload to re-encode it.
            local_n = tl.arange(0, BLOCK_N)
            p_base = p_scratch + bi * stride_ps_b + s * stride_ps_s + hkv * stride_ps_h
            tl.store(p_base + rows[:, None] * BLOCK_N + local_n[None, :], p8)
            p8 = tl.load(p_base + rows[:, None] * BLOCK_N + local_n[None, :])
            v = tl.load(
                v_ptr + idx_c[:, None] * stride_v_t + hkv * stride_v_h + offs_d[None, :],
                mask=valid[:, None], other=0.0)
            tile = tl.dot(p8, v, out_dtype=tl.float32)
            acc = acc * alpha[:, None] + tile
            m_i = tl.where(m_new > -1.0e30, m_new, m_i)

    inv = tl.where(l_i > 0, v_over_p / l_i, 0.0)
    tl.store(
        o_ptr + bi * stride_o_b + s * stride_o_s
        + (hkv * GROUP + rows)[:, None] * stride_o_h + offs_d[None, :],
        acc * inv[:, None])
    lse = tl.where(l_i > 0, m_i + tl.log(l_i), float("-inf"))
    tl.store(
        lse_ptr + bi * stride_lse_b + (hkv * GROUP + rows) * stride_lse_h + s * stride_lse_s,
        lse)


def _launch(q, k, v, indices, sm_qk, p_scale, v_over_p, block_n, col_begin, col_end):
    b, s_q, h_q, _ = q.shape
    o = torch.empty(b, s_q, h_q, D, dtype=torch.float32, device=q.device)
    lse = torch.empty(b, h_q, s_q, dtype=torch.float32, device=q.device)
    p_scratch = torch.empty(b, s_q, H_KV, NGROUPS, block_n, dtype=FP8, device=q.device)
    _mode_c[(b, s_q, H_KV)](
        q, k, v, indices, o, lse, p_scratch,
        sm_qk, p_scale, v_over_p,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        indices.stride(0), indices.stride(1), indices.stride(2), indices.stride(3),
        o.stride(0), o.stride(1), o.stride(2),
        lse.stride(0), lse.stride(1), lse.stride(2),
        p_scratch.stride(0), p_scratch.stride(1), p_scratch.stride(2),
        k.shape[0], col_begin, col_end,
        BLOCK_N=block_n, DIM=D, GROUP=NGROUPS,
        num_warps=4, kpack=2, mmac_layout_force=1,
    )
    return o, lse


def partition_tokens(n_splits):
    part = max(64, (TOPK + n_splits - 1) // n_splits)
    return ((part + 63) // 64) * 64


def combine_splits(partial_o, partial_lse):
    finite = torch.isfinite(partial_lse)
    masked = torch.where(finite, partial_lse, torch.full_like(partial_lse, float("-inf")))
    m = masked.amax(dim=0)
    all_bad = ~torch.isfinite(m)
    m_safe = torch.where(all_bad, torch.zeros_like(m), m)
    w = torch.where(finite, torch.exp(partial_lse - m_safe), torch.zeros_like(partial_lse))
    sum_w = w.sum(dim=0)
    global_lse = torch.where(
        sum_w > 0,
        m_safe + torch.log(sum_w.clamp(min=1e-30)),
        torch.full_like(m, float("-inf")),
    )
    scale = torch.exp(partial_lse - global_lse)
    scale = torch.where(torch.isfinite(scale), scale, torch.zeros_like(scale))
    out = (scale[:, :, None] * partial_o).sum(dim=0)
    out = torch.where(all_bad[:, None], torch.zeros_like(out), out)
    return out, global_lse


def triton_mode_c(q, k, v, indices, sm_scale, q_s, k_s, v_s, p_s, block_n, n_splits):
    sm_qk = sm_scale * q_s * k_s
    v_over_p = 0.0 if p_s == 0 else v_s / p_s
    part = partition_tokens(n_splits)
    pos, plse = [], []
    for sp in range(n_splits):
        c0 = sp * part
        c1 = min(TOPK, c0 + part)
        if c0 >= TOPK:
            pos.append(torch.zeros(q.shape[0], q.shape[1], q.shape[2], D, device=q.device))
            plse.append(torch.full((q.shape[0], q.shape[2], q.shape[1]), float("-inf"), device=q.device))
        else:
            o_s, l_s = _launch(q, k, v, indices, sm_qk, p_s, v_over_p, block_n, c0, c1)
            pos.append(o_s)
            plse.append(l_s)
    # o is [S, b, s_q, h, d], lse is [S, b, h, s_q]. Rows are (b, s_q, h).
    o = torch.stack(pos, 0)
    lse = torch.stack(plse, 0)
    s, b, sq, h, d = o.shape
    o_flat = o.reshape(s, b * sq * h, d)
    lse_flat = lse.permute(0, 1, 3, 2).reshape(s, b * sq * h)
    o_c, l_c = combine_splits(o_flat, lse_flat)
    o_c = o_c.reshape(b, sq, h, d)
    l_c = l_c.reshape(b, sq, h).permute(0, 2, 1).contiguous()
    return o_c, l_c


def _report(name, out, lse, ref_o, ref_lse, expect_masked=False):
    o_err = (out.float() - ref_o).abs().max().item()
    lse_err = (lse - ref_lse).abs().max().item()
    finite = bool(torch.isfinite(out.float()).all())
    ref_max = max(1e-6, ref_o.abs().max().item())
    o_rel = o_err / ref_max
    if expect_masked:
        ok = finite and o_err <= 1e-5 and bool(torch.isneginf(lse).all() and torch.isneginf(ref_lse).all())
    else:
        ok = finite and o_rel <= 5e-2 and bool(
            torch.isfinite(lse).all() and torch.isfinite(ref_lse).all() and lse_err <= 1e-4)
    print(f"[{name}] O max_abs_err={o_err:.3e} rel={o_rel:.3e} LSE err={lse_err:.3e} ok={ok}")
    return ok


def prefix_indices(b, s_q, n_valid, device):
    indices = torch.full((b, s_q, H_KV, TOPK), -1, dtype=torch.int32, device=device)
    span = min(n_valid, TOPK)
    if span > 0:
        ar = torch.arange(span, device=device)
        indices[:, :, :, :span] = ar
    return indices


def run_prefill(name, s_q, n_valid, q_s, k_s, v_s, p_s, seed, expect_masked=False):
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(s_q, H_Q, D, generator=gen) * 1.5).to(FP8).to(device)
    k = (torch.randn(TOPK, H_KV, D, generator=gen) * 1.5).to(FP8).to(device)
    v = (torch.randn(TOPK, H_KV, D, generator=gen) * 1.5).to(FP8).to(device)
    indices = prefix_indices(1, s_q, n_valid, device)[0]
    sm = D ** -0.5
    scales = [torch.tensor([x], dtype=torch.float32, device=device) for x in (q_s, k_s, v_s, p_s)]
    out, _, lse = flash_mla_sparse_fwd(
        q, k, indices, sm_scale=sm, d_v=D, v=v,
        q_scale=scales[0], k_scale=scales[1], v_scale=scales[2], p_scale=scales[3],
    )
    ref_o, ref_lse = triton_mode_c(
        q.unsqueeze(0), k, v, indices.unsqueeze(0), sm, q_s, k_s, v_s, p_s, 128, 1)
    # Triton lse is [b, h, s]; prefill returns [s, h].
    return _report(name, out, lse, ref_o[0], ref_lse[0].permute(1, 0), expect_masked)


def run_decode(name, b, s_q, n_valid, q_s, k_s, v_s, p_s, seed, n_splits, expect_masked=False):
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(b, s_q, H_Q, D, generator=gen) * 1.5).to(FP8).to(device)
    k = (torch.randn(TOPK // PAGE, PAGE, H_KV, D, generator=gen) * 1.5).to(FP8).to(device)
    v = (torch.randn(TOPK // PAGE, PAGE, H_KV, D, generator=gen) * 1.5).to(FP8).to(device)
    indices = prefix_indices(b, s_q, n_valid, device)
    sm = D ** -0.5
    scales = [torch.tensor([x], dtype=torch.float32, device=device) for x in (q_s, k_s, v_s, p_s)]
    meta, _ = get_mla_metadata()
    out, lse = flash_mla_with_kvcache(
        q, k, None, None, D, meta,
        num_splits=torch.tensor([n_splits], device=device, dtype=torch.int32),
        softmax_scale=sm, is_fp8_kvcache=True, indices=indices, v_cache=v,
        q_scale=scales[0], k_scale=scales[1], v_scale=scales[2], p_scale=scales[3],
    )
    kf = k.reshape(TOPK, H_KV, D)
    vf = v.reshape(TOPK, H_KV, D)
    ref_o, ref_lse = triton_mode_c(q, kf, vf, indices, sm, q_s, k_s, v_s, p_s, 64, n_splits)
    return _report(name, out, lse, ref_o, ref_lse, expect_masked)


def main():
    results = {
        "prefill_full": run_prefill("prefill_full", 2, 2048, 1.0, 1.0, 1.0, 1.0, 1),
        "prefill_scale": run_prefill("prefill_scale", 1, 2048, 1.25, 0.75, 1.5, 16.0, 2),
        "decode_s1": run_decode("decode_s1", 1, 1, 2048, 1.0, 1.0, 1.0, 1.0, 3, 1),
        "decode_s4": run_decode("decode_s4", 1, 1, 2048, 1.25, 0.75, 1.5, 16.0, 4, 4),
        "decode_s8_sq2": run_decode("decode_s8_sq2", 1, 2, 2048, 1.0, 1.0, 1.0, 1.0, 5, 8),
        "decode_mask4": run_decode("decode_mask4", 1, 1, 0, 1.0, 1.0, 1.0, 1.0, 6, 4, expect_masked=True),
    }
    print("==== Triton compare ====")
    for k, v in results.items():
        print(f"  {k:16s} {'PASS' if v else 'FAIL'}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
