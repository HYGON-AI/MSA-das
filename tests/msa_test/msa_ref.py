
# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

from typing import Optional, Tuple

import torch

from msa_lib import TestParam, Testcase, TestcaseForDecode, KVScope

def _merge_two_lse(lse0: torch.Tensor, lse1: Optional[torch.Tensor], s_q: int, h_q: int) -> torch.Tensor:
    if lse1 is None:
        return lse0
    else:
        return torch.logsumexp(
            torch.stack([
                lse0.view(s_q, h_q),
                lse1.broadcast_to(s_q, h_q)
            ], dim=0),
            dim=0
        )
        
def ref_sparse_attn_fwd(p: TestParam, t: Testcase) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
    - o: [s_q, h_q, dv]
    - o_fp32: [s_q, h_q, dv]
    - max_logits: [s_q, h_q]
    - lse: [s_q, h_q]
    """
    ngroups = p.h_q // p.h_kv
    q = t.q.float()
    out = torch.zeros((p.s_q, p.h_q, p.d_v), dtype=torch.float32, device=q.device)
    max_logits = torch.empty((p.s_q, p.h_q), dtype=torch.float32, device=q.device)
    orig_lse = torch.empty((p.s_q, p.h_q), dtype=torch.float32, device=q.device)

    for h in range(p.h_kv):
        q_h = q[:, h * ngroups:(h + 1) * ngroups, :]
        indices = t.indices[:, h, :].clone()
        if t.topk_length is not None:
            mask = torch.arange(p.topk, device=t.topk_length.device).unsqueeze(0).broadcast_to(p.s_q, p.topk) >= t.topk_length.unsqueeze(1)
            indices[mask] = -1
        invalid_mask = (indices < 0) | (indices >= p.s_kv)
        indices[invalid_mask] = 0

        gathered_kv = t.kv[:, h].index_select(dim=0, index=indices.flatten()).reshape(p.s_q, p.topk, p.d_qk).float()
        gathered_v = t.v[:, h].index_select(dim=0, index=indices.flatten()).reshape(p.s_q, p.topk, p.d_v).float()
        P = (q_h @ gathered_kv.transpose(1, 2))
        P *= t.sm_scale
        P[invalid_mask.unsqueeze(1).broadcast_to(P.shape)] = float("-inf")

        orig_lse_h = torch.logsumexp(P, dim=-1)
        max_logits_h = P.max(dim=-1).values
        orig_lse[:, h * ngroups:(h + 1) * ngroups] = orig_lse_h
        max_logits[:, h * ngroups:(h + 1) * ngroups] = max_logits_h

        lse_for_o = _merge_two_lse(orig_lse_h, None if t.attn_sink is None else t.attn_sink[h * ngroups:(h + 1) * ngroups], p.s_q, ngroups)
        if not torch.is_inference_mode_enabled():
            lse_for_o = lse_for_o.clone()
        lse_for_o[lse_for_o == float("-inf")] = float("+inf")
        s_for_o = torch.exp(P - lse_for_o.unsqueeze(-1))
        out[:, h * ngroups:(h + 1) * ngroups] = s_for_o @ gathered_v

    lonely_q_mask = orig_lse == float("-inf")
    orig_lse[lonely_q_mask] = float("+inf")
    return (out.to(torch.bfloat16), out, max_logits, orig_lse)


def ref_sparse_attn_decode(
    p: TestParam,
    t: TestcaseForDecode
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    A reference implementation of sparse decoding attention in PyTorch
    """
    assert p.decode is not None
    b = p.decode.b

    def process_kv_scope(kv_scope: KVScope, kv_head: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert kv_scope.indices_in_kvcache is not None
        topk = kv_scope.indices_in_kvcache.size(-1)
        if kv_head is None:
            indices = kv_scope.indices_in_kvcache
            k_src = kv_scope.blocked_k.view(-1, p.d_qk)
            v_src = kv_scope.blocked_v.view(-1, p.d_v) if kv_scope.blocked_v is not None else None
        else:
            indices = kv_scope.indices_in_kvcache[:, :, kv_head, :]
            k_src = kv_scope.blocked_k[:, :, kv_head, :].contiguous().view(-1, p.d_qk)
            v_src = kv_scope.blocked_v[:, :, kv_head, :].contiguous().view(-1, p.d_v) if kv_scope.blocked_v is not None else None
        indices_in_kv_cache_fixed = torch.clamp_min(indices, 0)
        gathered_k = k_src.index_select(0, indices_in_kv_cache_fixed.reshape(-1)).view(b, p.s_q, topk, p.d_qk)
        if v_src is not None:
            gathered_v = v_src.index_select(0, indices_in_kv_cache_fixed.reshape(-1)).view(b, p.s_q, topk, p.d_v)
        else:
            gathered_v = gathered_k[..., :p.d_v]
        invalid_mask = indices == -1
        if kv_scope.topk_length is not None:
            invalid_mask |= torch.arange(0, topk).view(1, 1, topk).broadcast_to(b, p.s_q, topk) >= kv_scope.topk_length.view(b, 1, 1)
        return gathered_k, gathered_v, invalid_mask

    if p.h_kv == 1:
        gathered_k, gathered_v, invalid_mask = process_kv_scope(t.kv_scope)
        if t.extra_kv_scope is not None:
            gathered_k1, gathered_v1, invalid_mask1 = process_kv_scope(t.extra_kv_scope)
            gathered_k = torch.cat([gathered_k, gathered_k1], dim=2)
            gathered_v = torch.cat([gathered_v, gathered_v1], dim=2)
            invalid_mask = torch.cat([invalid_mask, invalid_mask1], dim=2)

        gathered_k = gathered_k.view(b*p.s_q, -1, p.d_qk).float()
        gathered_v = gathered_v.view(b*p.s_q, -1, p.d_v).float()
        gathered_k[gathered_k != gathered_k] = 0.0
        gathered_v[gathered_v != gathered_v] = 0.0
        q = t.q.float().view(b*p.s_q, p.h_q, p.d_qk)
        attn_weight = q @ gathered_k.transpose(-1, -2)
        attn_weight *= t.sm_scale
        attn_weight[invalid_mask.view(b*p.s_q, 1, -1).broadcast_to(b*p.s_q, p.h_q, invalid_mask.size(-1))] = float("-inf")
        lse = attn_weight.logsumexp(dim=-1)
        attn_weight = torch.exp(attn_weight - lse.unsqueeze(-1))
        output = attn_weight @ gathered_v
        output = output.view(b, p.s_q, p.h_q, p.d_v)
        lse = lse.view(b, p.s_q, p.h_q)
    else:
        ngroups = p.h_q // p.h_kv
        output = torch.empty((b, p.s_q, p.h_q, p.d_v), dtype=torch.float32, device=t.q.device)
        lse = torch.empty((b, p.s_q, p.h_q), dtype=torch.float32, device=t.q.device)
        q = t.q.float()
        for h in range(p.h_kv):
            gathered_k, gathered_v, invalid_mask = process_kv_scope(t.kv_scope, h)
            gathered_k = gathered_k.view(b * p.s_q, -1, p.d_qk).float()
            gathered_v = gathered_v.view(b * p.s_q, -1, p.d_v).float()
            gathered_k[gathered_k != gathered_k] = 0.0
            gathered_v[gathered_v != gathered_v] = 0.0
            q_h = q[:, :, h * ngroups:(h + 1) * ngroups, :].reshape(b * p.s_q, ngroups, p.d_qk)
            attn_weight = q_h @ gathered_k.transpose(-1, -2)
            attn_weight *= t.sm_scale
            attn_weight[invalid_mask.view(b * p.s_q, 1, -1).broadcast_to(b * p.s_q, ngroups, invalid_mask.size(-1))] = float("-inf")
            lse_h = attn_weight.logsumexp(dim=-1)
            attn_weight = torch.exp(attn_weight - lse_h.unsqueeze(-1))
            out_h = attn_weight @ gathered_v
            output[:, :, h * ngroups:(h + 1) * ngroups, :] = out_h.view(b, p.s_q, ngroups, p.d_v)
            lse[:, :, h * ngroups:(h + 1) * ngroups] = lse_h.view(b, p.s_q, ngroups)

    # Attention sink
    if t.attn_sink is not None:
        output *= (1.0 / (1.0 + torch.exp(t.attn_sink.view(1, 1, p.h_q) - lse))).unsqueeze(-1)

    # Correct for q tokens which has no attendable k
    lonely_q_mask = (lse == float("-inf"))
    output[lonely_q_mask.unsqueeze(-1).broadcast_to(b, p.s_q, p.h_q, p.d_v)] = 0.0
    lse[lonely_q_mask] = float("+inf")

    return output.to(torch.bfloat16), lse.transpose(1, 2)
