"""Stage1 prefill plan helpers. Tensor metadata stays on the input device."""
import torch


def compression_tasks(raw_offsets, accepted, seq_lens, page_table, max_new_blocks):
    """raw starts at floor(accepted/16)*16 per request (saved tail + incoming chunk).
    max_new_blocks bounds the number of newly completed blocks per request.
    Padded pairs (-1,-1) are ignored by stage1_compress. Destination blocks must
    be exclusively writable by the caller, including speculative writes.
    """
    if max_new_blocks < 0:
        raise ValueError("max_new_blocks must be nonnegative")
    n = torch.arange(max_new_blocks, device=accepted.device, dtype=torch.int64)
    first = accepted.long()[:, None] // 16
    block = first + n
    live = block < seq_lens.long()[:, None] // 16
    if page_table.shape[1] == 0:
        return torch.full((block.numel(), 2), -1, device=accepted.device, dtype=torch.long)
    page = page_table.gather(1, (block // 8).clamp_max(page_table.shape[1]-1))
    src = raw_offsets[:-1].long()[:, None] + n*16
    dst = page.long()*8 + block%8
    return torch.stack((src.masked_fill(~live, -1),dst.masked_fill(~live, -1)), -1).reshape(-1,2)


def score_rows(cu_seqlens_q, seq_lens, row_start, row_count):
    """Prepare one bounded [row_start,row_start+row_count) score window."""
    rows = torch.arange(row_start,row_start+row_count,device=seq_lens.device,dtype=torch.int32)
    req = torch.searchsorted(cu_seqlens_q[1:],rows,right=True)
    return req.int(), seq_lens[req] - cu_seqlens_q[req+1] + rows


def expansion_tasks(seq_lens, page_table, workspace_pages):
    """Map complete source blocks to exclusive workspace blocks per request.

    For shared-prefix source pages, allocate separate workspace destinations
    per request or deduplicate the pairs in the caller's plan.
    """
    if page_table.shape != workspace_pages.shape:
        raise ValueError("source and workspace page tables must have equal shape")
    block = torch.arange(page_table.shape[1]*8, device=seq_lens.device)
    live = block < (seq_lens[:, None].long() // 16)
    src = page_table[:,block//8].long()*8 + block%8
    dst = workspace_pages[:,block//8].long()*8 + block%8
    return torch.stack((src.masked_fill(~live,-1),dst.masked_fill(~live,-1)), -1).reshape(-1,2)


def prefill_score_windows(q, raw, u, writes, k, scales, page_table, cu_q, seq_lens,
                          stride, window_rows, *, workspace=None, workspace_pages=None,
                          conversions=None, split=True, init=1, recent=9,
                          sm_scale=128**-.5, q_scale=None):
    """Compress once and yield (first_query, scores, visible_blocks) per window.

    The caller owns cache, page table, and K4 conversion workspace; concurrent
    runs on separate streams require independent writable storage.
    """
    if window_rows <= 0 or stride <= 0:
        raise ValueError("window_rows and block stride must be positive")
    packed = k.dtype == torch.uint8
    if packed and any(x is None for x in (workspace,workspace_pages,conversions)):
        raise ValueError("packed K4 requires a K8 workspace, its page table and conversion tasks")
    ops = torch.ops.msa2
    ops.stage1_compress(raw,u,writes,k,scales,split)
    if packed:
        ops.stage1_expand_k4(k,scales,conversions,workspace,split)
        k,page_table,scales = workspace,workspace_pages,None
    for first in range(0,len(q),window_rows):
        rows = q[first:first+window_rows]
        req,pos = score_rows(cu_q,seq_lens,first,len(rows))
        scores,lengths = ops.stage1_prefill_score(rows,k,scales,page_table,req,pos,stride,
                                                  init,recent,sm_scale,q_scale)
        yield first,scores,lengths
