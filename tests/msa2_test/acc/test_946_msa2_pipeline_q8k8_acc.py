"""Run the three production stages from the installed MSA2 package."""
import math

import pytest
import torch

import msa._msa2  # load the installed extension and register torch operators


@pytest.mark.parametrize("decode", [False, True], ids=["prefill", "decode"])
def test_q8k8_pipeline(decode):
    ops = torch.ops.msa2
    f8 = torch.float8_e4m3fn
    blocks = 145
    pages = (blocks + 7) // 8
    # Five tokens of the current block are visible. Reverse the physical pages.
    length = (blocks - 1) * 16 + 5
    position = torch.tensor([length - 1], dtype=torch.int32)
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32)[None]
    block = torch.arange(blocks)
    rank = (37 * block) % blocks + 1
    raw = torch.zeros((blocks * 16, 128), dtype=torch.bfloat16)
    raw[:, 0] = rank.repeat_interleave(16)
    u = torch.zeros(128, dtype=torch.bfloat16).cuda()
    index_q = torch.zeros(1, 16, 128)
    index_q[:, :, 0] = 1
    index_q = index_q.to(f8).cuda()
    cache = torch.empty(pages, 32, 128, dtype=f8, device="cuda")
    scales = torch.empty(pages, 32, device="cuda")
    history = block[:-1]
    physical = table[0, history // 8].long() * 8 + history % 8
    tasks = torch.stack((16 * history, physical), dim=1).cuda()
    ops.stage1_compress(raw[:16 * len(history)].cuda(), u, tasks, cache, scales)
    table_gpu = table.cuda()
    request = torch.zeros(1, dtype=torch.int32).cuda()
    pos_gpu = position.cuda()
    seq = (position + 1).cuda()
    if decode:
        ring = torch.zeros(1, 32, 128, dtype=torch.bfloat16)
        for t in range(length - 1 - 31, length - 1):
            ring[0, t % 32] = raw[t]
        scores, visible = ops.stage1_decode(
            index_q, raw[length-1:length].cuda(), u, ring.cuda(), cache, scales,
            torch.tensor([0, 1], dtype=torch.int32).cuda(), seq, table_gpu, pages * 8)
    else:
        scores, visible = ops.stage1_prefill_score(
            index_q, cache, scales, table_gpu, request, pos_gpu, pages * 8)

    ids = torch.empty((1, 128), dtype=torch.int32, device="cuda")
    lengths = torch.empty_like(visible)
    tokens = torch.empty((1, 2048), dtype=torch.int32, device="cuda")
    ops.stage2_select_out(scores, visible, 1, 9, ids, lengths)
    ops.stage2_expand_out(ids, lengths, tokens)

    # A nonuniform V makes the selected set observable in the final result.
    # Only channel zero participates in QK, so the CPU logits are analytic.
    t = torch.arange(pages * 128)
    kv = torch.zeros(len(t), 256)
    kv[:, 0] = (t % 3) - 1
    kv[:, 64:] = ((t[:, None] * 7 + torch.arange(192)) % 21) - 10
    kv[length:] = float("nan")
    kv = kv.to(f8)
    heads = (torch.arange(128) % 3 - 1).float() * 8
    q = torch.zeros(1, 128, 256)
    q[0, :, 0] = heads
    paged_kv = kv.view(torch.uint8).reshape(pages, 128, 256).flip(0).view(f8).cuda()
    attention = ops.stage3_decode_q8kv8 if decode else ops.stage3_q8kv8
    out, lse = attention(q.to(f8).cuda(), paged_kv, tokens, lengths,
                         request, pos_gpu, seq, table_gpu, 1/16, 1)

    # Derive winners directly from the input keys. No stage output feeds the oracle.
    candidates = sorted(range(1, blocks - 9), key=lambda b: -int(rank[b]))
    selected = sorted([0, *candidates[:118], *range(blocks - 9, blocks)])
    expected_ids = torch.tensor(selected, dtype=torch.int32)[None]
    expected_tokens = (expected_ids.long().T * 16 + torch.arange(16)).flatten()
    assert visible.item() == blocks and lengths.item() == 128
    torch.testing.assert_close(ids.cpu(), expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(tokens.cpu().flatten(), expected_tokens.int(), rtol=0, atol=0)
    torch.testing.assert_close(scores.cpu()[0, 1:blocks-9],
                               rank[1:blocks-9].float() * (math.log2(math.e) / math.sqrt(128)),
                               rtol=1e-5, atol=2e-5)
    live = expected_tokens[expected_tokens < length]
    keys = kv.float()[live]
    logits = heads[:, None] * keys[:, 0] / 16
    # All score levels occur in the first (rotated) tile. The logit range is
    # below the lazy-rebase threshold, so every tile uses the same reference.
    maximum = logits.amax(1, keepdim=True)
    tail = expected_tokens[-128:]
    tail_keys = kv.float()[tail[tail < length], 0]
    assert torch.equal((heads[:, None] * tail_keys / 16).amax(1), maximum[:, 0])
    p = torch.exp(logits - maximum) * 16
    ref_o = (p.to(f8).float() @ keys[:, 64:]) / p.sum(1, keepdim=True)
    torch.testing.assert_close(out.cpu()[0].float(), ref_o.bfloat16().float(),
                               rtol=0.008, atol=0.002)
    torch.testing.assert_close(lse.cpu()[0], logits.logsumexp(1), rtol=3e-6, atol=3e-5)
