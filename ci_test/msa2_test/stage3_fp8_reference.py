"""CPU references and common fixtures for gfx938 Q8KV8 attention tests."""

import torch

from stage1_fp8_reference import BF16, FP8, device_int, offsets, page_caches


def reference_attention(q, kv, ids, lengths, q_lengths, seq_lens, scales, splits=1):
    """Independent CPU reference with the v1 P8 rule and canonical N128 partition."""
    q_scale, k_scale, v_scale, p_scale, sm_scale = scales
    scale = q_scale * k_scale * sm_scale
    alpha = scale * 1.4426950408889634
    partial_o = torch.zeros((len(q), splits, 128, 192))
    partial_lse = torch.full((len(q), splits, 128), -torch.inf)
    row = 0
    for request, (q_len, seq_len) in enumerate(zip(q_lengths, seq_lens)):
        for query in range(q_len):
            position = seq_len - q_len + query
            selected = ids[row, :max(0, lengths[row])].long()
            steps = list(selected.split(8)) if selected.numel() else []
            if steps and (len(steps[-1]) < 8 or position % 16 != 15):
                steps = steps[-1:] + steps[:-1]
            for split in range(splits):
                maximum = torch.full((128,), -torch.inf)
                denominator = torch.zeros(128)
                numerator = torch.zeros((128, 192))
                begin = len(steps) * split // splits
                end = len(steps) * (split + 1) // splits
                for step in steps[begin:end]:
                    token = (16 * step[:, None] + torch.arange(16)).flatten()
                    token = token[(token >= 0) & (token <= position)]
                    if token.numel() == 0:
                        continue
                    keys = kv[request][token]
                    score = q[row] @ keys.T
                    next_max = torch.maximum(maximum, score.amax(dim=1))
                    rho = torch.exp2((maximum - next_max) * alpha)
                    probability = torch.exp2((score - next_max[:, None]) * alpha)
                    probability_fp8 = (probability * p_scale).clamp(max=448).to(FP8).float()
                    numerator = numerator * rho[:, None] + probability_fp8 @ keys[:, 64:]
                    denominator = denominator * rho + probability.sum(dim=1)
                    maximum = next_max
                if end > begin:
                    live = denominator > 0
                    partial_o[row, split, live] = (
                        numerator[live] * (v_scale / p_scale) / denominator[live, None]
                    )
                    partial_lse[row, split, live] = scale * maximum[live] + denominator[live].log()
            row += 1
    return partial_o, partial_lse


def reference_combine(partial_o, partial_lse):
    partial_lse = partial_lse.double()
    live = torch.isfinite(partial_lse)
    partial_lse = partial_lse.masked_fill(~live, -torch.inf)
    lse = torch.logsumexp(partial_lse, dim=1)
    weights = torch.where(live, (partial_lse - lse[:, None]).exp(), 0.0)
    out = (torch.where(live[..., None], partial_o, 0.0) * weights[..., None]).sum(dim=1)
    return out.to(BF16), lse.float()


def reference_math(q, kv, ids, lengths, q_lengths, seq_lens, scales):
    q_scale, k_scale, v_scale, _, sm_scale = scales
    out = torch.zeros((len(q), 128, 192))
    lse = torch.full((len(q), 128), -torch.inf)
    row = 0
    for request, (q_len, seq_len) in enumerate(zip(q_lengths, seq_lens)):
        for position in range(seq_len - q_len, seq_len):
            tokens = (16 * ids[row, :lengths[row], None].long() + torch.arange(16)).flatten()
            tokens = tokens[(tokens >= 0) & (tokens <= position)]
            if tokens.numel():
                selected = kv[request][tokens]
                logits = (q[row] @ selected.T) * (q_scale * k_scale * sm_scale)
                out[row] = logits.softmax(dim=-1) @ (selected[:, 64:] * v_scale)
                lse[row] = logits.logsumexp(dim=-1)
            row += 1
    return out, lse


def check_result(actual, partial_o, partial_lse):
    expected_o, expected_lse = reference_combine(partial_o, partial_lse)
    out, lse = (tensor.cpu() for tensor in actual)
    torch.testing.assert_close(lse, expected_lse, atol=2e-4, rtol=2e-6)
    torch.testing.assert_close(out.float(), expected_o.float(), atol=0.012, rtol=0.02)
    empty = torch.isneginf(expected_lse)
    assert torch.count_nonzero(out[empty]) == 0


def paged_kv(kv, device, generator):
    page_counts = [(len(tensor) + 127) // 128 for tensor in kv]
    physical = sum(page_counts)
    layout = torch.randperm(physical, generator=generator).int().split(page_counts)
    pages = torch.full((len(kv), max(page_counts)), -1, dtype=torch.int32)
    storage = torch.full((physical, 128, 256), torch.nan)
    for req, tensor in enumerate(kv):
        for slot, page in enumerate(layout[req]):
            tokens = tensor[slot * 128:(slot + 1) * 128]
            storage[page, :len(tokens)] = tokens
        pages[req, :page_counts[req]] = layout[req]
    # Keep a noncanonical physical page stride while maintaining valid rows.
    page_stride = 128 * 256 + 32
    backing = torch.empty((physical, page_stride), dtype=FP8, device=device)
    cache = backing.as_strided((physical, 128, 256), (page_stride, 256, 1))
    cache.copy_(storage.to(FP8).to(device))
    return cache, pages.to(device)


def scale_tensors(scales, device):
    return tuple(torch.tensor(v, dtype=torch.float32, device=device) for v in scales)


def check_attention_fp8_protocol(gfx938, *, prefill, splits):
    from msa import msa2_stage3_attention_fp8

    gen = torch.Generator().manual_seed(314)
    seq_lens = [0, 241, 2095, 0, 2048, 150, 16]
    if prefill:
        q_lengths = [0, 3, 2, 0, 2, 1, 1]
        selected_counts = [0, 7, 8, 127, 128, 9, 1, 8, 1]
    else:
        q_lengths = [0, 2, 2, 0, 2, 1, 1]
        selected_counts = [0, 7, 127, 128, 9, 1, 8, 1]
    counts = torch.tensor(selected_counts, dtype=torch.int32)
    ids = torch.full((sum(q_lengths), 128), 2147483647, dtype=torch.int32)
    row = 0
    for q_len, seq_len in zip(q_lengths, seq_lens):
        for i in range(q_len):
            frontier = (seq_len - q_len + i) // 16
            count = int(counts[row])
            if count:
                ids[row, :count - 1] = torch.randperm(frontier, generator=gen)[:count - 1]
                ids[row, count - 1] = frontier
            row += 1
    q = (torch.randn((len(ids), 128, 256), generator=gen) * 0.8).to(FP8).float()
    kv = [(torch.randn((n, 256), generator=gen) * 0.6).to(FP8).float() for n in seq_lens]
    scales = (0.73, 1.25, 0.9, 128.0, 0.08)
    qs, ks, vs, ps = scale_tensors(scales[:4], gfx938)
    args = (
        ids.to(gfx938), counts.to(gfx938), offsets(q_lengths, gfx938), device_int(seq_lens, gfx938),
        qs, ks, vs,
    )
    kwargs = dict(p_scale=ps, sm_scale=scales[-1], num_splits=splits, return_lse=True)
    reference_o, reference_lse = reference_attention(q, kv, ids, counts, q_lengths, seq_lens, scales, splits)
    if splits > 1:
        partial_o = torch.full(reference_o.shape, torch.nan, device=gfx938)
        partial_lse = torch.full(reference_lse.shape, torch.nan, device=gfx938)
        kwargs.update(partial_o=partial_o, partial_lse=partial_lse)
    q_gpu = q.to(FP8).to(gfx938)
    kv_gpu, pages = paged_kv(kv, gfx938, gen)
    paged = msa2_stage3_attention_fp8(q_gpu, kv_gpu, *args, page_table=pages, **kwargs)
    check_result(paged, reference_o, reference_lse)
    if prefill:
        math_o, math_lse = reference_math(q, kv, ids, counts, q_lengths, seq_lens, scales)
        # A nearly cancelling weighted V sum can have small magnitude even
        # when rounding P to E4M3 changes the output by more than one BF16 ULP.
        torch.testing.assert_close(paged[0].cpu().float(), math_o, rtol=0.05, atol=0.02)
        torch.testing.assert_close(paged[1].cpu(), math_lse, rtol=2e-6, atol=2e-4)
    if splits > 1:
        torch.testing.assert_close(partial_lse.cpu(), reference_lse, rtol=2e-6, atol=2e-4)
        torch.testing.assert_close(partial_o.cpu(), reference_o, rtol=0.02, atol=0.012)
        assert torch.count_nonzero(partial_o.cpu()[torch.isneginf(reference_lse)]) == 0

    flat = torch.cat(kv).unsqueeze(1).to(FP8).to(gfx938)
    shared_axis_args = (args[0].unsqueeze(0), args[1].unsqueeze(0), *args[2:])
    actual = msa2_stage3_attention_fp8(
        q_gpu, flat, *shared_axis_args, kv_indptr=offsets(seq_lens, gfx938), **kwargs,
    )
    torch.testing.assert_close(actual, paged, rtol=0, atol=0)


def check_stage1_stage2_stage3_chain(gfx938, *, prefill, splits, long_prefill=False):
    from msa import (
        msa2_stage1_block_max_fp8, msa2_stage1_compress_fp8, msa2_stage2_topk_select,
        msa2_stage3_attention_fp8, msa2_stage3_num_splits,
    )

    gen = torch.Generator().manual_seed(1503)
    # The long case has 2*CU+1 rows, an empty request and two causal frontiers.
    middle = 2 * torch.cuda.get_device_properties(gfx938).multi_processor_count - 1 if long_prefill else 3
    q_lengths = [0, middle, 2]
    seq_lens = [0, max(241, middle), 2070]
    index_pages, centers, scales, tail = page_caches(seq_lens, gfx938, gen)
    index_pages = index_pages.to(gfx938)
    seq = device_int(seq_lens, gfx938)
    cu = offsets(q_lengths, gfx938)
    raw_index = torch.randn((sum(seq_lens), 128), generator=gen).to(BF16).to(gfx938)
    probe = torch.randn(128, generator=gen).to(BF16).to(gfx938)
    q_index = torch.randn((sum(q_lengths), 16, 128), generator=gen).to(FP8).to(gfx938)
    msa2_stage1_compress_fp8(
        raw_index, probe, offsets(seq_lens, gfx938), torch.zeros_like(seq), index_pages, tail, centers, scales,
    )
    score, visible = msa2_stage1_block_max_fp8(q_index, centers, scales, cu, seq, index_pages, is_prefill=prefill)
    indices, lengths = msa2_stage2_topk_select(score, visible)
    assert lengths.tolist() == [
        min(128, pos // 16 + 1)
        for n, length in zip(q_lengths, seq_lens) for pos in range(length - n, length)
    ]
    q = torch.randn((sum(q_lengths), 128, 256), generator=gen).to(FP8).float()
    kv = [torch.randn((n, 256), generator=gen).to(FP8).float() for n in seq_lens]
    cache, pages = paged_kv(kv, gfx938, gen)
    if long_prefill:
        cache = cache.contiguous()  # Standard 32 KiB page stride for long_prefill_kernel.
    scales = (1.0, 1.0, 1.0, 32.0, 0.0625)
    qs, ks, vs, ps = scale_tensors(scales[:4], gfx938)
    actual = msa2_stage3_attention_fp8(
        q.to(FP8).to(gfx938), cache, indices, lengths, cu, seq, qs, ks, vs,
        page_table=pages, p_scale=ps, num_splits=splits, return_lse=True,
    )
    effective = splits or msa2_stage3_num_splits(len(q), len(seq_lens), pages.size(1) * 128)
    check_result(actual, *reference_attention(
        q, kv, indices.cpu(), lengths.cpu(), q_lengths, seq_lens, scales, effective,
    ))
