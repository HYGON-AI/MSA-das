"""Standalone gfx938 MSA2 Q8KV8 prefill correctness tests."""

import pytest
import torch

from stage1_fp8_reference import BF16, FP8, device_int, gfx938, offsets
from stage3_fp8_reference import (
    check_attention_fp8_protocol, check_result, check_stage1_stage2_stage3_chain,
    paged_kv, reference_attention, scale_tensors,
)
from suite_entry import run_correctness_file


def test_prefill_fp8_paged_and_flat(gfx938):
    check_attention_fp8_protocol(gfx938, prefill=True, splits=1)


@pytest.mark.parametrize(("layout", "p_scale"), [("paged", 128.0), ("flat_offset8", 96.25)])
def test_prefill_lds_dispatch_boundary(gfx938, layout, p_scale):
    from msa import msa2_stage3_attention_fp8

    # One extra row moves the same prefix from the 32 KiB to the 20 KiB
    # kernel. Adjust seq_lens with q_len to preserve every causal frontier.
    rows = 2 * torch.cuda.get_device_properties(gfx938).multi_processor_count + 1
    past = 2149
    gen = torch.Generator().manual_seed(1048)
    q = torch.randn((rows, 128, 256), generator=gen).to(FP8)
    kv = torch.randn((past + rows, 256), generator=gen).to(FP8)
    ids = torch.full((rows, 128), -1, dtype=torch.int32)
    counts = torch.full((rows,), 128, dtype=torch.int32)
    for i in range(rows):
        frontier = (past + i) // 16
        ids[i, :-1] = torch.randperm(frontier, generator=gen)[:127]
        ids[i, -1] = frontier
    # Invalidate individual slots on both sides of the block map boundary.
    # The two neighboring tiles must broadcast their own per-block counts.
    ids[-5, [56, 63, 64, 71]] = -1
    # Exercise a skipped inner tile, a partial group, and a fully empty row.
    ids[-4, 64:72] = -1
    counts[-3] = 17
    ids[-3, 17:] = -1
    counts[-2] = 0
    ids[-2] = -1

    if layout == "paged":
        q_gpu = q.to(gfx938)
        cache, pages = paged_kv([kv.float()], gfx938, gen)
        address = dict(page_table=pages)
    else:
        def shifted(tensor):
            buf = torch.empty(tensor.numel() + 8, device=gfx938, dtype=FP8)
            return buf[8:].view_as(tensor).copy_(tensor)

        q_gpu = shifted(q)
        cache = shifted(kv).unsqueeze(1)
        address = dict(kv_indptr=offsets([len(kv)], gfx938))

    scales = (0.75, 1.0, 0.5, p_scale, 1 / 16)
    qs, ks, vs, ps = scale_tensors(scales[:4], gfx938)
    ids_gpu, counts_gpu = ids.to(gfx938), counts.to(gfx938)

    def attend(n):
        return msa2_stage3_attention_fp8(
            q_gpu[:n], cache, ids_gpu[:n], counts_gpu[:n], offsets([n], gfx938),
            device_int([past + n], gfx938), qs, ks, vs, p_scale=ps, return_lse=True, **address,
        )

    compact = attend(rows)
    full = attend(rows - 1)
    for new, old in zip(compact, full):
        torch.testing.assert_close(new[:-1], old, rtol=0, atol=0)
    check_result(tuple(x[-5:] for x in compact), *reference_attention(
        q[-5:].float(), [kv.float()], ids[-5:], counts[-5:], [5], [len(kv)], scales,
    ))


@pytest.mark.parametrize("byte_offset", [0, 8, 16])
def test_prefill_missing_pages_and_alignment(gfx938, byte_offset):
    from msa import msa2_stage3_attention_fp8

    # Page 1 is missing and page 2 maps outside the cache. After moving the
    # tail to the front, row 0 ends with empty tiles and row 5 skips one
    # between two live tiles. Both paths must finish the pending PV groups.
    gen = torch.Generator().manual_seed(620)
    rows, length = 6, 397
    q = torch.randn((rows, 128, 256), generator=gen).to(FP8)
    tokens = torch.randn((length, 256), generator=gen).to(FP8)
    physical = torch.full((2, 128, 256), torch.nan, dtype=FP8)
    physical[0] = tokens[:128]
    physical[1, :13] = tokens[384:]

    def copy_with_offset(tensor):
        storage = torch.empty(tensor.numel() + byte_offset, device=gfx938, dtype=FP8)
        return storage[byte_offset:].view_as(tensor).copy_(tensor)

    indices = torch.full((rows, 128), -1, dtype=torch.int32)
    indices[0, :25] = torch.arange(25)
    indices[1, :8] = torch.tensor([0, 8, 1, 16, 5, 20, 10, 24])
    indices[2, :8] = torch.arange(16, 24)
    indices[5, :17] = torch.tensor([*range(8, 16), *range(8), 24])
    counts = torch.tensor([25, 8, 8, -1, 0, 17], dtype=torch.int32)
    scales = (0.75, 1.0, 0.5, 128.0, 1 / 16)
    qs, ks, vs, ps = scale_tensors(scales[:4], gfx938)
    # The output can be contiguous without 16-byte alignment.
    backing = torch.full((rows * 128 * 192 + 2,), -7, dtype=BF16, device=gfx938)
    out = backing[1:-1].view(rows, 128, 192)
    result = msa2_stage3_attention_fp8(
        copy_with_offset(q), copy_with_offset(physical), indices.to(gfx938), counts.to(gfx938),
        offsets([rows], gfx938), device_int([length], gfx938), qs, ks, vs,
        page_table=device_int([[0, -1, 7, 1]], gfx938), p_scale=ps, out=out, return_lse=True, num_splits=1,
    )
    assert result[0].data_ptr() == out.data_ptr()
    assert backing[0].item() == backing[-1].item() == -7
    # Keep the original tile boundaries when omitting invalid slots.
    valid = indices.masked_fill((indices >= 8) & (indices < 24), -1)
    check_result(result, *reference_attention(
        q.float(), [tokens.float()], valid, counts, [rows], [length], scales,
    ))


def test_prefill_empty_batch(gfx938):
    from msa import msa2_stage3_attention_fp8

    q = torch.empty((0, 128, 256), dtype=FP8, device=gfx938)
    kv = torch.empty((0, 128, 256), dtype=FP8, device=gfx938)
    empty = device_int([], gfx938)
    scale = scale_tensors((1.0, 1.0, 0.5), gfx938)
    out, lse = msa2_stage3_attention_fp8(
        q, kv, empty.reshape(0, 128), empty, offsets([], gfx938), empty, *scale,
        page_table=empty.reshape(0, 0),
    )
    assert out.shape == (0, 128, 192) and lse is None


def test_prefill_stage1_stage2_stage3_chain(gfx938):
    check_stage1_stage2_stage3_chain(gfx938, prefill=True, splits=1)


if __name__ == "__main__":
    run_correctness_file(__file__)
