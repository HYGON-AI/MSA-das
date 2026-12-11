"""Exact FP32 Top128 and optional main KV expansion on gfx938."""

import pytest
import torch

from stage1_fp8_reference import BF16, DIM, FP8, device_int, gfx938, offsets, page_caches
from suite_entry import run_correctness_file


def reference_topk(score, visible, init, local):
    score, visible = score.cpu(), visible.tolist()
    indices = torch.full((len(visible), 128), -1, dtype=torch.int32)
    lengths = torch.tensor([min(v, 128) for v in visible], dtype=torch.int32)
    for row, v in enumerate(visible):
        if v <= 128:
            selected = list(range(v))
        else:
            values = score[row].tolist()
            candidates = range(init, v - local)
            chosen = sorted(candidates, key=lambda b: (-values[b], b))[: 128 - init - local]
            selected = list(range(init)) + sorted(chosen) + list(range(v - local, v))
        indices[row, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
    return indices, lengths


def check_topk(actual, score, visible, init, local):
    expected = reference_topk(score, visible, init, local)
    torch.testing.assert_close(tuple(t.cpu() for t in actual), expected, rtol=0, atol=0)
    return expected


@pytest.mark.parametrize(("init", "local"), [(0, 1), (1, 9), (126, 1), (127, 1), (0, 128)])
def test_exact_topk_tile_and_length_boundaries(gfx938, init, local):
    from msa import msa2_stage2_topk_select

    forced = init + local
    lengths = [0, 1, 127, 128, 129, 383, 384, 385,
               1023 + forced, 1024 + forced, 1025 + forced, 65536, 65536, 65536, 65536]
    # Odd stride and excluded NaNs exercise the exact scan bounds.
    score = torch.full((len(lengths), 65539), torch.nan, dtype=torch.float32)
    generator = torch.Generator().manual_seed(529)
    for row, v in enumerate(lengths):
        if v > 128 and forced < 128:
            score[row, init : v - local] = torch.randint(-10, 11, (v - forced,), generator=generator)
    if forced < 128:
        count = 65536 - forced
        score[-4, init : 65536 - local].fill_(-torch.inf)
        score[-3, init : 65536 - local] = torch.arange(count)
        score[-2, init : 65536 - local] = torch.arange(count, 0, -1)
        score[-1, init : 65536 - local].fill_(torch.inf)

    visible = device_int(lengths, gfx938)
    scores_gpu = score.to(gfx938)
    check_topk(msa2_stage2_topk_select(scores_gpu, visible, init, local), score, visible, init, local)
    assert torch.equal(scores_gpu.cpu().view(torch.int32), score.view(torch.int32))


def test_exact_topk_fp32_bits_and_zero_ties(gfx938):
    from msa import msa2_stage2_topk_select

    visible = device_int([3100] * 4, gfx938)
    score = torch.zeros((4, 3136), dtype=torch.float32)
    # These positive and negative FP32 neighbors round to the same BF16 and FP16.
    for row, value in enumerate((1.0, -1.0)):
        score[row].fill_(value)
        score[row, 2500:2800] = torch.nextafter(torch.tensor(value), torch.tensor(torch.inf))
    score[2, ::2] = -0.0
    score[2, 4:20] = -(2.0**-149)
    score[2, 2700:2710] = 2.0**-149
    score[2, 3000] = torch.inf
    score[2, 3001] = -torch.inf
    score[3, ::2] = -0.0
    score[3, 1:3091] -= 2.0**-149
    score[3, 2500:2510] = -(2.0**-148)
    check_topk(msa2_stage2_topk_select(score.to(gfx938), visible), score, visible, 1, 9)


def test_topk_invalid_rows_and_empty_shapes(gfx938):
    from msa import msa2_stage2_topk_select

    score = torch.zeros((5, 2048), dtype=torch.float32)
    score[0, 1451] = torch.nan  # Late candidate after the first compaction.
    score[1, 128] = -torch.nan
    score[4].fill_(torch.nan)  # Short rows take all blocks without reading scores.
    actual = msa2_stage2_topk_select(score.to(gfx938), device_int([1500, 160, -1, 2049, 7], gfx938))
    assert actual[1].tolist() == [-1, -1, -1, -1, 7]
    assert actual[0].tolist() == [[-1] * 128] * 4 + [list(range(7)) + [-1] * 121]

    scores = torch.empty((1, 65537), dtype=torch.float32, device=gfx938)
    indices, lengths = msa2_stage2_topk_select(scores, device_int([65537], gfx938))
    assert (indices == -1).all().item() and lengths.item() == -1

    for r in (0, 2):
        indices, lengths = msa2_stage2_topk_select(
            torch.empty((r, 0), dtype=torch.float32, device=gfx938), device_int([0] * r, gfx938),
        )
        assert indices.shape == (r, 128) and lengths.shape == (r,)
        assert indices.tolist() == [[-1] * 128] * r and lengths.tolist() == [0] * r

    scores = score.to(gfx938)
    visible = device_int([1] * len(scores), gfx938)
    with pytest.raises(RuntimeError, match="forced blocks"):
        msa2_stage2_topk_select(scores, visible, 127, 2)
    with pytest.raises(RuntimeError, match="visible_blocks"):
        msa2_stage2_topk_select(scores, visible.long())
    with pytest.raises(RuntimeError, match="memory location"):
        msa2_stage2_topk_select(scores, visible, out_lengths=visible)


def reference_expand(indices, lengths, q_lengths, seq_lens, pages):
    expected = torch.full((len(indices), 2048), -1, dtype=torch.int32)
    row = 0
    for request, (q_len, seq_len) in enumerate(zip(q_lengths, seq_lens)):
        for q in range(q_len):
            position = seq_len - q_len + q
            for slot, block in enumerate(indices[row, : max(0, lengths[row])].tolist()):
                if block < 0:
                    continue
                page, in_page = divmod(block, 8)
                if page >= pages.shape[1] or pages[request, page] < 0:
                    continue
                for token in range(16):
                    if block * 16 + token <= position:
                        expected[row, slot * 16 + token] = pages[request, page] * 128 + in_page * 16 + token
            row += 1
    return expected


def test_expand_discrete_blocks_partial_frontier_and_padding(gfx938):
    from msa import msa2_expand_block_indexes

    q_lengths = [0, 2, 0, 3, 0]
    seq_lens = [0, 150, 0, 161, 0]
    pages = torch.tensor([[-1, -1], [7, 1], [-1, -1], [3, 5], [-1, -1]], dtype=torch.int32)
    indices = torch.full((5, 128), 2, dtype=torch.int32)
    indices[:, 1] = 9
    indices[-1, 2] = 10  # Missing logical page, only the final token would be visible.
    lengths = torch.tensor([2, 2, 0, -1, 3], dtype=torch.int32)
    actual = msa2_expand_block_indexes(
        indices.to(gfx938), lengths.to(gfx938), offsets(q_lengths, gfx938),
        device_int(seq_lens, gfx938), pages.to(gfx938),
    )
    expected = reference_expand(indices, lengths, q_lengths, seq_lens, pages)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert actual[0, :32].tolist() == list(range(928, 944)) + list(range(144, 149)) + [-1] * 11


@pytest.mark.parametrize("is_prefill", [True, False], ids=["prefill", "decode"])
def test_q8k8_stage1_to_topk_and_main_kv_expand(gfx938, is_prefill):
    from msa import (
        msa2_expand_block_indexes, msa2_stage1_block_max_fp8, msa2_stage1_compress_fp8,
        msa2_stage2_topk_select,
    )

    generator = torch.Generator().manual_seed(784)
    seq_lens = [0, 2050, 65, 0, 2205, 18000]
    q_lengths = [0, 6, 3, 0, 9, 11]
    index_pages, cache, scales, tail = page_caches(seq_lens, gfx938, generator)
    main_pages = torch.full_like(index_pages, -1)
    for request, seq_len in enumerate(seq_lens):
        n_pages = (seq_len + 127) // 128
        main_pages[request, :n_pages] = torch.arange(n_pages - 1, -1, -1) + request * index_pages.shape[1]
    index_pages = index_pages.to(gfx938)
    lengths = device_int(seq_lens, gfx938)
    raw = torch.randn(sum(seq_lens), DIM, generator=generator).to(BF16).to(gfx938)
    probe = torch.randn(DIM, generator=generator).to(BF16).to(gfx938)
    q = torch.randn(sum(q_lengths), 16, DIM, generator=generator).to(FP8).to(gfx938)
    msa2_stage1_compress_fp8(
        raw, probe, offsets(seq_lens, gfx938), torch.zeros_like(lengths), index_pages, tail, cache, scales,
    )
    cu_q = offsets(q_lengths, gfx938)
    init, local = 3, 7
    score, visible = msa2_stage1_block_max_fp8(
        q, cache, scales, cu_q, lengths, index_pages, max_kv_len=max(seq_lens),
        init_blocks=init, local_blocks=local, is_prefill=is_prefill,
    )
    assert min(visible.tolist()) < 128 < max(visible.tolist())
    selected = msa2_stage2_topk_select(score, visible, init, local)
    expected = check_topk(selected, score, visible, init, local)
    actual = msa2_expand_block_indexes(*selected, cu_q, lengths, main_pages.to(gfx938))
    torch.testing.assert_close(
        actual.cpu(), reference_expand(*expected, q_lengths, seq_lens, main_pages), rtol=0, atol=0,
    )


def test_topk_graph_replays_live_visibility_and_scores(gfx938):
    from msa import msa2_stage2_topk_select

    score = torch.zeros((2, 192), device=gfx938, dtype=torch.float32)
    visible = device_int([130, 127], gfx938)
    indices = torch.empty((2, 128), device=gfx938, dtype=torch.int32)
    lengths = torch.empty_like(visible)
    with torch.cuda.device(gfx938):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            out = msa2_stage2_topk_select(score, visible, out_indices=indices, out_lengths=lengths)
        torch.cuda.current_stream().wait_stream(stream)
        assert out[0].data_ptr() == indices.data_ptr() and out[1].data_ptr() == lengths.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            msa2_stage2_topk_select(score, visible, out_indices=indices, out_lengths=lengths)
        graph.replay()
        check_topk(out, score, visible, 1, 9)

        visible.copy_(device_int([131, 0], gfx938))
        score[0, 120] = 10.0
        graph.replay()
        check_topk(out, score, visible, 1, 9)


if __name__ == "__main__":
    run_correctness_file(__file__)
