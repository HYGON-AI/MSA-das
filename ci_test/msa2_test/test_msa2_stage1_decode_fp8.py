"""gfx938 MSA2 Q8K8 decode, verify and cache-append correctness cases."""

import pytest
import torch

from stage1_fp8_reference import (
    BF16, DIM, FP8, check_cache, check_scores, device_int, gfx938, offsets, page_caches,
)
from suite_entry import run_correctness_file


def test_decode_across_blocks_pages_and_speculative_retry(gfx938):
    from msa import msa2_stage1_block_max_fp8, msa2_stage1_compress_fp8

    generator = torch.Generator().manual_seed(913)
    past = [15, 127, 190, 0, 2047]
    q_lengths = [2, 3, 0, 1, 19]
    lengths = [p + n for p, n in zip(past, q_lengths)]
    pages_cpu, cache, scales, raw_tail = page_caches(lengths, gfx938, generator)
    pages = pages_cpu.to(gfx938)
    probe = torch.randn(DIM, generator=generator).to(BF16)
    history = torch.randn(sum(past), DIM, generator=generator).to(BF16)
    probe_gpu = probe.to(gfx938)
    accepted_tail = msa2_stage1_compress_fp8(
        history.to(gfx938), probe_gpu, offsets(past, gfx938),
        device_int([0] * len(past), gfx938), pages, raw_tail, cache, scales,
    )
    saved_tail = accepted_tail.cpu()
    saved_cache = cache.view(torch.uint8).cpu()
    saved_scales = scales.cpu()
    q = torch.randn(sum(q_lengths), 16, DIM, generator=generator).to(FP8)
    cu = offsets(q_lengths, gfx938)
    seq = device_int(lengths, gfx938)
    previous = device_int(past, gfx938)
    for _ in range(2):
        # The second append rejects the first draft and retries from the same
        # accepted tail. Its newly completed blocks must replace stale codes.
        fresh = torch.randn(sum(q_lengths), DIM, generator=generator).to(BF16)
        next_tail = msa2_stage1_compress_fp8(
            fresh.to(gfx938), probe_gpu, cu, previous, pages, accepted_tail, cache, scales,
            max_new_tokens=max(q_lengths),
        )
        raw = [torch.cat((a, b)) for a, b in zip(history.split(past), fresh.split(q_lengths))]
        check_cache(raw, probe, pages_cpu, cache, scales, next_tail)
        torch.testing.assert_close(accepted_tail.cpu(), saved_tail, rtol=0, atol=0, equal_nan=True)
        for request, count in enumerate(past):
            blocks = torch.arange(count // 16)
            page = pages_cpu[request, blocks // 8].long()[:, None]
            slot = (blocks % 8)[:, None] * 4 + torch.arange(4)
            torch.testing.assert_close(cache.view(torch.uint8).cpu()[page, slot],
                                       saved_cache[page, slot], rtol=0, atol=0)
            torch.testing.assert_close(scales.cpu()[page, slot], saved_scales[page, slot],
                                       rtol=0, atol=0)
        result = msa2_stage1_block_max_fp8(
            q.to(gfx938), cache, scales, cu, seq, pages,
            max_kv_len=max(lengths), init_blocks=0, local_blocks=1, is_prefill=False,
        )
        check_scores(result, q, q_lengths, lengths, pages_cpu, cache, scales)
        prefill = msa2_stage1_block_max_fp8(
            q.to(gfx938), cache, scales, cu, seq, pages,
            max_kv_len=max(lengths), init_blocks=0, local_blocks=1,
        )
        torch.testing.assert_close(result, prefill, atol=0, rtol=0)


def test_decode_single_token_tail_and_completed_blocks(gfx938):
    from msa import msa2_stage1_compress_fp8

    # Cover every prior tail length, including requests with no new token.
    generator = torch.Generator().manual_seed(2026)
    past = list(range(16)) * 2
    counts = [1] * 16 + [0] * 16
    pages, cache, scales, tail = page_caches([16] * len(past), gfx938, generator)
    history = torch.randn((len(past), 16, DIM), generator=generator).to(BF16)
    tail.copy_(history)
    probe = torch.randn(DIM, generator=generator).to(BF16).to(gfx938)
    args = (probe, offsets(counts, gfx938), device_int(past, gfx938), pages.to(gfx938), tail)
    for _ in range(2):
        fresh = torch.randn((16, DIM), generator=generator).to(BF16).to(gfx938)
        other_cache, other_scales = cache.clone(), scales.clone()
        actual = msa2_stage1_compress_fp8(fresh, *args, cache, scales, max_new_tokens=1)
        expected = msa2_stage1_compress_fp8(fresh, *args, other_cache, other_scales, max_new_tokens=2)
        torch.testing.assert_close(cache.view(torch.uint8), other_cache.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(scales, other_scales, rtol=0, atol=0, equal_nan=True)
        valid = torch.arange(16) < (torch.tensor(past) + torch.tensor(counts))[:, None] % 16
        torch.testing.assert_close(actual.cpu()[valid], expected.cpu()[valid], rtol=0, atol=0)
        torch.testing.assert_close(tail.cpu(), history, rtol=0, atol=0)


def test_empty_append_and_query(gfx938):
    from msa import msa2_stage1_block_max_fp8, msa2_stage1_compress_fp8

    generator = torch.Generator().manual_seed(514)
    pages, cache, scales, tail = page_caches([3, 0], gfx938, generator)
    tail[0, :3] = 0.5
    cu = offsets([0, 0], gfx938)
    seq = device_int([3, 0], gfx938)
    pages = pages.to(gfx938)
    next_tail = msa2_stage1_compress_fp8(
        torch.empty((0, DIM), dtype=BF16, device=gfx938),
        torch.zeros(DIM, dtype=BF16, device=gfx938), cu, seq, pages, tail, cache, scales,
        max_new_tokens=0,
    )
    torch.testing.assert_close(next_tail[0, :3], tail[0, :3], rtol=0, atol=0)
    assert torch.isnan(scales).all().item()
    score, visible = msa2_stage1_block_max_fp8(
        torch.empty((0, 16, DIM), dtype=FP8, device=gfx938), cache, scales, cu, seq, pages,
        is_prefill=False,
    )
    assert score.shape == (0, 32)
    assert visible.shape == (0,)


def test_decode_graph_replays_live_lengths_and_page_table(gfx938):
    from msa import msa2_stage1_block_max_fp8

    q = torch.zeros((2, 16, DIM))
    q[:, 0, 0] = 1.0
    q = q.to(FP8).to(gfx938)
    cache = torch.zeros((2, 32, DIM))
    cache[0, 0, 0] = 2.0
    cache[1, 0, 0] = 4.0
    cache = cache.to(FP8).to(gfx938)
    scale = torch.ones((2, 32), device=gfx938)
    cu = offsets([2], gfx938)
    seq = device_int([17], gfx938)
    pages = device_int([[0]], gfx938)

    def launch():
        return msa2_stage1_block_max_fp8(
            q, cache, scale, cu, seq, pages, sm_scale=1.0,
            init_blocks=0, local_blocks=1, is_prefill=False,
        )

    with torch.cuda.device(gfx938):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            score, visible = launch()
        graph.replay()
        assert visible.tolist() == [1, 2]
        torch.testing.assert_close(score[:, 0].cpu(), torch.tensor([-torch.inf, 2.0 * 1.44269504]))

        seq.fill_(18)
        pages.fill_(1)
        graph.replay()
        assert visible.tolist() == [2, 2]
        torch.testing.assert_close(score[:, 0].cpu(), torch.full((2,), 4.0 * 1.44269504))


@pytest.mark.parametrize(("q_len", "width", "ragged"), [
    (1, 428, [0, 2, 1, 1]),  # 1712 single-row pages, one per wave.
    (1, 432, [0, 2, 1, 1]),  # 1728 pages, two per wave.
    (1, 513, [0, 2, 1, 1]),
    (1, 1025, [1, 0, 3, 0]),
    (1, 2049, [0, 0, 1, 3]),
    (2, 1025, [0, 3, 1, 4]),
    (8, 1025, [0, 7, 12, 13]),
])
def test_decode_graph_replays_cross_request_tiles(gfx938, q_len, width, ragged):
    """Keep launch shapes fixed while changing ownership of Q rows on replay."""
    from msa import msa2_stage1_block_max_fp8

    generator = torch.Generator().manual_seed(1938)
    regular = [q_len] * 4
    q = torch.randn((sum(regular), 16, DIM), generator=generator).to(FP8)
    query = q.to(gfx938)
    cache = torch.randn((64, 32, DIM), generator=generator).to(FP8).to(gfx938)
    scale = (torch.rand((64, 32), generator=generator) + 0.01).to(gfx938)
    # The padded strides cover 1, 2, 4 and 8 pages per wave. Only
    # non-forced pages need mappings, including an intentionally shared prefix.
    lengths = [513, 1522, 1025, 3185]
    table = torch.full((4, width), -1, dtype=torch.int32)
    for request, length in enumerate(lengths):
        stop = (length + 127) // 128
        table[request, 2:stop] = torch.randperm(64, generator=generator)[:stop - 2]
    table[:, 2] = 0
    pages = table.to(gfx938)
    seq = device_int(lengths, gfx938)
    cu = offsets(regular, gfx938)

    def launch():
        return msa2_stage1_block_max_fp8(
            query, cache, scale, cu, seq, pages, init_blocks=17, local_blocks=3,
            sm_scale=0.125, is_prefill=False,
        )

    with torch.cuda.device(gfx938):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = launch()
        for q_lengths in (regular, ragged, regular):
            cu.copy_(offsets(q_lengths, gfx938))
            graph.replay()
            check_scores(result, q, q_lengths, lengths, table, cache, scale,
                         init=17, local=3, sm_scale=0.125)


@pytest.mark.parametrize("q_lengths", [[1, 0, 5, 3], [3, 0, 6, 8]])
def test_decode_grouped_negative_scores_and_ragged_tail(gfx938, q_lengths):
    """Cover multi-row groups, a request boundary and a one-row tail."""
    from msa import msa2_stage1_block_max_fp8

    generator = torch.Generator().manual_seed(9421)
    lengths = [481, 0, 515, 884]
    # Five tiles of two or four Q rows and 1664 pages select eight pages per
    # wave. Only the first four to seven pages have live scores. Everything
    # else stays unmapped, including the empty request.
    table = torch.full((4, 1664), -1, dtype=torch.int32)
    for request, length in enumerate(lengths):
        n = (length + 127) // 128
        table[request, :n] = torch.randperm(16, generator=generator)[:n]

    # Negative scores catch uninitialized maxima and accidental zero padding.
    q = torch.randint(1, 5, (sum(q_lengths), 16, DIM), generator=generator).float().to(FP8)
    cache = -torch.randint(1, 6, (16, 32, DIM), generator=generator).float()
    cache = cache.to(FP8).to(gfx938)
    scales = (torch.rand((16, 32), generator=generator) + 0.125).to(gfx938)
    result = msa2_stage1_block_max_fp8(
        q.to(gfx938), cache, scales, offsets(q_lengths, gfx938), device_int(lengths, gfx938),
        table.to(gfx938), init_blocks=3, local_blocks=3, sm_scale=0.125, is_prefill=False,
    )
    check_scores(result, q, q_lengths, lengths, table, cache, scales,
                 init=3, local=3, sm_scale=0.125)


if __name__ == "__main__":
    run_correctness_file(__file__)
