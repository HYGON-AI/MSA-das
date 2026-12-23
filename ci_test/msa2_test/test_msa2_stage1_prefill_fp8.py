"""gfx938 MSA2 Q8K8 prefill correctness cases."""

import pytest
import torch

from stage1_fp8_reference import (
    BF16, DIM, FP8, check_cache, check_scores, device_int, gfx938, offsets, page_caches,
)
from suite_entry import run_correctness_file


@pytest.mark.parametrize(("init", "local"), [(0, 1), (1, 9)])
def test_prefill_pooled_scores(gfx938, init, local):
    from msa import msa2_stage1_block_max_fp8, msa2_stage1_compress_fp8

    generator = torch.Generator().manual_seed(438)
    lengths = [0, 141, 3, 247, 35, 0]
    pages_cpu, cache, scales, tail = page_caches(lengths, gfx938, generator)
    pages = pages_cpu.to(gfx938)
    probe = (torch.randn(DIM, generator=generator) * 0.8).to(BF16)
    raw = (torch.randn(sum(lengths), DIM, generator=generator) * 0.8).to(BF16)
    q = (torch.randn(sum(lengths), 16, DIM, generator=generator) * 0.6).to(FP8)
    cu = offsets(lengths, gfx938)
    seq = device_int(lengths, gfx938)
    next_tail = msa2_stage1_compress_fp8(
        raw.to(gfx938), probe.to(gfx938), cu, torch.zeros_like(seq), pages, tail, cache, scales,
    )
    check_cache(raw.split(lengths), probe, pages_cpu, cache, scales, next_tail)
    result = msa2_stage1_block_max_fp8(
        q.to(gfx938), cache, scales, cu, seq, pages,
        max_kv_len=247, sm_scale=0.125, init_blocks=init, local_blocks=local,
    )
    assert result[0].shape == (len(q), 32)
    check_scores(result, q, lengths, lengths, pages_cpu, cache, scales,
                 init=init, local=local, sm_scale=0.125)


def test_quantizer_zero_small_and_exact_fp8_rounding(gfx938):
    from msa import msa2_stage1_compress_fp8

    generator = torch.Generator().manual_seed(244)
    probe = torch.zeros(DIM, dtype=BF16)
    # Adjacent centers in the same block must preserve their own scales.
    samples = torch.zeros(16, DIM, dtype=BF16)
    samples[5, :6] = torch.tensor([2.0**-125, -(2.0**-126), 2.0**-129, 0.0, 2.0**-132, -1.0e-39])
    samples[11, :6] = torch.tensor([448.0, -448.0, 1.0625, 1.1875, 0.0009765625, 0.0029296875])
    samples[8, :6] = torch.tensor([3.0, -2.5, 1.1, 0.25, 0.0, -0.53])
    samples[14, 127] = -224.0
    raw = samples.repeat_interleave(4, dim=0)
    pages_cpu, cache, scales, tail = page_caches([64], gfx938, generator)
    next_tail = msa2_stage1_compress_fp8(
        raw.to(gfx938), probe.to(gfx938), offsets([64], gfx938), device_int([0], gfx938),
        pages_cpu.to(gfx938), tail, cache, scales,
    )
    check_cache([raw], probe, pages_cpu, cache, scales, next_tail, exact=True)
    assert scales[0, 0].item() == 1.0
    assert scales[0, 5].item() == 2.0**-126
    assert scales[0, 8].item() == pytest.approx(3.0 / 448)
    assert scales[0, 14].item() == 0.5
    assert torch.isnan(scales[0, 16:]).all().item()


@pytest.mark.parametrize("is_prefill", [True, False])
def test_each_center_has_one_scale(gfx938, is_prefill):
    from msa import msa2_stage1_block_max_fp8

    # All eight blocks share one page. Vary the winning head and center,
    # including the second panel, and give each center a distinct scale.
    q = torch.zeros(16, 16, DIM)
    q[torch.arange(16), torch.arange(16), 0] = torch.arange(1, 17).float()
    keys = torch.zeros(1, 32, DIM)
    blocks = torch.arange(8)
    winning = 4 * blocks + blocks % 4
    keys[0, winning, 0] = 8.0
    scales = torch.arange(1, 33, device=gfx938, dtype=torch.float32).view(1, 32) / 8
    pages = device_int([[0, -1]], gfx938)
    cu = offsets([16], gfx938)
    seq = device_int([144], gfx938)
    scores, visible = msa2_stage1_block_max_fp8(
        q.to(FP8).to(gfx938), keys.to(FP8).to(gfx938), scales, cu, seq, pages,
        init_blocks=0, local_blocks=1, sm_scale=1.0, is_prefill=is_prefill,
    )
    expected = q[:, :, 0].to(FP8).float().amax(dim=1, keepdim=True) * (winning + 1)
    torch.testing.assert_close(scores[:, :8].cpu(), expected * 1.44269504)
    assert visible.tolist() == [9] * 16
    assert torch.isneginf(scores[:, 8:]).all().item()


@pytest.mark.parametrize("is_prefill", [True, False])
def test_scale_before_center_max(gfx938, is_prefill):
    """The smaller raw dot wins after dequantization, including for negative dots."""
    from msa import msa2_stage1_block_max_fp8

    q = torch.ones(16, 16, DIM)
    k = torch.zeros(1, 32, DIM)
    k[0, :8, 0] = torch.tensor([8, 4, 1, 2, -1, -8, -4, -2])
    scales = torch.ones(1, 32)
    scales[0, [1, 4]] = 4
    scores, _ = msa2_stage1_block_max_fp8(
        q.to(FP8).to(gfx938), k.to(FP8).to(gfx938), scales.to(gfx938),
        offsets([16], gfx938), device_int([64], gfx938), device_int([[0]], gfx938),
        init_blocks=0, local_blocks=1, sm_scale=1.0, is_prefill=is_prefill,
    )
    expected = torch.tensor([16.0, -2.0]).expand(16, -1) * 1.44269504
    torch.testing.assert_close(scores[:, :2].cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(1, 8), (1, 16), (1, 32, 1), (2, 32)])
def test_reject_invalid_scale_shape(gfx938, shape):
    from msa import msa2_stage1_block_max_fp8, msa2_stage1_compress_fp8

    cache = torch.empty((1, 32, DIM), dtype=FP8, device=gfx938)
    invalid = torch.ones(shape, device=gfx938)
    pages = device_int([[0]], gfx938)
    cu = offsets([16], gfx938)
    with pytest.raises(RuntimeError, match="k_scale"):
        msa2_stage1_compress_fp8(
            torch.zeros((16, DIM), dtype=BF16, device=gfx938),
            torch.zeros(DIM, dtype=BF16, device=gfx938), cu, device_int([0], gfx938), pages,
            torch.empty((1, 16, DIM), dtype=BF16, device=gfx938), cache, invalid,
        )
    for is_prefill in (True, False):
        with pytest.raises(RuntimeError, match="k_scale"):
            msa2_stage1_block_max_fp8(
                torch.empty((16, 16, DIM), dtype=FP8, device=gfx938), cache, invalid, cu,
                device_int([16], gfx938), pages, is_prefill=is_prefill,
            )


def test_score_rejects_misaligned_fp8_view(gfx938):
    from msa import msa2_stage1_block_max_fp8

    q = torch.empty(16 * DIM + 1, dtype=torch.uint8, device=gfx938)[1:].view(FP8).view(1, 16, DIM)
    cache = torch.empty((1, 32, DIM), dtype=FP8, device=gfx938)
    scale = torch.empty((1, 32), device=gfx938)
    with pytest.raises(RuntimeError, match="8-byte aligned"):
        msa2_stage1_block_max_fp8(
            q, cache, scale, offsets([1], gfx938), device_int([1], gfx938), device_int([[0]], gfx938),
        )


@pytest.mark.parametrize(("target", "ragged"), [(1, False), (8, False), (32, False), (1, True)])
def test_prefill_mls_pages_and_split_boundaries(gfx938, monkeypatch, target, ragged):
    """Exercise BM256/128/64, full tiles, unmapped pages and cross-request rows."""
    from msa import msa2_stage1_block_max_fp8

    monkeypatch.setenv("MSA2_PREFILL_CTAS_PER_CU", str(target))
    generator = torch.Generator(device=gfx938).manual_seed(1938)
    if ragged:
        # Every BM256 tile crosses a request boundary, including odd pairs.
        q_lens = [7, 0, 9, 1, 6, 9] * 4
        lengths = [8111, 0, 899, 413, 401, 815] * 4
    else:
        q_lens = [257, 0, 31]
        lengths = [8111, 0, 899]
    width = 64
    count = width * len(lengths)
    pages = torch.randperm(count, generator=generator, device=gfx938, dtype=torch.int32)
    pages = pages.view(len(lengths), width)
    # The first two pages are fully forced. Neither path may dereference them.
    pages[:, :2] = -1
    for request, length in enumerate(lengths):
        pages[request, (length + 127) // 128:] = -1

    def shifted(rows):
        # The public ABI allows an 8-byte offset even for a 128-byte MLS row.
        data = torch.randn(rows * DIM + 8, generator=generator, device=gfx938)
        return data.to(FP8)[8:].view(rows, DIM)

    q = shifted(sum(q_lens) * 16).view(-1, 16, DIM)
    k = shifted(count * 32).view(count, 32, DIM)
    scales = torch.rand((count, 32), generator=generator, device=gfx938) + 0.01
    args = (q, k, scales, offsets(q_lens, gfx938), device_int(lengths, gfx938), pages)
    kwargs = dict(init_blocks=17, local_blocks=3, max_kv_len=max(lengths), sm_scale=0.125)
    expected = msa2_stage1_block_max_fp8(*args, **kwargs, is_prefill=False)
    actual = msa2_stage1_block_max_fp8(*args, **kwargs, is_prefill=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("rows", "width"), [(128, 128), (1152, 72)])
def test_prefill_four_page_reduction_and_refill(gfx938, monkeypatch, rows, width):
    """Check both panels, K prefetch and the 64-page ID batch boundary."""
    from msa import msa2_stage1_block_max_fp8

    # BM256 on 72 CUs. The short case gives 14-15 pages per split. The
    # single-split case has 63-72 active pages as the causal limit advances.
    monkeypatch.setenv("MSA2_PREFILL_CTAS_PER_CU", "1")
    seq_len = width * 128
    row = torch.arange(rows)
    # Rotate the winning head across tiles so both XOR steps must move
    # maxima to queries whose low lane bits differ from the head's.
    head = (row + row // 16) % 16
    q = torch.zeros(rows, 16, DIM)
    q[row, head, 0] = (head + 1).float()
    pages = torch.arange(width - 1, -1, -1)
    # Pages 64 apart must have different K values even for correct scales.
    peak = (torch.arange(width) % 15 + 1).float()
    block = torch.arange(8)
    keys = torch.zeros(width, 32, DIM)
    keys[:, 4 * block + block % 4, 0] = peak[:, None]
    peak_scales = torch.arange(1, width * 8 + 1, dtype=torch.float32).view(width, 8)
    scales = torch.ones(width, 32)
    scales[:, 4 * block + block % 4] = peak_scales

    scores, visible = msa2_stage1_block_max_fp8(
        q.to(FP8).to(gfx938), keys.to(FP8).to(gfx938), scales.to(gfx938),
        offsets([rows], gfx938), device_int([seq_len], gfx938), pages[None].int().to(gfx938),
        init_blocks=0, local_blocks=1, sm_scale=1.0, is_prefill=True,
    )
    expected_visible = (seq_len - rows + row) // 16 + 1
    scaled_peak = (peak[:, None] * peak_scales)[pages].reshape(-1)
    expected = (head[:, None] + 1) * scaled_peak * 1.44269504
    expected[torch.arange(width * 8) >= expected_visible[:, None] - 1] = -torch.inf
    torch.testing.assert_close(visible.cpu(), expected_visible.int())
    torch.testing.assert_close(scores.cpu(), expected, rtol=0, atol=0)


def test_prefill_mask_both_ends_and_empty_rows(gfx938, monkeypatch):
    """Cover both ends of a split, entirely masked tiles and a cross-request tail."""
    from msa import msa2_stage1_block_max_fp8

    # One split of 64 pages on gfx938. More than 32 masked pages require
    # multiple iterations even with four output floats per lane.
    monkeypatch.setenv("MSA2_PREFILL_CTAS_PER_CU", "1")
    q_lens = [1152, 16, 3, 5]
    lengths = [1152, 16, 3, 1100]
    init, local = 17, 3
    pages = torch.full((len(lengths), 64), -1, dtype=torch.int32)
    for request, length in enumerate(lengths):
        upper = (length + 15) // 16 - local
        if upper > init:
            pages[request, init // 8 : (upper + 7) // 8] = 0
    q = torch.ones((sum(q_lens), 16, DIM), device=gfx938).to(FP8)
    k = torch.ones((1, 32, DIM), device=gfx938).to(FP8)
    scales = torch.ones((1, 32), device=gfx938)
    scores, visible = msa2_stage1_block_max_fp8(
        q, k, scales, offsets(q_lens, gfx938), device_int(lengths, gfx938), pages.to(gfx938),
        init_blocks=init, local_blocks=local, sm_scale=1.0, is_prefill=True,
    )

    positions = torch.cat([torch.arange(n - m, n) for m, n in zip(q_lens, lengths)])
    expected_visible = positions // 16 + 1
    blocks = torch.arange(64 * 8)
    active = (blocks >= init) & (blocks < expected_visible[:, None] - local)
    expected = torch.full(active.shape, -torch.inf)
    expected[active] = DIM * 1.44269504
    torch.testing.assert_close(visible.cpu(), expected_visible.int())
    torch.testing.assert_close(scores.cpu(), expected)


@pytest.mark.parametrize("width", [72, 648])
def test_prefill_graph_replays_partial_and_empty_page_groups(gfx938, monkeypatch, width):
    """Reuse one BM256 graph across empty, partial and full four-page groups."""
    from msa import msa2_stage1_block_max_fp8

    # Four Q tiles and 18 splits on 72 CUs. The 36-page split needs two
    # iterations to mask all its rows, including tiles that write in reverse.
    monkeypatch.setenv("MSA2_PREFILL_CTAS_PER_CU", "1")
    rows = 64
    init, local = 3, 2
    q = torch.ones((rows, 16, DIM), device=gfx938).to(FP8)
    k = torch.zeros(2, 32, DIM)
    k[0, :, 0], k[1, :, 0] = -1, -2
    k = k.to(FP8).to(gfx938)
    # All scores are negative. The last center wins after restoring its scale.
    scales = torch.tensor([4.0, 2.0, 3.0, 1.0], device=gfx938).repeat(2, 8)
    cu = offsets([rows], gfx938)
    seq = device_int([rows], gfx938)
    pages = torch.full((1, width), -1, device=gfx938, dtype=torch.int32)

    def launch():
        return msa2_stage1_block_max_fp8(
            q, k, scales, cu, seq, pages, init_blocks=init, local_blocks=local,
            sm_scale=1.0, is_prefill=True,
        )

    with torch.cuda.device(gfx938):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            scores, visible = launch()

        blocks = torch.arange(width * 8)
        for i, length in enumerate((512, 545, rows, width * 128, width // 18 * 128 + 33, 513)):
            expected_visible = (torch.arange(rows) + length - rows) // 16 + 1
            upper = expected_visible - local
            ids = (torch.arange(width, dtype=torch.int32) + i) % 2
            live = (blocks >= init) & (blocks < upper[:, None])
            expected = -(ids[blocks // 8] + 1).float() * 1.44269504
            expected = torch.where(live, expected, -torch.inf)

            ids[~live.any(0).view(width, 8).any(1)] = -1
            seq.fill_(length)
            pages.copy_(ids[None])
            scores.fill_(torch.nan)
            visible.fill_(-1)
            graph.replay()
            torch.testing.assert_close(visible.cpu(), expected_visible.int())
            torch.testing.assert_close(scores.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    run_correctness_file(__file__)
