"""Standalone gfx938 MSA2 Q8KV8 decode, verify, and split-KV correctness tests."""

import pytest
import torch

from stage1_fp8_reference import BF16, FP8, device_int, gfx938, offsets
from stage3_fp8_reference import (
    check_attention_fp8_protocol, check_result, check_stage1_stage2_stage3_chain,
    paged_kv, reference_attention, scale_tensors,
)
from suite_entry import run_correctness_file


@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16])
def test_decode_fp8_paged_and_flat(gfx938, splits):
    check_attention_fp8_protocol(gfx938, prefill=False, splits=splits)


def test_decode_split_policy(gfx938):
    from msa import msa2_stage3_num_splits as choose

    assert choose(0, 0) == 1
    assert choose(16, 1) == 4 and choose(17, 1) == 1
    assert choose(1, 1) == choose(2, 2) == choose(2, 1, 16384) == 16
    assert choose(3, 1) == choose(7, 7) == 8
    assert choose(8, 8) == choose(17, 2) == 4
    assert choose(18, 18) == 2
    assert choose(19, 19) == choose(31, 31) == 4
    assert choose(32, 2) == choose(36, 3) == 2
    assert choose(37, 3) == choose(512, 32) == 1
    for rows in (1, 2):
        capacities = (0, 128, 256, 512, 1024, 1025, 2047, 2048)
        assert [choose(rows, rows, k) for k in capacities] == [1, 1, 2, 4, 8, 16, 16, 16]
    assert choose(11, 1, 1920) == 8 and choose(12, 1, 1920) == 4
    assert choose(45, 5, 1920) == 2 and choose(46, 5, 1920) == 1
    assert choose(16, 16, 512) == choose(32, 32, 1024) == 1
    for args in ((1, 0, 128), (-1, 1, 128), (1, 1, -1)):
        with pytest.raises(RuntimeError):
            choose(*args)


@pytest.mark.parametrize(("batch", "q_len", "kv_len", "splits"), [
    (1, 1, 1024, 8), (1, 1, 1025, 16), (1, 1, 2048, 16), (2, 1, 2048, 16),
    (1, 2, 2048, 16), (3, 1, 2048, 8), (8, 1, 2048, 4), (18, 1, 2048, 2),
    (4, 3, 2048, 4), (2, 16, 2048, 2), (3, 15, 2048, 1), (4, 16, 2048, 1),
    (8, 16, 2048, 1), (10, 16, 2048, 1),  # Short queries with 128 and 160 packed rows.
    (2, 1, 129, 2), (4, 1, 512, 4), (16, 1, 512, 1),
])
def test_decode_auto_split(gfx938, batch, q_len, kv_len, splits):
    from msa import msa2_stage3_attention_fp8

    rows = batch * q_len
    gen = torch.Generator().manual_seed(938)
    q = torch.randn((rows, 128, 256), generator=gen).to(FP8).to(gfx938)
    kv = [torch.randn((kv_len, 256), generator=gen) for _ in range(batch)]
    cache, pages = paged_kv(kv, gfx938, gen)
    flat = torch.cat(kv).unsqueeze(1).to(FP8).to(gfx938)
    ids = torch.arange(128, device=gfx938, dtype=torch.int32).repeat(rows, 1)
    counts = device_int([(kv_len + 15) // 16] * rows, gfx938)
    scales = scale_tensors((1.0, 1.0, 0.5, 128.0), gfx938)
    args = (ids, counts, offsets([q_len] * batch, gfx938), device_int([kv_len] * batch, gfx938), *scales[:3])
    kwargs = dict(page_table=pages, p_scale=scales[3], return_lse=True)
    expected = msa2_stage3_attention_fp8(q, cache, *args, **kwargs, num_splits=splits)
    # Exercise the default with internal workspace, and explicit zero with caller buffers.
    # The reference above uses padded pages. Exercise packed KV addressing here.
    actual = msa2_stage3_attention_fp8(q, cache.contiguous(), *args, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    parts = {}
    if splits > 1:
        parts["partial_o"] = torch.empty((rows, splits, 128, 192), device=gfx938)
        parts["partial_lse"] = torch.empty((rows, splits, 128), device=gfx938)
    actual = msa2_stage3_attention_fp8(
        q, flat, *args, kv_indptr=offsets([kv_len] * batch, gfx938), p_scale=scales[3],
        num_splits=0, return_lse=True, **parts,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="partial_lse|split buffers"):
        msa2_stage3_attention_fp8(q, cache, *args, **kwargs, partial_lse=torch.empty((rows, 1, 128), device=gfx938))
    for invalid in (3, 32):
        with pytest.raises(RuntimeError, match="num_splits"):
            msa2_stage3_attention_fp8(q, cache, *args, **kwargs, num_splits=invalid)


@pytest.mark.parametrize(("splits", "grid_num", "grid_den"), [
    (1, 1, 2), (2, 1, 2), (4, 1, 2), (8, 1, 2),
    (2, 1, 1), (4, 1, 1), (8, 1, 1), (16, 1, 1),
    (2, 4, 3), (4, 4, 3), (8, 4, 3),
])
def test_decode_head_tile_boundary(gfx938, splits, grid_num, grid_den):
    from msa import msa2_stage3_attention_fp8

    # Cross R*S = CU/2, CU and 4*CU/3 to exercise double buffering,
    # BM128 and wave priority. Keep the prefix unchanged.
    cus = torch.cuda.get_device_properties(gfx938).multi_processor_count
    limit = grid_num * cus // (grid_den * splits)
    rows = limit + 1
    gen = torch.Generator().manual_seed(938)
    q = torch.randn((rows, 128, 256), generator=gen).to(FP8)
    kv = torch.randn((2192, 256), generator=gen).to(FP8).float()
    cache, pages = paged_kv([kv], gfx938, gen)
    pages = pages.expand(rows, -1).contiguous()
    seq = [len(kv) - i % 16 for i in range(rows)]
    ids = torch.full((rows, 128), -1, dtype=torch.int32)
    counts = torch.full((rows,), 128, dtype=torch.int32)
    checked = min(5, limit)  # Small grids can have fewer than five rows.
    sample = slice(limit - checked, limit)
    counts[sample] = torch.tensor([128, 127, 65, 9, 0][:checked])
    for i, length in enumerate(seq):
        count = int(counts[i])
        if count:
            frontier = (length - 1) // 16
            ids[i, :count - 1] = torch.randperm(frontier, generator=gen)[:count - 1]
            ids[i, count - 1] = frontier
    # Include a skipped interior tile and a hole across the 64-slot boundary.
    ids[sample.start, 40:48] = -1
    ids[sample.start + 1, 63:65] = -1
    scales = (0.75, 1.0, 0.5, 96.25, 1 / 16)
    qs, ks, vs, ps = scale_tensors(scales[:4], gfx938)
    q_gpu, ids_gpu, counts_gpu = q.to(gfx938), ids.to(gfx938), counts.to(gfx938)

    def attend(n):
        parts = {}
        if splits > 1:
            # The API accepts contiguous FP32 buffers with a four-byte offset.
            storage = torch.full((n * splits * 128 * 192 + 2,), -3.0, device=gfx938)
            parts["partial_o"] = storage[1:-1].view(n, splits, 128, 192)
            parts["partial_lse"] = torch.full((n, splits, 128), torch.nan, device=gfx938)
        out, lse = msa2_stage3_attention_fp8(
            q_gpu[:n], cache, ids_gpu[:n], counts_gpu[:n], offsets([1] * n, gfx938),
            device_int(seq[:n], gfx938), qs, ks, vs, p_scale=ps, page_table=pages[:n],
            num_splits=splits, return_lse=True, **parts,
        )
        if splits > 1:
            assert storage[0].item() == storage[-1].item() == -3.0
        return out, lse, *parts.values()

    small, large = attend(limit), attend(rows)
    for a, b in zip(small, large):
        torch.testing.assert_close(a, b[:-1], rtol=0, atol=0)
    expected = reference_attention(
        q[sample].float(), [kv] * checked, ids[sample], counts[sample], [1] * checked, seq[sample], scales, splits,
    )
    check_result(tuple(x[sample] for x in small[:2]), *expected)
    if splits > 1:
        torch.testing.assert_close(small[2][sample].cpu(), expected[0], rtol=0.02, atol=0.012)
        torch.testing.assert_close(small[3][sample].cpu(), expected[1], rtol=2e-6, atol=2e-4)


@pytest.mark.parametrize(("splits", "effective"), [(0, 4), (4, 4), (0, 16), (16, 16)])
def test_decode_graph_replay(gfx938, splits, effective):
    from msa import msa2_stage3_attention_fp8

    q = torch.zeros((1, 128, 256), device=gfx938).to(FP8)
    values = torch.full((2, 128, 256), torch.nan)
    values[1, 0] = torch.arange(256).float() / 16
    values[1, 1] = 3.0
    kv = values.to(FP8).to(gfx938)
    scale = scale_tensors((1.0, 1.0, 0.5), gfx938)
    ids = torch.zeros((1, 128), device=gfx938, dtype=torch.int32)
    count = device_int([1], gfx938)
    cu = offsets([1], gfx938)
    seq = device_int([1], gfx938)
    # Auto uses page capacity even as the live length changes on the device.
    width = effective if splits == 0 else 1
    pages = device_int([[1] + [-1] * (width - 1)], gfx938)
    output = torch.empty((1, 128, 192), dtype=BF16, device=gfx938)
    lse = torch.empty((1, 128), device=gfx938)
    partial_o = torch.empty((1, effective, 128, 192), device=gfx938)
    partial_lse = torch.empty((1, effective, 128), device=gfx938)

    def launch():
        return msa2_stage3_attention_fp8(
            q, kv, ids, count, cu, seq, *scale, page_table=pages, num_splits=splits, return_lse=True,
            out=output, out_lse=lse, partial_o=partial_o, partial_lse=partial_lse,
        )

    with torch.cuda.device(gfx938):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            returned = launch()
        torch.cuda.current_stream().wait_stream(stream)
        assert returned[0].data_ptr() == output.data_ptr() and returned[1].data_ptr() == lse.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        graph.replay()
        expected_v = values[1, 0, 64:].to(FP8).float()
        torch.testing.assert_close(output.cpu(), (expected_v * 0.5).to(BF16).expand_as(output))
        assert torch.count_nonzero(lse.cpu()) == 0
        # A single live N128 tile belongs to the last split.
        assert torch.count_nonzero(partial_o[:, :-1]).item() == 0
        assert torch.isneginf(partial_lse[:, :-1]).all().item()
        assert torch.count_nonzero(partial_lse[:, -1]).item() == 0

        seq.fill_(2)
        graph.replay()
        expected_v = (expected_v + 3.0) * 0.25
        torch.testing.assert_close(output.cpu(), expected_v.to(BF16).expand_as(output))
        torch.testing.assert_close(lse.cpu(), torch.full((1, 128), torch.log(torch.tensor(2.0))))

        zeroed, current_lse = msa2_stage3_attention_fp8(
            q, kv, ids, count, cu, seq, *scale, p_scale=torch.zeros_like(scale[0]),
            page_table=pages, return_lse=True,
        )
        assert torch.count_nonzero(zeroed).item() == 0
        torch.testing.assert_close(current_lse, lse)

        count.zero_()
        graph.replay()
        assert torch.count_nonzero(output).item() == 0 and torch.isneginf(lse).all().item()
        assert torch.count_nonzero(partial_o).item() == 0 and torch.isneginf(partial_lse).all().item()


@pytest.mark.parametrize("batch", [5, 10, 19])
def test_verify8_graph_ragged(gfx938, batch):
    from msa import msa2_stage3_attention_fp8

    # Hit the three unsplit BM128 kernels. Change the ownership of rows
    # without changing the launch shape or recapturing the graph.
    gen = torch.Generator().manual_seed(938 + batch)
    rows = 8 * batch
    q = torch.randn((rows, 128, 256), generator=gen).to(FP8)
    seq_lens = [161 - i % 7 for i in range(batch)]
    kv = [torch.randn((n, 256), generator=gen).to(FP8).float() for n in seq_lens]
    cache, pages = paged_kv(kv, gfx938, gen)
    ids = torch.arange(128, dtype=torch.int32).repeat(rows, 1)
    valid = [11 if i % 9 else 0 for i in range(rows)]
    cu = offsets([8] * batch, gfx938)
    scales = (1.0, 0.5, 0.5, 128.0, 1 / 16)
    qs, ks, vs, ps = scale_tensors(scales[:4], gfx938)
    args = (q.to(gfx938), cache, ids.to(gfx938), device_int(valid, gfx938),
            cu, device_int(seq_lens, gfx938), qs, ks, vs)

    def launch():
        return msa2_stage3_attention_fp8(
            *args, page_table=pages, p_scale=ps, num_splits=1, return_lse=True,
        )

    with torch.cuda.device(gfx938):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = launch()
        for lengths in ([8] * batch, [0, 16, 7, 9] + [8] * (batch - 4)):
            cu.copy_(offsets(lengths, gfx938))
            graph.replay()
            expected = reference_attention(q.float(), kv, ids, valid, lengths, seq_lens, scales)
            check_result(actual, *expected)


@pytest.mark.parametrize("splits", [8, 16])
def test_decode_graph_ragged_full_topk(gfx938, splits):
    from msa import msa2_stage3_attention_fp8

    # R == B throughout replay, even when one request owns both queries.
    gen = torch.Generator().manual_seed(938)
    q = torch.randn((2, 128, 256), generator=gen).to(FP8)
    kv = [torch.randn((2048, 256), generator=gen).to(FP8).float() for _ in range(2)]
    cache, pages = paged_kv(kv, gfx938, gen)
    ids = torch.arange(128, dtype=torch.int32).repeat(2, 1)
    counts = device_int([128, 128], gfx938)
    cu = offsets([1, 1], gfx938)
    seq = device_int([2048, 2048], gfx938)
    scales = (1.0, 1.0, 0.5, 128.0, 1 / 16)
    qs, ks, vs, ps = scale_tensors(scales[:4], gfx938)
    args = (q.to(gfx938), cache.contiguous(), ids.to(gfx938), counts, cu, seq, qs, ks, vs)
    partial_o = torch.empty((2, splits, 128, 192), device=gfx938)
    partial_lse = torch.empty((2, splits, 128), device=gfx938)

    def launch():
        return msa2_stage3_attention_fp8(
            *args, p_scale=ps, page_table=pages, return_lse=True, num_splits=splits,
            partial_o=partial_o, partial_lse=partial_lse,
        )

    with torch.cuda.device(gfx938):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = launch()
        # Switch between aligned Top128, a causal tail, and a short ID list.
        for lengths, seq_lens, valid in (
            ([1, 1], [2048, 2048], [128, 128]),
            ([0, 2], [0, 2048], [128, 128]),
            ([1, 1], [2048, 2032], [128, 127]),
        ):
            cu.copy_(offsets(lengths, gfx938))
            seq.copy_(device_int(seq_lens, gfx938))
            counts.copy_(device_int(valid, gfx938))
            graph.replay()
            expected = reference_attention(q.float(), kv, ids, valid, lengths, seq_lens, scales, splits)
            check_result(actual, *expected)
            torch.testing.assert_close(partial_o.cpu(), expected[0], rtol=0.02, atol=0.012)
            torch.testing.assert_close(partial_lse.cpu(), expected[1], rtol=2e-6, atol=2e-4)


# S2 switches to four heads per wave at 16 rows. Exercise both sides
# with an unaligned partial input and BF16 destination.
@pytest.mark.parametrize(("splits", "rows"), [
    (1, 3), (2, 3), (2, 15), (2, 16), (4, 3), (8, 3), (16, 3),
])
def test_combine_fp8_partial_extremes(gfx938, splits, rows):
    from msa import msa2_stage3_combine_fp8

    gen = torch.Generator().manual_seed(813)
    o = torch.randn((rows, splits, 128, 192), generator=gen)
    lse = torch.randn((rows, splits, 128), generator=gen)
    lse[0] += 10000.0
    lse[1, 1:] = -torch.inf
    lse[1, 0, ::2] = -torch.inf
    lse[2] = -torch.inf
    lse[2, 0, ::3] = torch.nan
    lse[2, 0, 1::3] = torch.inf
    o[~torch.isfinite(lse)] = torch.nan
    partial = torch.empty(o.numel() + 1, device=gfx938)[1:].view_as(o).copy_(o)
    output = torch.empty(rows * 128 * 192 + 1, device=gfx938, dtype=BF16)[1:].view(rows, 128, 192)
    out_lse = torch.empty((rows, 128), device=gfx938)
    if splits > 1:
        # A finite but tiny log-weight also rounds to zero in FP32.
        lse[0, -1] = -10000.0
        partial[0, -1] = torch.nan
    actual = msa2_stage3_combine_fp8(
        partial, lse.to(gfx938), return_lse=True, out=output, out_lse=out_lse,
    )
    assert actual[0].data_ptr() == output.data_ptr() and actual[1].data_ptr() == out_lse.data_ptr()
    check_result(actual, o, lse)


@pytest.mark.parametrize("splits", [0, 4, 16])
def test_decode_stage1_stage2_stage3_chain(gfx938, splits):
    check_stage1_stage2_stage3_chain(gfx938, prefill=False, splits=splits)


if __name__ == "__main__":
    run_correctness_file(__file__)
