"""Verify8 page selection, graph reuse and mixed history/scratch spans."""
import pytest
import torch

import msa as ops


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"),
    reason="requires gfx938",
)
FP8 = torch.float8_e4m3fn


@pytest.mark.parametrize("batch,pages", [(1, 5), (3, 31), (17, 129)])
def test_live_ends_and_page_ids(batch, pages):
    n = batch * 8
    positions = torch.arange(n, device="cuda", dtype=torch.int32)
    ends = torch.full_like(positions, 128 * pages)
    ids = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(batch)
    scale = torch.ones(1, device="cuda")
    selector = ops.Verify8PageSelector(ends, ids, scale, pages)
    query = torch.ones(n, 4, 128, device="cuda").to(FP8)
    # Encode page rank as the count of nonzero features. The first 128 pages
    # have distinct scores, and the last visible page must always be selected.
    scores = torch.arange(pages, device="cuda")[:, None] > torch.arange(128, device="cuda")
    cache = scores[:, None, None, :].expand(-1, 1, 128, -1).float().to(FP8).contiguous()
    selector.select(query, cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = selector.select(query, cache)
    for reverse in (False, True):
        if reverse:
            ids.copy_(ids.flip(0))
        for offset in (0, 1, 127, pages * 128):
            ends.copy_((positions * 127 + offset).clamp_max(pages * 128))
            graph.replay()
            expected = []
            for end in ends.tolist():
                visible = (end + 127) // 128
                order = list(range(visible))
                if reverse and visible > 16:
                    order = order[:15] + [visible - 1]
                top = order[-16:]
                expected.append(top + [-1] * (16 - len(top)))
            expected = torch.tensor(expected, device="cuda", dtype=torch.int32)
            # Stage2 returns in-capacity padding pages. A page past the live
            # end contributes no tokens when the span planner consumes it.
            assert ((selected >= -1) & (selected < pages)).all()
            live = selected.masked_fill(selected * 128 >= ends[:, None, None], -1)
            torch.testing.assert_close(live, expected[:, None, :].expand(-1, 4, -1))


def test_select_scores_forces_last_page_and_reuses_storage():
    # Two score tiles, only 129 logical pages. Padding scores must never win.
    pages = 129
    ends = torch.full((8,), pages * 128, device="cuda", dtype=torch.int32)
    ids = torch.arange(pages, device="cuda", dtype=torch.int32)
    selector = ops.Verify8PageSelector(ends, ids, torch.ones(1, device="cuda"), pages)
    page = torch.arange(256, device="cuda", dtype=torch.float32)
    scores = (-page)[None, :, None].expand(4, -1, 8).contiguous()
    scores[:, pages:] = 1e5
    selected = selector.select_scores(scores)
    expected = torch.arange(16, device="cuda", dtype=torch.int32)
    expected[-1] = pages - 1
    torch.testing.assert_close(selected, expected.expand(8, 4, -1))
    ends.fill_(16 * 128)
    updated = selector.select_scores(scores)
    assert updated.data_ptr() == selected.data_ptr()
    expected[-1] = 15
    torch.testing.assert_close(updated, expected.expand(8, 4, -1))
    with pytest.raises(RuntimeError, match="shape"):
        selector.select_scores(scores[:, :pages].contiguous())


def test_history_scratch_boundary():
    # Uniform attention gives an analytic weighted mean. Each head uses
    # different values to exercise the shared per-token int8 output scale.
    offsets = torch.arange(129)
    q = torch.zeros(len(offsets), 8, 64, 128, device="cuda", dtype=FP8)
    keys = torch.zeros(4, 128, 4, 128, device="cuda", dtype=FP8)
    values = torch.zeros(4, 128, 4, 128)
    values[1:3] = torch.arange(1, 5)[None, None, :, None]
    values[3, :8] = torch.arange(8, 12)[None, :, None]
    spans = torch.zeros(len(offsets), 8, 4, 16, 4, dtype=torch.int32)
    spans[..., 0] = -1
    count = torch.arange(1, 9)
    ends = offsets[:, None] + count
    for page in (0, 1):
        history = (offsets - page * 128).clamp(0, 128)
        desc = spans[:, :, :, page]
        desc[..., 0] = torch.where(history > 0, (page + 1) * 128, -1)[:, None, None]
        desc[..., 1] = history[:, None, None]
        desc[..., 2] = (384 + page * 128 - offsets)[:, None, None]
        desc[..., 3] = (ends - page * 128).clamp(0, 128)[:, :, None]
    out, scale = ops.msa128_verify8_spans_int8(
        q, keys, values.cuda().to(FP8), spans.flatten(-2).cuda(), torch.ones(1, device="cuda")
    )
    assert out.dtype == torch.int8 and scale.shape == (len(offsets) * 8, 1)
    actual = out.float().cpu() * scale.cpu().view(-1, 8, 1, 1)
    expected = (
        offsets[:, None, None] * torch.arange(1, 5)
        + count[:, None] * torch.arange(8, 12)
    ) / ends[..., None]
    expected = expected.repeat_interleave(16, dim=-1)[..., None].expand_as(actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.12)


def test_reject_incompatible_layouts():
    ids = torch.arange(16, device="cuda", dtype=torch.int32)
    scale = torch.ones(1, device="cuda")
    with pytest.raises(RuntimeError, match="requests"):
        ops.Verify8PageSelector(ids[:7], ids, scale, 16)
    with pytest.raises(RuntimeError, match="page table"):
        ops.Verify8PageSelector(ids[:8], ids[:4], scale, 16)
    with pytest.raises(RuntimeError, match="batch"):
        ops.msa128_verify8_spans_int8(ids[:0], ids, ids, ids, scale)


def test_distinct_history_and_suffix_keys():
    # Give each query one dominant key and a unique one-hot value. Exercise
    # the end of history, the unaligned suffix and its next 32-token group.
    q = torch.zeros(1, 8, 64, 128)
    kv = torch.zeros(3, 128, 4, 128)
    spans = torch.zeros(1, 8, 4, 16, 4, dtype=torch.int32)
    spans[..., 0] = -1
    # History only: the unused suffix base must never enter address arithmetic.
    spans[..., 0, :] = torch.tensor([0, 32, torch.iinfo(torch.int32).max, 32])
    for i, token in enumerate([31, 158, 256, 257, 258, 259, 260, 261]):
        spans[0, i, :, 1] = torch.tensor([128, 31, 256 - 31, 32 + i])
        q[0, i, :, i] = 32
        kv[token // 128, token % 128, :, i] = 32
    kv = kv.cuda().to(FP8)
    out, scale = ops.msa128_verify8_spans_int8(
        q.cuda().to(FP8), kv, kv, spans.flatten(-2).cuda(), torch.ones(1, device="cuda")
    )
    # The score gap is 32 * 32 / sqrt(128) > 90. Only the chosen value survives.
    actual = out.float().cpu() * scale.cpu().view(1, 8, 1, 1)
    torch.testing.assert_close(actual, q, rtol=1e-5, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "--import-mode=importlib"]))
