"""Compare direct logical-page addressing to expanded token indices on gfx938."""
import pytest
import torch

from msa import cuda as ops, msa128_paged_prefill


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"),
    reason="requires gfx938",
)


def inputs(rows, interleaved):
    torch.manual_seed(17)
    fp8 = torch.float8_e4m3fn
    q = torch.randn(rows, 64, 128, device="cuda").to(fp8)
    kv = torch.randn(32 * 128, 4, 256, device="cuda").to(fp8)
    k, v = kv.chunk(2, dim=2)
    if not interleaved:
        k, v = k.contiguous(), v.contiguous()
    # Partial wave, page boundary, shared pages, reordered physical pages.
    lengths = [1, 33, rows - 34]
    ends = [1, 128, 2049 + lengths[-1]]
    offsets = [end - n for end, n in zip(ends, lengths)]
    cu = [0, 1, 34, rows]
    table = torch.stack([torch.randperm(32) for _ in lengths]).int().cuda()
    table[:, 0] = 0
    selected = torch.arange(16, dtype=torch.int32, device="cuda").repeat(rows, 4, 1)
    selected[:, :, -1] = -1
    selected[34:, :, -2] = 16
    def ints(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)
    k_end = ints([s + i + 1 for n, s in zip(lengths, offsets) for i in range(n)])
    scales = [torch.tensor(x, device="cuda") for x in (1., .5, .25, 1.)]
    return (q, k, v, selected, k_end, ints(cu), table, 128**-.5, *scales), ints(offsets), ints(ends)


@pytest.mark.parametrize("rows", [35, 129, 2049])
@pytest.mark.parametrize("interleaved", [True, False])
def test_matches_expanded(rows, interleaved):
    args, offsets, ends = inputs(rows, interleaved)
    q, k, v, selected, _, cu, table, scale, *scales = args
    indices = ops.msa128_expand_block_indexes(
        selected, True, offsets, ends, table, None, None, cu, None, None, 0,
    )
    expected = ops.sparse_prefill_fwd(q, k, indices, scale, 128, None, None, v, *scales)[0]
    actual = msa128_paged_prefill(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("slot", [3, 4, 5, 6, 8])
def test_invalid_metadata(slot):
    args, _, _ = inputs(35, True)
    args = list(args)
    args[slot] = args[slot].long()
    with pytest.raises(RuntimeError):
        msa128_paged_prefill(*args)


def test_paged_prefill_replays_live_metadata():
    args, _, _ = inputs(129, True)
    selected, ends = args[3:5]
    first = msa128_paged_prefill(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = msa128_paged_prefill(*args)
    ends.fill_(1)
    selected.fill_(-1)
    selected[:, :, 0] = 0
    graph.replay()
    torch.testing.assert_close(result, msa128_paged_prefill(*args), rtol=0, atol=0)
    assert not torch.equal(first, result)


def test_large_head_stride():
    # Heads 2 and 3 start beyond INT_MAX, but each individual stride fits.
    if torch.cuda.mem_get_info()[0] < 4 * 2**30:
        pytest.skip("requires 4 GiB free for the strided KV view")
    args, _, _ = inputs(35, True)
    q, k, v, *rest = args
    expected = msa128_paged_prefill(*args)
    kv = torch.empty_strided((k.size(0), 4, 256), (256, 1 << 30, 1),
                             dtype=k.dtype, device=k.device)
    ks, vs = kv.chunk(2, dim=-1)
    ks.copy_(k)
    vs.copy_(v)
    actual = msa128_paged_prefill(q, ks, vs, *rest)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_output_crosses_int32_boundary():
    # Broadcast Q so only the BF16 output needs a multi-GiB allocation.
    if torch.cuda.mem_get_info()[0] < 5 * 2**30:
        pytest.skip("requires 5 GiB free for the large output")
    rows = (1 << 31) // (64 * 128) + 1
    q = torch.zeros(1, 64, 128, device="cuda", dtype=torch.float8_e4m3fn)
    kv = torch.ones(128, 4, 128, device="cuda").to(q.dtype)
    opts = dict(device="cuda", dtype=torch.int32)
    selected = torch.full((rows, 4, 16), -1, **opts)
    selected[..., 0] = 0
    ends = torch.ones(rows, **opts)
    cu = torch.tensor([0, rows], **opts)
    table = torch.zeros(1, 1, **opts)
    unit = torch.ones(1, device="cuda")
    out = msa128_paged_prefill(q.expand(rows, -1, -1), kv, kv, selected,
                                  ends, cu, table, 128**-.5, unit, unit, unit, unit)
    # Check the last row below 2**31 and the first row starting at 2**31.
    torch.testing.assert_close(out[-2:], torch.ones_like(out[-2:]), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "--import-mode=importlib"]))
