"""Independent CPU reference and test data for gfx938 MSA2 Q8K8 Stage1."""

import itertools
import math

import pytest
import torch

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
BLOCK = 16
PAGE = 128
DIM = 128
DEFAULT_SM_SCALE = DIM**-0.5


@pytest.fixture
def gfx938():
    if not torch.cuda.is_available():
        pytest.skip("requires a gfx938 GPU")
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        if getattr(props, "gcnArchName", "").split(":")[0] == "gfx938":
            return torch.device("cuda", index)
    pytest.skip("requires a gfx938 GPU")


def device_int(values, device):
    return torch.tensor(values, device=device, dtype=torch.int32)


def offsets(lengths, device):
    return device_int(list(itertools.accumulate(lengths, initial=0)), device)


def page_caches(lengths, device, generator, scale_dim=128):
    width = max(1, (max(lengths) + PAGE - 1) // PAGE)
    physical = width * len(lengths)
    pages = torch.randperm(physical, generator=generator).reshape(-1, width).int()
    for request, length in enumerate(lengths):
        pages[request, (length + PAGE - 1) // PAGE :] = -1
    # Unwritten future blocks have no usable values.
    cache = torch.full((physical, 32, DIM), torch.nan).to(FP8).to(device)
    scales = torch.full((physical, 32 * DIM // scale_dim), torch.nan, device=device)
    tail = torch.full((len(lengths), BLOCK, DIM), torch.nan, device=device, dtype=BF16)
    return pages, cache, scales, tail


def positions(pages, request, blocks):
    page_ids = pages[request, blocks // (PAGE // BLOCK)].long()
    in_page = (blocks % (PAGE // BLOCK)) * 4
    return page_ids[:, None], in_page[:, None] + torch.arange(4)


def pooled_centers(raw, probe):
    groups = raw[: raw.shape[0] // BLOCK * BLOCK].reshape(-1, 4, DIM).float()
    logits = (groups @ probe.float()) * DEFAULT_SM_SCALE
    return (logits.softmax(dim=-1).unsqueeze(-1) * groups).sum(dim=1).to(BF16)


def quantize(centers, scale_dim=128):
    x = centers.float().reshape(-1, scale_dim)
    amax = x.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(amax == 0, 1.0, (amax / 448.0).clamp_min(2.0**-126))
    return (x / scales).clamp(-448, 448).to(FP8).reshape(-1, DIM), scales.squeeze(-1)


def check_cache(raw_by_request, probe, pages, cache, scales, tail, *, exact=False):
    cuda_codes = cache.view(torch.uint8).cpu()
    cuda_scales = scales.cpu()
    cuda_tail = tail.cpu()
    for request, raw in enumerate(raw_by_request):
        blocks = len(raw) // BLOCK
        page, slot = positions(pages, request, torch.arange(blocks))
        actual_codes = cuda_codes[page, slot].view(FP8).reshape(-1, DIM)
        if scales.size(1) == 32:
            actual_scales = cuda_scales[page, slot].flatten()
        else:
            actual_scales = cuda_scales[page[:, 0], torch.arange(blocks) % (PAGE // BLOCK)]
        expected_codes, expected_scales = quantize(pooled_centers(raw, probe), 32 * DIM // scales.size(1))
        if exact:
            torch.testing.assert_close(
                actual_codes.view(torch.uint8), expected_codes.view(torch.uint8), rtol=0, atol=0
            )
            torch.testing.assert_close(actual_scales, expected_scales, rtol=1e-7, atol=0)
        else:
            torch.testing.assert_close(actual_scales, expected_scales, rtol=0.008, atol=0)
            # Different FP32 reduction order can move a center over a BF16 or
            # FP8 rounding boundary. Allow at most one neighboring FP8 code.
            code_delta = actual_codes.view(torch.uint8).short() - expected_codes.view(torch.uint8).short()
            either_nonzero = (actual_codes.float() != 0) | (expected_codes.float() != 0)
            assert (code_delta[either_nonzero].abs() <= 1).all()
        rest = raw[blocks * BLOCK :]
        torch.testing.assert_close(cuda_tail[request, : len(rest)], rest, rtol=0, atol=0)


def check_scores(
    result, q, q_lengths, kv_lengths, pages, cache, scales, *, init=0, local=1,
    sm_scale=DEFAULT_SM_SCALE,
):
    scores, visible = (t.cpu() for t in result)
    stride = scores.shape[1]
    expected = torch.full(scores.shape, -torch.inf)
    expected_visible = torch.empty(q.shape[0], dtype=torch.int32)
    codes = cache.view(torch.uint8).cpu()
    scales_cpu = scales.cpu()
    row_start = 0
    for request, (q_len, kv_len) in enumerate(zip(q_lengths, kv_lengths)):
        if q_len == 0:
            continue
        rows = slice(row_start, row_start + q_len)
        n_visible = (torch.arange(q_len) + kv_len - q_len) // BLOCK + 1
        expected_visible[rows] = n_visible
        complete = min(kv_len // BLOCK, stride)
        if complete:
            blocks = torch.arange(complete)
            page, slot = positions(pages, request, blocks)
            keys = codes[page, slot].view(FP8).reshape(-1, DIM).float()
            query = q[rows].float()
            dot = (query @ keys.T).amax(dim=1).reshape(q_len, complete, 4)
            if scales.size(1) == 32:
                block_scores = (dot * scales_cpu[page, slot]).amax(dim=2)
            else:
                block_scales = scales_cpu[page[:, 0], blocks % (PAGE // BLOCK)]
                block_scores = dot.amax(dim=2) * block_scales
            block_scores *= sm_scale * math.log2(math.e)
            rankable = (blocks >= init) & (blocks < n_visible[:, None] - local)
            expected[rows, :complete] = torch.where(rankable, block_scores, -torch.inf)
        row_start += q_len
    torch.testing.assert_close(visible, expected_visible, rtol=0, atol=0)
    torch.testing.assert_close(scores, expected, rtol=2e-5, atol=4e-5)
