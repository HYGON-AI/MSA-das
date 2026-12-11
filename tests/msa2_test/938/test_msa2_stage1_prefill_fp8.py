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
    samples = torch.zeros(4, DIM, dtype=BF16)
    samples[1, :6] = torch.tensor([2.0**-125, -(2.0**-126), 2.0**-129, 0.0, 2.0**-132, -1.0e-39])
    samples[2, :6] = torch.tensor([448.0, -448.0, 1.0625, 1.1875, 0.0009765625, 0.0029296875])
    samples[3, :6] = torch.tensor([3.0, -2.5, 1.1, 0.25, 0.0, -0.53])
    raw = samples.repeat_interleave(4, dim=0)
    pages_cpu, cache, scales, tail = page_caches([16], gfx938, generator)
    next_tail = msa2_stage1_compress_fp8(
        raw.to(gfx938), probe.to(gfx938), offsets([16], gfx938), device_int([0], gfx938),
        pages_cpu.to(gfx938), tail, cache, scales,
    )
    check_cache([raw], probe, pages_cpu, cache, scales, next_tail, exact=True)
    assert scales[0, 0].item() == 1.0
    assert scales[0, 1].item() == 2.0**-126
    assert torch.isnan(scales[0, 4:]).all().item()


def test_prefill_and_decode_use_each_centers_scale(gfx938):
    from msa import msa2_stage1_block_max_fp8

    q = torch.zeros(1, 16, DIM)
    q[0, 13, 0] = 1.0
    q = q.to(FP8).to(gfx938)
    keys = torch.zeros(1, 32, DIM)
    keys[0, 0, 0] = 10.0
    keys[0, 1, 0] = 8.0
    keys[0, 4:].fill_(torch.nan)
    keys = keys.to(FP8).to(gfx938)
    scales = torch.ones(1, 32)
    scales[0, :2] = torch.tensor([0.1, 0.5])
    scales[0, 4:] = torch.nan
    scales = scales.to(gfx938)
    page = device_int([[0]], gfx938)
    for is_prefill in (True, False):
        scores, visible = msa2_stage1_block_max_fp8(
            q, keys, scales, offsets([1], gfx938), device_int([17], gfx938), page,
            init_blocks=0, local_blocks=1, sm_scale=1.0, is_prefill=is_prefill,
        )
        torch.testing.assert_close(
            scores[0, 0].cpu(), torch.tensor(4.0 * 1.4426950408889634), rtol=1e-7, atol=0
        )
        assert visible.tolist() == [2]
        assert torch.isneginf(scores[0, 1:]).all().item()


def test_score_rejects_misaligned_fp8_view(gfx938):
    from msa import msa2_stage1_block_max_fp8

    q = torch.empty(16 * DIM + 1, dtype=torch.uint8, device=gfx938)[1:].view(FP8).view(1, 16, DIM)
    cache = torch.empty((1, 32, DIM), dtype=FP8, device=gfx938)
    scale = torch.empty((1, 32), device=gfx938)
    with pytest.raises(RuntimeError, match="8-byte aligned"):
        msa2_stage1_block_max_fp8(
            q, cache, scale, offsets([1], gfx938), device_int([1], gfx938), device_int([[0]], gfx938),
        )


if __name__ == "__main__":
    run_correctness_file(__file__)
