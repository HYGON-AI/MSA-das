"""Standalone gfx938 MSA2 Q8KV8 prefill correctness tests."""

import torch

from stage1_fp8_reference import FP8, device_int, gfx938, offsets
from stage3_fp8_reference import check_attention_fp8_protocol, check_stage1_stage2_stage3_chain, scale_tensors
from suite_entry import run_correctness_file


def test_prefill_fp8_paged_and_flat(gfx938):
    check_attention_fp8_protocol(gfx938, prefill=True, splits=1)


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
