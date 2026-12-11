"""Standalone gfx938 MSA2 Q8KV8 decode, verify, and split-KV correctness tests."""

import pytest
import torch

from stage1_fp8_reference import BF16, FP8, device_int, gfx938, offsets
from stage3_fp8_reference import (
    check_attention_fp8_protocol, check_result, check_stage1_stage2_stage3_chain,
    scale_tensors,
)
from suite_entry import run_correctness_file


@pytest.mark.parametrize("splits", [1, 2, 4, 8])
def test_decode_fp8_paged_and_flat(gfx938, splits):
    check_attention_fp8_protocol(gfx938, prefill=False, splits=splits)


def test_decode_graph_replay(gfx938):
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
    pages = device_int([[1]], gfx938)
    output = torch.empty((1, 128, 192), dtype=BF16, device=gfx938)
    lse = torch.empty((1, 128), device=gfx938)
    partial_o = torch.empty((1, 4, 128, 192), device=gfx938)
    partial_lse = torch.empty((1, 4, 128), device=gfx938)

    def launch():
        return msa2_stage3_attention_fp8(
            q, kv, ids, count, cu, seq, *scale, page_table=pages, num_splits=4, return_lse=True,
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


def test_combine_fp8_partial_extremes(gfx938):
    from msa import msa2_stage3_combine_fp8

    gen = torch.Generator().manual_seed(813)
    o = torch.randn((3, 8, 128, 192), generator=gen)
    lse = torch.randn((3, 8, 128), generator=gen)
    lse[0] += 10000.0
    lse[1, 1:] = -torch.inf
    lse[1, 0, ::2] = -torch.inf
    lse[2] = -torch.inf
    lse[2, 1] = torch.nan
    lse[2, 2] = torch.inf
    o[~torch.isfinite(lse)] = torch.nan
    check_result(msa2_stage3_combine_fp8(o.to(gfx938), lse.to(gfx938), return_lse=True), o, lse)


def test_decode_stage1_stage2_stage3_chain(gfx938):
    check_stage1_stage2_stage3_chain(gfx938, prefill=False, splits=4)


if __name__ == "__main__":
    run_correctness_file(__file__)
