import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3_decode_cases import inputs, load_ops, reference


def test_empty_combine_and_bad_shapes():
    load_ops()
    empty = torch.empty((0, 4, 128, 192), device="cuda")
    o, lse = torch.ops.msa2.stage3_decode_combine(empty, empty[..., 0].contiguous())
    assert o.shape == empty.shape[:1] + empty.shape[2:] and o.dtype == torch.bfloat16
    assert lse.shape == (0, 128)
    with pytest.raises(RuntimeError):
        torch.ops.msa2.stage3_decode_combine(empty[..., :128], empty[..., 0].contiguous())


@pytest.mark.parametrize("splits", [1, 2, 4, 8])
def test_single_visible_token(splits):
    load_ops()
    args, _ = inputs([1], False)
    q, kv, tokens, length, req, pos, seq, offsets = args
    pos.zero_()
    seq.fill_(1)
    tokens[0, :16] = torch.arange(16, device=q.device)
    out, lse = torch.ops.msa2.stage3_decode_q8kv8(*args, 0.0625, splits)
    expected = kv[0, 0, 64:].float().bfloat16().expand_as(out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    expected_lse = (q.float() * kv[0].float()).sum(-1) / 16
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=4e-5)
