import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3_decode_cases import inputs, load_ops, reference


@pytest.mark.parametrize("splits", [1, 2, 4, 8])
@pytest.mark.parametrize("paged", [False, True])
def test_decode_reference(splits, paged):
    load_ops()
    args, cpu = inputs([0, 8, 9, 127, 128], paged)
    expected, expected_lse = reference(cpu, splits, 0.0625)
    o, lse = torch.ops.msa2.stage3_decode_q8kv8(*args, 0.0625, splits)
    torch.testing.assert_close(o.cpu(), expected, rtol=0.012, atol=0.008)
    torch.testing.assert_close(lse.cpu(), expected_lse, rtol=2e-5, atol=4e-5)


@pytest.mark.parametrize("splits", [2, 4, 8])
def test_combine_reference(splits):
    load_ops()
    g = torch.Generator().manual_seed(946)
    p = torch.randn(3, splits, 128, 192, generator=g)
    lse = torch.randn(3, splits, 128, generator=g)
    lse[0] = -torch.inf
    lse[1, 0] = -torch.inf
    lse[2] = 1.e8
    p[lse == -torch.inf] = torch.nan
    out, actual_lse = torch.ops.msa2.stage3_decode_combine(p.cuda(), lse.cuda())
    expected = (torch.nan_to_num(p).double() * lse.double().softmax(1).nan_to_num()[..., None]).sum(1)
    torch.testing.assert_close(out.cpu(), expected.bfloat16(), atol=2e-5, rtol=0.008)
    torch.testing.assert_close(actual_lse.cpu(), lse.double().logsumexp(1).float(), atol=1e-6, rtol=0)
