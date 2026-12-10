import pytest
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3_cases import case, operation, reference


@pytest.mark.parametrize("rows",[0,1,3])
def test_empty(rows):
    args, _ = case(0,16,False,rows)
    out,lse = operation()(*(t.cuda() for t in args))
    assert tuple(out.shape) == (rows,128,192)
    assert out.count_nonzero().item() == 0
    assert lse.isneginf().all().item()


def test_single_visible_token():
    args, kv = case(1,1,True)
    out,_ = operation()(*(t.cuda() for t in args))
    expected = kv.float()[int(args[5][0]),64:].bfloat16().expand_as(out.cpu())
    torch.testing.assert_close(out.cpu(),expected,atol=0,rtol=0)
