import pytest
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3_cases import case, operation, reference


@pytest.mark.parametrize("length,tail,paged", [(1,1,False),(7,15,True),(8,16,False),(9,1,True),(127,15,False),(128,16,True)])
def test_accuracy(length,tail,paged):
    args, kv = case(length,tail,paged,rows=2)
    expected, lse = reference(args,kv,0.0625)
    out, actual_lse = operation()(*(t.cuda() for t in args),0.0625,1)
    torch.testing.assert_close(out.cpu().float(), expected.float(), atol=0.002, rtol=0.008)
    torch.testing.assert_close(actual_lse.cpu(), lse, atol=0.00003, rtol=0.000003)
