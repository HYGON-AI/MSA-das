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


@pytest.mark.parametrize("paged", [True, False])
def test_mixed_token_lists_and_poisoned_tail(paged):
    # The first pair of blocks is contiguous within each block. Later pairs
    # mix permutations, duplicate IDs, holes and a token in the poisoned tail.
    args, logical_kv = case(17, 5, paged, rows=3)
    indices = args[2]
    indices[:, 32:64] = indices[:, 32:64].flip((1,))
    indices[:, 64:96:4] = -1
    indices[:, 65:96:4] = args[5][:, None] + 1
    indices[:, 66:96:4] = indices[:, 67:96:4].clone()
    expected, expected_lse = reference(args, logical_kv, 1/16)
    gpu = [t.cuda() for t in args]
    op = operation()
    for _ in range(8):
        out, lse = op(*gpu, 1/16, 1)
        torch.testing.assert_close(out.cpu().float(), expected.float(), atol=0.002, rtol=0.008)
        torch.testing.assert_close(lse.cpu(), expected_lse, atol=0.00003, rtol=0.000003)
