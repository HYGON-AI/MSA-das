import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage2_support import buffers, load_ops, reference


@pytest.mark.parametrize("init,local", [(1, 9), (0, 1), (120, 8)])
@pytest.mark.parametrize("pattern", ["random", "ascending", "ties", "ieee"])
def test_exact_top128(init, local, pattern):
    visible = torch.tensor([0, 1, 127, 128, 129, 1025, 16385, 65536], dtype=torch.int32)
    n = 65536
    torch.manual_seed(29)
    base = torch.randn(len(visible), n+3)
    if pattern == "ascending":
        base[:] = torch.arange(n+3)
    elif pattern == "ties":
        base[:] = torch.arange(n+3) % 11
    elif pattern == "ieee":
        bits = torch.tensor([0, -2147483648, 1, -2147483647, 0x3f800000,
                             0x3f800001, 0x7f800000, -8388608], dtype=torch.int32)
        base[:] = bits.view(torch.float32).repeat((n+10)//8)[:n+3]
    x = base[:, 1:n+1]
    scores = base.cuda()[:, 1:n+1]
    ids, lengths, tokens = buffers(len(visible), "cuda")
    ops = load_ops()
    ops.stage2_select_out(scores, visible.cuda(), init, local, ids, lengths)
    ops.stage2_expand_out(ids, lengths, tokens)
    expected = reference(x, visible, init, local)
    assert torch.equal(ids.cpu(), expected)
    assert torch.equal(lengths.cpu(), visible.clamp(max=128))
    expanded = expected[:, :, None]*16 + torch.arange(16)
    expanded.masked_fill_(expected[:, :, None] < 0, -1)
    assert torch.equal(tokens.cpu(), expanded.reshape(-1, 2048))
