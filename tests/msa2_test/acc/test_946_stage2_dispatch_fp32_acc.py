"""Exercise sampled fallback and multi-CTA decode on exact Stage2 inputs."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage2_support import buffers, load_ops, reference


@pytest.mark.parametrize("rows,columns", [(9, 8193), (3, 8192), (1, 33025)])
def test_selection_dispatch(rows, columns):
    ops = load_ops()
    init, local = 1, 9
    visible = torch.arange(columns, columns-rows, -1, dtype=torch.int32)
    pos = torch.arange(columns)
    scores = ((pos%3)-1).float().repeat(rows, 1)
    for row, end in enumerate(visible.tolist()):
        probes = init + torch.arange(256)*(end-init-local)//256
        scores[row, probes] = 1000 if row%2 == 0 else -1000
        scores[row, 0] = float("nan")
        scores[row, end-local:] = float("nan")
    device_scores, device_visible = scores.cuda(), visible.cuda()
    ids, lengths, _ = buffers(rows, "cuda")
    # A nonzero storage offset may be contiguous but not int4-aligned.
    token_storage = torch.empty(rows*2048+1, dtype=torch.int32, device="cuda")
    tokens = token_storage[1:].reshape(rows, 2048)
    ops.stage2_select_out(device_scores, device_visible, init, local, ids, lengths)
    ops.stage2_expand_out(ids, lengths, tokens)
    expected = reference(scores, visible, init, local)
    assert torch.equal(ids.cpu(), expected)
    assert lengths.tolist() == [128]*rows
    assert torch.equal(tokens.cpu(), (expected[..., None]*16 + torch.arange(16)).reshape(rows, -1))

    device_scores[0, columns-local-1] = float("nan")
    ops.stage2_select_out(device_scores, device_visible, init, local, ids, lengths)
    assert lengths[0].item() == -2
    assert (ids.cpu()[0] == -1).all()
