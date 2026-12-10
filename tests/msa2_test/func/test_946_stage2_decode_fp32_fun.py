import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage2_support import buffers, load_ops


def test_invalid_metadata_and_score():
    cpu_scores = torch.full((5, 256), float("nan"))
    visible = torch.tensor([-1, 257, 128, 129, 200], dtype=torch.int32, device="cuda")
    cpu_scores[4, 1:191] = 1  # forced and invisible NaNs must be ignored
    scores = cpu_scores.cuda()
    ids, lengths, tokens = buffers(5, "cuda")
    ops = load_ops()
    ops.stage2_select_out(scores, visible, 1, 9, ids, lengths)
    assert lengths.tolist() == [-1, -1, 128, -2, 128]
    ops.stage2_expand_out(ids, lengths, tokens)
    assert torch.all(tokens.cpu()[[0, 1, 3]] == -1)
    assert ids[4, -1].item() == 199
    with pytest.raises(RuntimeError):
        ops.stage2_select_out(scores, visible, 128, 1, ids, lengths)


def test_empty_batch_and_cuda_graph():
    ops = load_ops()
    for size in (0, 3):
        scores = torch.zeros((size, 257), device="cuda")
        visible = torch.full((size,), 256, device="cuda", dtype=torch.int32)
        ids, lengths, tokens = buffers(size, "cuda")
        ops.stage2_select_out(scores, visible, 1, 9, ids, lengths)
        ops.stage2_expand_out(ids, lengths, tokens)
        if size:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ops.stage2_select_out(scores, visible, 1, 9, ids, lengths)
                ops.stage2_expand_out(ids, lengths, tokens)
            visible.fill_(1)
            graph.replay()
            actual = tokens.cpu()
            assert torch.all(actual[:, :16] == torch.arange(16))
            assert torch.all(actual[:, 16:] == -1)
