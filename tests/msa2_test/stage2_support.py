"""Shared test entry points for both prefill and decode (identical Stage2 ABI)."""
import os

import torch


def load_ops():
    if library := os.environ.get("MSA2_STAGE2_LIBRARY"):
        torch.ops.load_library(library)
    else:
        import msa.cuda  # noqa: F401
    return torch.ops.msa2


def buffers(rows, device):
    return tuple(torch.empty(shape, device=device, dtype=torch.int32)
                 for shape in [(rows, 128), (rows,), (rows, 2048)])


def reference(scores, visible, init, local):
    rows = []
    for values, count in zip(scores.tolist(), visible.tolist()):
        if count <= 128:
            selected = list(range(count))
        else:
            ranked = sorted(range(init, count-local), key=lambda i: (-values[i], i))
            selected = sorted([*range(init), *ranked[:128-init-local], *range(count-local, count)])
        rows.append(selected + [-1]*(128-len(selected)))
    return torch.tensor(rows, dtype=torch.int32).reshape(-1, 128)
