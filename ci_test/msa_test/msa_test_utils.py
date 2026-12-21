"""Shared setup and architecture checks for standalone MSA tests."""

import sys
from pathlib import Path


def setup_test_paths():
    """Find shared helpers and the in-tree MSA package when running from a checkout."""
    directory = Path(__file__).resolve().parent
    root = directory.parent.parent
    paths = [directory, directory.parent]
    # The standalone CI runner copies only the tests and selects MSA via PYTHONPATH.
    if (root / "msa" / "__init__.py").is_file():
        paths.append(root)
    sys.path[:0] = [str(path) for path in paths if str(path) not in sys.path]


def msa_gfx938_available(device=0):
    """Print a skip reason when the selected device cannot run MSA kernels."""
    import torch

    if not torch.cuda.is_available():
        print("SKIP: MSA requires gfx938; no HIP/CUDA device is visible", flush=True)
        return False
    arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", ""))
    if arch.split(":", 1)[0] != "gfx938":
        print(f"SKIP: MSA requires gfx938, got {arch!r}", flush=True)
        return False
    return True
