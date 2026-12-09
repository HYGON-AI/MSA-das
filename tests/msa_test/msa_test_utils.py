"""Architecture checks for standalone MSA tests."""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]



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
