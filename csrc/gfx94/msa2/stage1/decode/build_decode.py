"""Standalone gfx946 JIT build. Run from the checkout root inside the DTK container."""
import os
from pathlib import Path

from torch.utils.cpp_extension import load

root = Path(__file__).resolve().parents[5]
out = root / "build" / "stage1_decode"
out.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MAX_JOBS", "1")
os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx946")
load(name="msa2_s1d", sources=[str(Path(__file__).with_name("stage1_decode.cu"))],
     build_directory=str(out), extra_cuda_cflags=["-O2"], verbose=True, is_python_module=False)
print(out / "msa2_s1d.so")

