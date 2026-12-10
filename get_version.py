import ast
import os
import re
import subprocess
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "Unknown"


def get_package_version():
    init = (ROOT_DIR / "msa" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r"^__version__\s*=\s*(.+)$", init, re.MULTILINE)
    return ast.literal_eval(match.group(1))


def get_version(rocm_home):
    if not rocm_home:
        raise RuntimeError("Set ROCM_HOME to the DTK installation directory")
    version_file = Path(rocm_home) / ".info" / "rocm_version"
    dtk = re.sub(r"[ .V-]", "", version_file.read_text().strip())
    public = get_package_version()
    local = os.getenv("MSA_LOCAL_VERSION") or os.getenv("FLASH_ATTN_LOCAL_VERSION")
    opt = os.getenv("MSA_BUILD_OPT", os.getenv("FLASH_MLA_OPT", "0"))
    suffix = f"msa.opt{opt}.dtk{dtk}"
    version = f"{public}+{local}" if local else public
    # A PEP 440 version has one '+' before all local version components.
    wheel_version = f"{version}.{suffix}" if local else f"{version}+{suffix}"
    torch_version = os.getenv("PYTORCH_VERSION", torch.__version__)
    values = {
        "version": version,
        "git_hash": _git("rev-parse", "--short=7", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "abi": f"abi{int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        "dtk": dtk,
        "torch_version": ".".join(torch_version.split(".")[:2]),
        "hcu_version": wheel_version,
    }
    (ROOT_DIR / "msa" / "version.py").write_text(
        "".join(f"{key} = {value!r}\n" for key, value in values.items()), encoding="utf-8"
    )
    print(f"Building msa {wheel_version} ({values['git_hash']})")
    return wheel_version
