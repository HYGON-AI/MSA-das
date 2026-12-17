"""Entry points for running the gfx938 tests against this checkout."""

import sys
from pathlib import Path


def use_local_msa():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def run_correctness_file(filename):
    import pytest

    use_local_msa()
    raise SystemExit(pytest.main([str(Path(filename).resolve()), *sys.argv[1:]]))
