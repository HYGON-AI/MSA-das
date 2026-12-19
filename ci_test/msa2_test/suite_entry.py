"""Entry points for running the gfx938 tests against this checkout."""

import sys
from pathlib import Path


def use_local_msa():
    # The CI copy omits the 938/ directory. Standalone runs use the installed package.
    script = Path(__file__).resolve()
    root = script.parents[3] if script.parent.name == "938" else script.parents[2]
    if (root / "msa" / "__init__.py").is_file():
        sys.path.insert(0, str(root))


def run_correctness_file(filename):
    import pytest

    use_local_msa()
    raise SystemExit(pytest.main([str(Path(filename).resolve()), *sys.argv[1:]]))
