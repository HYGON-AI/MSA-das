#!/usr/bin/env python3
"""MSA 128 64:4 correctness suite.

Chains the four Stage3 accuracy scripts. Prefill/decode skip TFlops here
(MSA128_CORRECTNESS_ONLY=1); run those two files standalone for kineto.

  cd flashmla
  HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 python3 tests/msa_test/run_msa128_correctness.py
"""
from __future__ import annotations

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import argparse
from importlib.machinery import EXTENSION_SUFFIXES
import os
import subprocess
import sys
import time
from pathlib import Path


TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[1]

PACKAGE_CHECK = """
import inspect
import msa
import msa.cuda as native

print('Python package:', msa.__file__, flush=True)
print('Native extension:', native.__file__, flush=True)
for name, parameter in (
    ('flash_mla_sparse_fwd', 'v'),
    ('flash_mla_with_kvcache', 'v_cache'),
):
    signature = inspect.signature(getattr(msa, name))
    print(f'{name}{signature}', flush=True)
    if parameter not in signature.parameters:
        raise SystemExit(
            f'Loaded an incompatible msa package: {name} lacks {parameter}. '
            'Build this checkout with FULL=1 bash build_inplace.sh and rerun.'
        )
"""

SCRIPTS = [
    "test_msa128_sparse_prefill.py",
    "test_msa128_sparse_decoding.py",
    "test_msa128_splitkv.py",
    "test_msa_prefill_chunked.py",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MSA 128 64:4 prefill/decode/splitkv/padding correctness"
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first failing script",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    env = os.environ.copy()
    env["MSA128_CORRECTNESS_ONLY"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HIP_VISIBLE_DEVICES", "0")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    package_dir = REPO_ROOT / "msa"
    if any((package_dir / f"cuda{suffix}").is_file() for suffix in EXTENSION_SUFFIXES):
        # Child scripts and regression workers must import the in-place build.
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(REPO_ROOT), env.get("PYTHONPATH")))
        )

    print("MSA 128 64:4 correctness suite", flush=True)
    print("scripts: " + ", ".join(SCRIPTS), flush=True)
    print("MSA128_CORRECTNESS_ONLY=1 (prefill/decode skip TFlops)", flush=True)
    print(flush=True)
    package_check = subprocess.run(
        [sys.executable, "-c", PACKAGE_CHECK], cwd=str(TESTS_DIR), env=env
    )
    if package_check.returncode:
        print("Package check failed. Verify the package paths above and rebuild this checkout.", flush=True)
        return 1

    results = []
    for i, name in enumerate(SCRIPTS, 1):
        script = TESTS_DIR / name
        print(f"======== [{i}/{len(SCRIPTS)}] {name} ========", flush=True)
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(TESTS_DIR),
            env=env,
        )
        elapsed = time.time() - t0
        status = "PASS" if proc.returncode == 0 else f"FAIL (exit={proc.returncode})"
        print(f"-------- {name}: {status}  {elapsed:.1f}s --------", flush=True)
        print(flush=True)
        results.append((name, proc.returncode, elapsed))
        if proc.returncode != 0 and args.fail_fast:
            break

    print("======== summary ========")
    failed = 0
    for name, rc, elapsed in results:
        tag = "PASS" if rc == 0 else "FAIL"
        print(f"  {tag:4}  {name}  {elapsed:.1f}s")
        if rc != 0:
            failed += 1
    skipped = len(SCRIPTS) - len(results)
    if skipped:
        print(f"  SKIP  {skipped} script(s) not run (--fail-fast)")
    if failed:
        print(f"RESULT=FAIL  {failed}/{len(results)} scripts failed")
        return 1
    print(f"RESULT=PASS  {len(results)}/{len(SCRIPTS)} scripts passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
