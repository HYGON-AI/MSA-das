"""Shared CLI for the standalone gfx938 CI suites."""
import argparse
import csv
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def check_device():
    if not __debug__:
        raise SystemExit("Enable Python assertions for MSA tests.")
    import torch
    import msa.cuda

    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible. Select a gfx938 with HIP_VISIBLE_DEVICES.")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if arch.split(":")[0] != "gfx938":
        raise SystemExit(f"Expected gfx938 on device 0, got {arch}")
    print(arch, msa.cuda.__file__, flush=True)
    return str(Path(msa.__file__).resolve().parents[1])


def execute(argv, cwd, env):
    command = [sys.executable, "-u", *argv]
    print(shlex.join(command), flush=True)
    status = subprocess.run(command, cwd=cwd, env=env).returncode
    if status:
        raise SystemExit(status if status > 0 else 1)


def collect_csv(work, target, script):
    reports = sorted(work.glob("*.csv"))
    if not reports:
        raise SystemExit(f"{script} produced no CSV report")
    target.mkdir(parents=True, exist_ok=True)
    for report in reports:
        with report.open(newline="") as stream:
            if next(csv.DictReader(stream), None) is None:
                raise SystemExit(f"{script} produced an empty report: {report.name}")
        shutil.move(report, target / report.name)
        print("CSV", target / report.name, flush=True)


def run(mode, msa, msa2):
    parser = argparse.ArgumentParser(description=f"gfx938 MSA and MSA2 {mode} tests")
    parser.add_argument("--suite", choices=("all", "msa", "msa2"), type=str.lower, default="all")
    parser.add_argument("--only", metavar="FILE", help="run one script by basename")
    parser.add_argument("--list", action="store_true", help="list commands without loading PyTorch")
    if mode == "performance":
        parser.add_argument("--output-dir", type=Path, default=Path("out/ci_test"),
                            help="CSV destination (default: out/ci_test)")
    args = parser.parse_args()
    selected = {}
    for suite, lines in (("msa", msa), ("msa2", msa2)):
        if args.suite in ("all", suite):
            jobs = [shlex.split(line) for line in lines]
            jobs = [job for job in jobs if not args.only or args.only == job[0]]
            if jobs:
                selected[suite] = jobs
    if not selected:
        parser.error("No matching script in this suite. Use --list to see the available scripts.")
    if args.list:
        for suite, jobs in selected.items():
            for job in jobs:
                print(suite, shlex.join(job))
        return

    # Use the same wheel or in-place build in subprocesses even after changing cwd.
    package_root = check_device()
    for suite, jobs in selected.items():
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        if suite == "msa":
            if mode == "accuracy":
                env["MSA128_CORRECTNESS_ONLY"] = "1"
                env.pop("MSA_STAGE1_FP8_KERNEL", None)
            else:
                env.pop("MSA128_CORRECTNESS_ONLY", None)
                env["MSA_STAGE1_FP8_KERNEL"] = "v8"

        # Legacy scripts write CSV next to __file__, even in some accuracy runs.
        # Resolve the source links in a private tree to isolate parallel CI jobs.
        with tempfile.TemporaryDirectory(prefix="msa-ci-") as tmp:
            work = Path(tmp) / "tests" / f"{suite}_test"
            if suite == "msa2":
                work /= "938"
            shutil.copytree(ROOT / f"{suite}_test", work,
                            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.csv"))
            if suite == "msa2" and mode == "accuracy":
                execute(["-m", "pytest", "-q", "-rs", *(job[0] for job in jobs)], work, env)
                continue
            for job in jobs:
                execute(job, work, env)
                if mode == "performance":
                    collect_csv(work, args.output_dir / suite, job[0])
