"""Run the standalone MSA CI scripts after relocating them below tests/."""

import argparse
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--junit", type=Path, default=Path(__file__).parent / "results/msa_ci.xml")
    args = parser.parse_args()
    scripts = sorted(Path(__file__).resolve().parent.glob("test_*.py"))
    if args.dry_run:
        for script in scripts:
            print(script.name)
        return 0

    args.junit.parent.mkdir(parents=True, exist_ok=True)
    suite = ET.Element("testsuite", name="flashmla.msa", tests=str(len(scripts)))
    failures = 0
    for script in scripts:
        log_path = args.junit.parent / (script.stem + ".log")
        start = time.monotonic()
        with log_path.open("w") as log:
            result = subprocess.run([sys.executable, str(script)], stdout=log, stderr=subprocess.STDOUT)
        case = ET.SubElement(suite, "testcase", classname="flashmla.msa", name=script.stem,
                             time=f"{time.monotonic() - start:.3f}")
        if result.returncode:
            failures += 1
            ET.SubElement(case, "failure", message=f"exit {result.returncode}: {log_path.name}").text = (
                log_path.read_text(errors="replace")[-16000:]
            )
        print(f"{'FAIL' if result.returncode else 'PASS'} {script.name} (log: {log_path})", flush=True)
        # Keep a report even if a later test is interrupted.
        suite.set("failures", str(failures))
        ET.ElementTree(suite).write(args.junit, encoding="utf-8", xml_declaration=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
