# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Tests for summarize-junit.py."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "summarize-junit.py"
SPEC = importlib.util.spec_from_file_location("summarize_junit", SCRIPT_PATH)
SUMMARIZE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = SUMMARIZE
SPEC.loader.exec_module(SUMMARIZE)


class SummarizeJunitTests(unittest.TestCase):
    def test_renders_pytest_and_standalone_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "msa_ci.xml").write_text(
                '<testsuite name="flashmla.msa" tests="5" failures="0">'
                '<testcase name="test_msa128_stage2" classname="flashmla.msa" time="1.25"/>'
                '</testsuite>',
                encoding="utf-8",
            )
            (root / "msa2_938.xml").write_text(
                '<testsuites><testsuite name="pytest" tests="4" failures="1" errors="0" skipped="1" time="2.5">'
                '<testcase classname="test_op" name="test_fail" time="0.5">'
                '<failure message="AssertionError: mismatch">trace</failure></testcase>'
                '</testsuite></testsuites>',
                encoding="utf-8",
            )

            md = SUMMARIZE.render_markdown("DTK 26.04 / py3.10 / torch 2.11.0", root)
            self.assertIn("| `msa_ci` | 5 | 0 | 0 | 0 | 5 | 0.00s |", md)
            self.assertIn("| `msa2_938` | 2 | 1 | 0 | 1 | 4 | 2.50s |", md)
            self.assertIn("`test_op.test_fail`: AssertionError: mismatch", md)

    def test_empty_directory_is_non_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = SUMMARIZE.render_markdown("DTK 26.10 / py3.12 / torch 2.13.0", Path(tmp))
            self.assertIn("No JUnit XML reports found", md)

    def test_main_appends_to_summary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = root / "summary.md"
            summary.write_text("existing summary\n", encoding="utf-8")
            rc = SUMMARIZE.main(["--title", "EmptyRun", "--report-dir", str(root), "--summary-file", str(summary)])
            self.assertEqual(rc, 0)
            content = summary.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("existing summary\n"))
            self.assertIn("### Test Summary: EmptyRun", content)


if __name__ == "__main__":
    unittest.main()
