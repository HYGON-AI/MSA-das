# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Tests for detect-changes.py."""

import importlib.util
from pathlib import Path
import sys
import unittest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "detect-changes.py"
SPEC = importlib.util.spec_from_file_location("detect_changes", SCRIPT_PATH)
DETECT = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = DETECT
SPEC.loader.exec_module(DETECT)


class DetectChangesTests(unittest.TestCase):
    def test_docs_only_paths_skip_build(self):
        self.assertFalse(
            DETECT.has_code_changes([
                "README.md",
                "THIRD_PARTY_NOTICES.md",
                "docs/usage.md",
                "mkdocs.yml",
                "LICENSE",
                ".github/ISSUE_TEMPLATE/bug.yml",
                ".github/PULL_REQUEST_TEMPLATE.md",
            ])
        )

    def test_mixed_docs_and_code_runs_build(self):
        self.assertTrue(DETECT.has_code_changes(["README.md", "msa/msa_interface.py"]))

    def test_workflow_change_runs_build(self):
        self.assertTrue(DETECT.has_code_changes([".github/workflows/ci.yml"]))

    def test_empty_list_defaults_to_running_build(self):
        self.assertTrue(DETECT.has_code_changes([]))


if __name__ == "__main__":
    unittest.main()
