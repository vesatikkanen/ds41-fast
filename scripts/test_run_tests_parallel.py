#!/usr/bin/env python3
"""Unit tests for scripts/run_tests_parallel.py."""

import io
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_tests_parallel as rtp


class TestRunTestsParallel(unittest.TestCase):
    def test_parse_commands_skips_blank_and_comments(self):
        cmds = rtp.parse_commands(["", "  # comment", "echo a", "  echo b  ", "#another"])
        self.assertEqual(cmds, ["echo a", "echo b"])

    def test_empty_commands_returns_nonzero(self):
        buf = io.StringIO()
        rc = rtp.run_all([], jobs=2, stream=buf)
        self.assertEqual(rc, 2)
        self.assertIn("no commands", buf.getvalue())

    def test_all_pass_parallel_prints_start_and_output(self):
        cmds = ["python3 -c 'import time; time.sleep(0.5); print(\"pass-body-ok\")'"] * 4
        buf = io.StringIO()
        t0 = time.monotonic()
        rc = rtp.run_all(cmds, jobs=4, stream=buf)
        dt = time.monotonic() - t0
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("[START]", out)
        self.assertIn("pass-body-ok", out)
        self.assertIn("4/4 passed, 0 failed", out)
        self.assertLess(dt, 1.5)

    def test_failure_prints_output_and_returns_nonzero(self):
        cmds = [
            "echo good-test",
            "echo boom-marker >&2; exit 7",
            "echo another-good",
        ]
        buf = io.StringIO()
        rc = rtp.run_all(cmds, jobs=2, stream=buf)
        out = buf.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("[FAIL rc=7]", out)
        self.assertIn("boom-marker", out)
        self.assertIn("good-test", out)
        self.assertIn("2/3 passed, 1 failed", out)

    def test_fail_fast_skips_queued_work(self):
        cmds = ["exit 1"] + ["python3 -c 'import time; time.sleep(0.2)'"] * 6
        buf = io.StringIO()
        rc = rtp.run_all(cmds, jobs=1, fail_fast=True, stream=buf)
        out = buf.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("skipped", out)


if __name__ == "__main__":
    unittest.main()
