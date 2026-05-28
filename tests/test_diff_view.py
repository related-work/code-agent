from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from code_agent.diff_view import (
    generate_diff,
    compute_file_diff,
    compute_diff_summary,
)


class DiffViewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.workspace = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_generate_diff_no_changes(self):
        result = generate_diff("test.py", "hello", "hello")
        self.assertIn("没有变化", result)

    def test_generate_diff_with_changes(self):
        result = generate_diff("test.py", "hello\nworld\n", "hello\nuniverse\n")
        self.assertIn("---", result)
        self.assertIn("+++", result)
        self.assertIn("-world", result)
        self.assertIn("+universe", result)

    def test_generate_diff_added_lines(self):
        result = generate_diff("test.py", "line1\n", "line1\nline2\n")
        self.assertIn("+line2", result)

    def test_generate_diff_removed_lines(self):
        result = generate_diff("test.py", "line1\nline2\n", "line1\n")
        self.assertIn("-line2", result)

    def test_compute_file_diff_no_file(self):
        result = compute_file_diff(self.workspace, "nonexistent.py", "old")
        self.assertIsNone(result)

    def test_compute_file_diff_with_changes(self):
        file_path = self.workspace / "test.py"
        file_path.write_text("new content")
        result = compute_file_diff(self.workspace, "test.py", "old content")
        self.assertIsNotNone(result)
        self.assertIn("-old content", result)
        self.assertIn("+new content", result)

    def test_compute_file_diff_no_changes(self):
        file_path = self.workspace / "test.py"
        file_path.write_text("same content")
        result = compute_file_diff(self.workspace, "test.py", "same content")
        self.assertIsNone(result)

    def test_compute_diff_summary_short(self):
        short = "+1 -1\nsmall diff"
        result = compute_diff_summary(short)
        self.assertEqual(result, short)

    def test_compute_diff_summary_long(self):
        long_diff = "x" * 500
        result = compute_diff_summary(long_diff)
        self.assertLess(len(result), len(long_diff))


if __name__ == "__main__":
    unittest.main()