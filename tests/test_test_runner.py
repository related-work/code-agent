from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from code_agent.test_runner import (
    detect_test_framework,
    find_related_tests,
    create_test_tools,
    get_test_context,
)


class TestRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.workspace = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_detect_test_framework_none(self):
        name, args = detect_test_framework(self.workspace)
        self.assertIsNone(name)
        self.assertIsNone(args)

    def test_detect_test_framework_pytest(self):
        (self.workspace / "pyproject.toml").write_text("[tool.pytest]")
        name, args = detect_test_framework(self.workspace)
        self.assertEqual(name, "pytest")
        self.assertIn("pytest", args)

    def test_detect_test_framework_jest(self):
        (self.workspace / "package.json").write_text('{"name":"test"}')
        name, args = detect_test_framework(self.workspace)
        self.assertEqual(name, "jest")

    def test_detect_test_framework_go(self):
        (self.workspace / "go.mod").write_text("module test")
        name, args = detect_test_framework(self.workspace)
        self.assertEqual(name, "go test")

    def test_detect_test_framework_cargo(self):
        (self.workspace / "Cargo.toml").write_text("[package]\nname = \"test\"")
        name, args = detect_test_framework(self.workspace)
        self.assertEqual(name, "cargo test")

    def test_detect_test_framework_makefile(self):
        (self.workspace / "Makefile").write_text("test:\n\tpytest")
        name, args = detect_test_framework(self.workspace)
        self.assertEqual(name, "make")

    def test_create_test_tools_empty(self):
        tools = create_test_tools(self.workspace)
        self.assertEqual(tools, [])

    def test_create_test_tools_with_framework(self):
        (self.workspace / "pyproject.toml").write_text("[tool.pytest]")
        tools = create_test_tools(self.workspace)
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0].name, "run_tests")

    def test_find_related_tests_python(self):
        (self.workspace / "src").mkdir(exist_ok=True)
        (self.workspace / "src" / "tests").mkdir(exist_ok=True)
        (self.workspace / "src" / "tests" / "test_foo.py").write_text("")
        related = find_related_tests(["src/foo.py"], self.workspace)
        self.assertIn("src/tests/test_foo.py", related)

    def test_find_related_tests_no_match(self):
        related = find_related_tests(["src/foo.py"], self.workspace)
        self.assertEqual(related, [])

    def test_find_related_tests_go(self):
        (self.workspace / "pkg").mkdir(exist_ok=True)
        (self.workspace / "pkg" / "foo_test.go").write_text("")
        related = find_related_tests(["pkg/foo.go"], self.workspace)
        self.assertIn("pkg/foo_test.go", related)

    def test_get_test_context_none(self):
        result = get_test_context(self.workspace)
        self.assertIsNone(result)

    def test_get_test_context_with_framework(self):
        (self.workspace / "pyproject.toml").write_text("[tool.pytest]")
        result = get_test_context(self.workspace)
        self.assertIsNotNone(result)
        self.assertIn("pytest", result)


if __name__ == "__main__":
    unittest.main()