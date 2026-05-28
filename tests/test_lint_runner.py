from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from code_agent.lint_runner import (
    detect_linter,
    detect_typechecker,
    create_lint_tools,
    get_lint_context,
)


class LintRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.workspace = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_detect_linter_none(self):
        name, args = detect_linter(self.workspace)
        self.assertIsNone(name)
        self.assertIsNone(args)

    def test_detect_linter_ruff(self):
        (self.workspace / "pyproject.toml").write_text("[tool.ruff]")
        name, args = detect_linter(self.workspace)
        self.assertEqual(name, "ruff")

    def test_detect_linter_eslint(self):
        (self.workspace / "package.json").write_text('{"name":"test"}')
        name, args = detect_linter(self.workspace)
        self.assertEqual(name, "eslint")

    def test_detect_typechecker_none(self):
        name, args = detect_typechecker(self.workspace)
        self.assertIsNone(name)
        self.assertIsNone(args)

    def test_detect_typechecker_mypy(self):
        (self.workspace / "pyproject.toml").write_text("[tool.mypy]")
        name, args = detect_typechecker(self.workspace)
        self.assertEqual(name, "mypy")

    def test_detect_typechecker_tsc(self):
        (self.workspace / "tsconfig.json").write_text("{}")
        name, args = detect_typechecker(self.workspace)
        self.assertEqual(name, "tsc")

    def test_create_lint_tools_empty(self):
        tools = create_lint_tools(self.workspace)
        self.assertEqual(tools, [])

    def test_create_lint_tools_with_ruff(self):
        (self.workspace / "pyproject.toml").write_text("[tool.ruff]")
        tools = create_lint_tools(self.workspace)
        names = {t.name for t in tools}
        self.assertIn("lint", names)

    def test_create_lint_tools_with_mypy(self):
        (self.workspace / "pyproject.toml").write_text("[tool.mypy]")
        tools = create_lint_tools(self.workspace)
        names = {t.name for t in tools}
        self.assertIn("typecheck", names)

    def test_get_lint_context_none(self):
        result = get_lint_context(self.workspace)
        self.assertIsNone(result)

    def test_get_lint_context_with_linter(self):
        (self.workspace / "pyproject.toml").write_text("[tool.ruff]")
        result = get_lint_context(self.workspace)
        self.assertIsNotNone(result)
        self.assertIn("ruff", result)

    def test_get_lint_context_with_typechecker(self):
        (self.workspace / "pyproject.toml").write_text("[tool.mypy]")
        result = get_lint_context(self.workspace)
        self.assertIsNotNone(result)
        self.assertIn("mypy", result)


if __name__ == "__main__":
    unittest.main()