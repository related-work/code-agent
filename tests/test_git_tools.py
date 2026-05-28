from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from code_agent.git_tools import (
    _is_git_repo,
    _run_git,
    _clip_git_output,
    create_git_tools,
    get_git_context,
)


class GitToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.workspace = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _init_git_repo(self):
        subprocess.run(["git", "init"], cwd=self.workspace, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=self.workspace,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=self.workspace,
            capture_output=True,
        )

    def test_is_git_repo_returns_false_for_non_repo(self):
        self.assertFalse(_is_git_repo(self.workspace))

    def test_is_git_repo_returns_true_for_repo(self):
        self._init_git_repo()
        self.assertTrue(_is_git_repo(self.workspace))

    def test_create_git_tools_returns_empty_for_non_repo(self):
        tools = create_git_tools(self.workspace)
        self.assertEqual(tools, [])

    def test_create_git_tools_returns_tools_for_repo(self):
        self._init_git_repo()
        tools = create_git_tools(self.workspace)
        self.assertGreater(len(tools), 0)
        names = {t.name for t in tools}
        self.assertIn("git_status", names)
        self.assertIn("git_diff", names)
        self.assertIn("git_log", names)
        self.assertIn("git_commit", names)

    def test_git_status_clean_repo(self):
        self._init_git_repo()
        tools = create_git_tools(self.workspace)
        status_tool = next(t for t in tools if t.name == "git_status")
        result = status_tool.invoke({})
        self.assertIn("干净", result)

    def test_git_status_with_changes(self):
        self._init_git_repo()
        (self.workspace / "test.txt").write_text("hello")
        tools = create_git_tools(self.workspace)
        status_tool = next(t for t in tools if t.name == "git_status")
        result = status_tool.invoke({})
        self.assertIn("test.txt", result)

    def test_git_diff_no_changes(self):
        self._init_git_repo()
        tools = create_git_tools(self.workspace)
        diff_tool = next(t for t in tools if t.name == "git_diff")
        result = diff_tool.invoke({})
        self.assertIn("没有未暂存的变更", result)

    def test_git_log_empty_repo(self):
        self._init_git_repo()
        tools = create_git_tools(self.workspace)
        log_tool = next(t for t in tools if t.name == "git_log")
        result = log_tool.invoke({"n": 5})
        self.assertIn("没有提交记录", result)

    def test_git_log_with_commits(self):
        self._init_git_repo()
        (self.workspace / "test.txt").write_text("hello")
        subprocess.run(["git", "add", "."], cwd=self.workspace, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "initial"], cwd=self.workspace, capture_output=True
        )
        tools = create_git_tools(self.workspace)
        log_tool = next(t for t in tools if t.name == "git_log")
        result = log_tool.invoke({"n": 5})
        self.assertIn("initial", result)

    def test_git_commit_empty_message(self):
        self._init_git_repo()
        tools = create_git_tools(self.workspace)
        commit_tool = next(t for t in tools if t.name == "git_commit")
        result = commit_tool.invoke({"message": ""})
        self.assertIn("不能为空", result)

    def test_git_branch_list(self):
        self._init_git_repo()
        tools = create_git_tools(self.workspace)
        branch_tool = next(t for t in tools if t.name == "git_branch")
        result = branch_tool.invoke({"action": "list"})
        self.assertTrue(
            "master" in result
            or "main" in result
            or "还没有提交" in result
            or "没有分支" in result
        )

    def test_git_branch_invalid_action(self):
        self._init_git_repo()
        tools = create_git_tools(self.workspace)
        branch_tool = next(t for t in tools if t.name == "git_branch")
        result = branch_tool.invoke({"action": "invalid"})
        self.assertIn("未知操作", result)

    def test_get_git_context_non_repo(self):
        result = get_git_context(self.workspace)
        self.assertIsNone(result)

    def test_get_git_context_repo(self):
        self._init_git_repo()
        result = get_git_context(self.workspace)
        self.assertIsNotNone(result)
        self.assertTrue(
            "当前分支" in result or "尚未初始化" in result
        )

    def test_clip_git_output(self):
        short = "short text"
        self.assertEqual(_clip_git_output(short), short)

        long_text = "x" * 20000
        clipped = _clip_git_output(long_text)
        self.assertLess(len(clipped), len(long_text))
        self.assertIn("截断", clipped)

    def test_run_git_invalid_command(self):
        code, stdout, stderr = _run_git(["invalid_cmd_xyz"], self.workspace)
        self.assertNotEqual(code, 0)


if __name__ == "__main__":
    unittest.main()