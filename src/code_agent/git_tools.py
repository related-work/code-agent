from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from langchain_core.tools import tool

logger = logging.getLogger("code_agent.git_tools")

MAX_GIT_OUTPUT_CHARS = 12_000


def _is_git_repo(workspace_root: Path) -> bool:
    return (workspace_root / ".git").is_dir()


def _run_git(args: list[str], cwd: Path, timeout: int = 15) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=timeout,
        )
        return result.returncode, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"git 命令超时 ({timeout}s)"
    except FileNotFoundError:
        return -1, "", "git 命令不可用，请确认已安装 git"


def _clip_git_output(text: str, max_chars: int = MAX_GIT_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [输出截断，共 {len(text)} 字符]"


def create_git_tools(workspace_root: Path) -> list:
    if not _is_git_repo(workspace_root):
        return []

    workspace_root = workspace_root.resolve()

    @tool
    def git_status() -> str:
        """查看 git 工作区状态，显示已修改、已暂存和未跟踪的文件。"""
        code, stdout, stderr = _run_git(["status", "--porcelain"], workspace_root)
        if code != 0:
            return f"git status 失败: {stderr}"
        if not stdout:
            return "工作区干净，没有未提交的变更。"
        lines = ["git status:"]
        for line in stdout.splitlines():
            prefix = line[:2]
            path = line[3:]
            if prefix == "??":
                lines.append(f"  ? {path}  (未跟踪)")
            elif prefix.startswith("M"):
                lines.append(f"  M {path}  (已修改)")
            elif prefix.startswith("A"):
                lines.append(f"  A {path}  (已暂存)")
            elif prefix.startswith("D"):
                lines.append(f"  D {path}  (已删除)")
            elif prefix.startswith("R"):
                lines.append(f"  R {path}  (已重命名)")
            else:
                lines.append(f"  {prefix} {path}")
        return _clip_git_output("\n".join(lines))

    @tool
    def git_diff() -> str:
        """查看工作区中未暂存的变更内容（unified diff 格式）。"""
        code, stdout, stderr = _run_git(["diff"], workspace_root)
        if code != 0:
            return f"git diff 失败: {stderr}"
        if not stdout:
            return "没有未暂存的变更。"
        return _clip_git_output(stdout)

    @tool
    def git_diff_staged() -> str:
        """查看已暂存（git add 后）的变更内容。"""
        code, stdout, stderr = _run_git(["diff", "--cached"], workspace_root)
        if code != 0:
            return f"git diff --cached 失败: {stderr}"
        if not stdout:
            return "没有已暂存的变更。"
        return _clip_git_output(stdout)

    @tool
    def git_log(n: int = 10) -> str:
        """查看最近 n 条 git 提交记录。

        参数:
        - n: 要显示的提交数量，默认 10
        """
        n = max(1, min(n, 50))
        code, stdout, stderr = _run_git(
            ["log", "--oneline", "--decorate", f"-n{n}"], workspace_root
        )
        if code != 0:
            if "does not have any commits" in stderr:
                return "仓库中没有提交记录。"
            return f"git log 失败: {stderr}"
        if not stdout:
            return "仓库中没有提交记录。"
        return _clip_git_output(stdout)

    @tool
    def git_commit(message: str) -> str:
        """提交当前所有已暂存的变更。

        参数:
        - message: 提交信息（commit message）
        """
        if not message.strip():
            return "提交信息不能为空"
        code, stdout, stderr = _run_git(
            ["commit", "-m", message], workspace_root, timeout=30
        )
        if code != 0:
            return f"git commit 失败: {stderr}"
        return stdout or "提交成功"

    @tool
    def git_branch(action: str = "list", name: str = "") -> str:
        """列出、创建或切换 git 分支。

        参数:
        - action: "list"（列出所有分支）、"create"（创建新分支）、"switch"（切换分支）
        - name: 分支名称（create/switch 时必需）
        """
        if action == "list":
            code, stdout, stderr = _run_git(["branch", "-a"], workspace_root)
            if code != 0:
                if "no commits yet" in stderr.lower() or "does not have any commits" in stderr:
                    return "仓库中还没有提交，因此也没有分支。请先创建初始提交。"
                return f"git branch 失败: {stderr}"
            if not stdout:
                return "仓库中没有分支。"
            return _clip_git_output(stdout)
        elif action == "create":
            if not name.strip():
                return "创建分支需要提供分支名称"
            code, stdout, stderr = _run_git(["checkout", "-b", name], workspace_root)
            if code != 0:
                return f"创建分支失败: {stderr}"
            return f"已创建并切换到分支: {name}"
        elif action == "switch":
            if not name.strip():
                return "切换分支需要提供分支名称"
            code, stdout, stderr = _run_git(["checkout", name], workspace_root)
            if code != 0:
                return f"切换分支失败: {stderr}"
            return f"已切换到分支: {name}"
        else:
            return f"未知操作: {action}，支持 list / create / switch"

    return [git_status, git_diff, git_diff_staged, git_log, git_commit, git_branch]


def get_git_context(workspace_root: Path) -> str | None:
    """获取当前 git 仓库的上下文摘要，用于系统提示。"""
    if not _is_git_repo(workspace_root):
        return None

    parts: list[str] = []

    code, branch, _ = _run_git(
        ["rev-parse", "--abbrev-ref", "HEAD"], workspace_root
    )
    if code == 0 and branch:
        parts.append(f"当前分支: {branch}")
    elif code != 0:
        parts.append("仓库尚未初始化（无提交）")

    code, log_out, _ = _run_git(
        ["log", "--oneline", "-n3"], workspace_root
    )
    if code == 0 and log_out:
        parts.append(f"最近提交:\n{log_out}")

    code, status_out, _ = _run_git(
        ["status", "--porcelain"], workspace_root
    )
    if code == 0:
        changed = len([l for l in status_out.splitlines() if l.strip()]) if status_out else 0
        if changed > 0:
            parts.append(f"未提交变更: {changed} 个文件")

    if not parts:
        return None
    return "\n".join(parts)