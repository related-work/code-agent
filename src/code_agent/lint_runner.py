from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from langchain_core.tools import tool

logger = logging.getLogger("code_agent.lint_runner")

MAX_LINT_OUTPUT_CHARS = 6_000
DEFAULT_LINT_TIMEOUT = 60

_LINTER_DETECTORS: list[tuple[str, str, list[str]]] = [
    (
        "ruff",
        "pyproject.toml",
        ["ruff", "check", "--output-format=concise"],
    ),
    (
        "eslint",
        "package.json",
        ["npx", "eslint", "--no-color", "--format=compact"],
    ),
]

_TYPECHECK_DETECTORS: list[tuple[str, str, list[str]]] = [
    (
        "mypy",
        "pyproject.toml",
        ["mypy", "--no-error-summary"],
    ),
    (
        "tsc",
        "tsconfig.json",
        ["npx", "tsc", "--noEmit", "--pretty", "false"],
    ),
]


def _run_lint_command(
    cmd: list[str],
    cwd: Path,
    timeout: int = DEFAULT_LINT_TIMEOUT,
) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=timeout,
        )
        return result.returncode, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"lint 命令超时 ({timeout}s)"
    except FileNotFoundError:
        return -1, "", f"lint 命令不可用: {' '.join(cmd)}"


def detect_linter(workspace_root: Path) -> tuple[str | None, list[str] | None]:
    """检测项目使用的 linter。

    Returns
    -------
    tuple[str | None, list[str] | None]
        (linter 名称, 默认命令参数)，未检测到时返回 (None, None)。
    """
    for name, config_file, default_args in _LINTER_DETECTORS:
        if (workspace_root / config_file).exists():
            return name, default_args
    return None, None


def detect_typechecker(workspace_root: Path) -> tuple[str | None, list[str] | None]:
    """检测项目使用的类型检查器。

    Returns
    -------
    tuple[str | None, list[str] | None]
        (类型检查器名称, 默认命令参数)，未检测到时返回 (None, None)。
    """
    for name, config_file, default_args in _TYPECHECK_DETECTORS:
        if (workspace_root / config_file).exists():
            return name, default_args
    return None, None


def create_lint_tools(workspace_root: Path) -> list:
    """创建 lint 和 typecheck 工具。如果未检测到则返回空列表。"""
    tools_list: list = []
    workspace_root = workspace_root.resolve()

    linter_name, linter_args = detect_linter(workspace_root)
    if linter_name is not None and linter_args is not None:

        @tool
        def lint(paths: list[str] | None = None) -> str:
            """运行项目 linter 检查代码质量。

            参数:
            - paths: 可选，指定要检查的文件路径列表。不传则检查全部文件。
            """
            cmd = list(linter_args)
            if paths:
                cmd.extend(paths)

            code, stdout, stderr = _run_lint_command(cmd, workspace_root)
            parts: list[str] = [f"linter: {linter_name}", f"exit_code={code}"]
            if stdout:
                if len(stdout) > MAX_LINT_OUTPUT_CHARS:
                    stdout = stdout[:MAX_LINT_OUTPUT_CHARS] + f"\n... [输出截断，共 {len(stdout)} 字符]"
                parts.append(stdout)
            if stderr:
                if len(stderr) > MAX_LINT_OUTPUT_CHARS:
                    stderr = stderr[:MAX_LINT_OUTPUT_CHARS] + f"\n... [输出截断，共 {len(stderr)} 字符]"
                parts.append(stderr)
            if code == 0 and not stdout:
                parts.append("没有 lint 问题。")
            return "\n".join(parts)

        tools_list.append(lint)

    typechecker_name, typechecker_args = detect_typechecker(workspace_root)
    if typechecker_name is not None and typechecker_args is not None:

        @tool
        def typecheck(paths: list[str] | None = None) -> str:
            """运行类型检查器验证类型正确性。

            参数:
            - paths: 可选，指定要检查的文件路径列表。不传则检查全部文件。
            """
            cmd = list(typechecker_args)
            if paths:
                cmd.extend(paths)

            code, stdout, stderr = _run_lint_command(cmd, workspace_root)
            parts: list[str] = [f"类型检查器: {typechecker_name}", f"exit_code={code}"]
            if stdout:
                if len(stdout) > MAX_LINT_OUTPUT_CHARS:
                    stdout = stdout[:MAX_LINT_OUTPUT_CHARS] + f"\n... [输出截断，共 {len(stdout)} 字符]"
                parts.append(stdout)
            if stderr:
                if len(stderr) > MAX_LINT_OUTPUT_CHARS:
                    stderr = stderr[:MAX_LINT_OUTPUT_CHARS] + f"\n... [输出截断，共 {len(stderr)} 字符]"
                parts.append(stderr)
            if code == 0 and not stdout:
                parts.append("没有类型错误。")
            return "\n".join(parts)

        tools_list.append(typecheck)

    return tools_list


def get_lint_context(workspace_root: Path) -> str | None:
    """获取 lint/typecheck 上下文，用于系统提示。"""
    parts: list[str] = []

    linter_name, _ = detect_linter(workspace_root)
    if linter_name:
        parts.append(f"linter: {linter_name}，使用 lint 工具检查代码质量。修改代码后应运行 lint 验证。")

    typechecker_name, _ = detect_typechecker(workspace_root)
    if typechecker_name:
        parts.append(f"类型检查器: {typechecker_name}，使用 typecheck 工具验证类型。修改代码后应运行 typecheck。")

    if not parts:
        return None
    return "\n".join(parts)