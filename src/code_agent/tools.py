from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
from typing import Callable, Iterable

from langchain_core.tools import tool

from code_agent.safety import check_command
from code_agent.sandbox import SandboxConfig, _probe_bwrap, run_sandboxed
from code_agent.git_tools import create_git_tools
from code_agent.test_runner import create_test_tools
from code_agent.lint_runner import create_lint_tools

logger = logging.getLogger("code_agent.tools")


MAX_FILE_CHARS = 12_000
MAX_COMMAND_OUTPUT_CHARS = 30_000
MAX_SEARCH_RESULTS = 50
DEFAULT_LIST_LIMIT = 200
DEFAULT_READ_START_LINE = 1
DEFAULT_READ_END_LINE = 200
DEFAULT_COMMAND_TIMEOUT = 30


def _resolve_workspace_path(workspace_root: Path, raw_path: str) -> Path:
    """解析用户传入路径，并阻止路径跳出工作区根目录。"""
    candidate = (workspace_root / raw_path).resolve()
    root = workspace_root.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"Path escapes workspace: {raw_path}")
    return candidate


def _format_directory_entries(entries: list[Path], workspace_root: Path) -> str:
    """将目录项格式化为相对工作区的多行文本输出。"""
    if not entries:
        return "(empty)"
    lines: list[str] = []
    for entry in entries:
        relative = entry.relative_to(workspace_root)
        suffix = "/" if entry.is_dir() else ""
        lines.append(f"{relative}{suffix}")
    return "\n".join(lines)


def _iter_paths_with_depth(root: Path, recursive: bool, max_depth: int) -> Iterable[Path]:
    """按最大深度遍历目录项，避免递归搜索范围失控。"""
    if not recursive:
        yield from root.iterdir()
        return

    for candidate in root.rglob("*"):
        depth = len(candidate.relative_to(root).parts)
        if depth <= max_depth:
            yield candidate


def _clip_text_output(text: str, max_chars: int) -> str:
    """裁剪过长文本输出，避免单次工具返回过大。"""
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n... [truncated]"


class TodoStore:
    """可变的待办列表存储，供工具和 graph 共享。"""

    def __init__(self, on_change: Callable[[list[dict]], None] | None = None) -> None:
        self.items: list[dict] = []
        self._on_change = on_change

    def get(self) -> list[dict]:
        return list(self.items)

    def set(self, items: list[dict]) -> None:
        self.items = items
        if self._on_change is not None:
            self._on_change(items)


_STATUS_SYMBOLS = {
    "pending": "○",
    "in_progress": "●",
    "done": "✓",
}


class TodoPrinter:
    """将 TodoStore 中的待办列表格式化输出到终端，供用户实时查看。"""

    def __init__(self, file=None) -> None:
        self._file = file or sys.stdout

    def display(self, items: list[dict]) -> None:
        if not items:
            return

        done_count = sum(1 for i in items if i.get("status") == "done")
        total = len(items)

        lines: list[str] = []
        lines.append("")
        lines.append(f"  ── 待办列表 [{done_count}/{total} 已完成] ──")

        for item in items:
            status = item.get("status", "pending")
            symbol = _STATUS_SYMBOLS.get(status, "○")
            desc = item.get("desc", "")
            item_id = item.get("id", "?")

            if status == "done":
                line = f"  {symbol} [{item_id}] {desc}"
            elif status == "in_progress":
                line = f"  {symbol} [{item_id}] {desc}  ← 进行中"
            else:
                line = f"  {symbol} [{item_id}] {desc}"
            lines.append(line)

        lines.append("  ──────────────────────────")
        lines.append("")

        self._file.write("\n".join(lines) + "\n")
        self._file.flush()


@tool
def create_plan(steps: list[str]) -> str:
    """为复杂的多步骤任务创建执行计划。简单任务（单文件修改、快速查询）无需调用此工具。

    参数 steps 是有序的步骤描述列表，每个元素是一个步骤的简要说明。
    创建计划后，系统会引导你按顺序逐步执行。
    如需调整计划，再次调用此工具即可替换原计划。
    """
    if not steps:
        return "计划不能为空。"
    lines: list[str] = [f"已创建执行计划（{len(steps)} 步）:"]
    for i, step in enumerate(steps, 1):
        lines.append(f"  {i}. {step}")
    return "\n".join(lines)


def create_workspace_tools(workspace_root: Path, todo_store: TodoStore | None = None, sandbox_config: SandboxConfig | None = None) -> list:
    workspace_root = workspace_root.resolve()

    @tool
    def list_files(
        path: str = ".",
        recursive: bool = False,
        max_depth: int = 3,
        limit: int = DEFAULT_LIST_LIMIT,
    ) -> str:
        """列出工作区内指定目录下的文件和子目录。"""
        target = _resolve_workspace_path(workspace_root, path)
        if not target.exists():
            return f"Path not found: {path}"
        if not target.is_dir():
            return f"Not a directory: {path}"
        if max_depth < 1:
            return "max_depth must be >= 1"
        if limit < 1:
            return "limit must be >= 1"

        entries = sorted(_iter_paths_with_depth(target, recursive, max_depth))
        truncated = len(entries) > limit
        output = _format_directory_entries(entries[:limit], workspace_root)
        if truncated:
            output += f"\n... [truncated to first {limit} entries]"
        return output

    @tool
    def read_file(
        path: str,
        start_line: int = DEFAULT_READ_START_LINE,
        end_line: int = DEFAULT_READ_END_LINE,
    ) -> str:
        """读取工作区内的 UTF-8 文本文件内容。"""
        target = _resolve_workspace_path(workspace_root, path)
        if not target.exists():
            return f"Path not found: {path}"
        if not target.is_file():
            return f"Not a file: {path}"
        if start_line < 1:
            return "start_line must be >= 1"
        if end_line < start_line:
            return "end_line must be >= start_line"

        lines = target.read_text(encoding="utf-8").splitlines()
        selected_lines = lines[start_line - 1 : end_line]

        numbered_lines = [
            f"{index:4d}: {line}"
            for index, line in enumerate(selected_lines, start=start_line)
        ]
        if not numbered_lines:
            return f"No content in requested range: {start_line}-{end_line}"

        content = "\n".join(numbered_lines)
        return _clip_text_output(content, MAX_FILE_CHARS)

    @tool
    def search_text(
        query: str,
        path: str = ".",
        glob: str | None = None,
        max_results: int = MAX_SEARCH_RESULTS,
    ) -> str:
        """使用 ripgrep 在工作区文件中搜索指定文本。"""
        target = _resolve_workspace_path(workspace_root, path)
        if not target.exists():
            return f"Path not found: {path}"
        if max_results < 1:
            return "max_results must be >= 1"

        command = [
            "rg",
            "--line-number",
            "--no-heading",
            "--color",
            "never",
            "--max-count",
            str(max_results),
            query,
        ]
        if glob:
            command.extend(["--glob", glob])
        command.append(str(target))

        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                cwd=workspace_root,
            )
        except FileNotFoundError:
            return "ripgrep is not installed"

        if result.returncode == 1:
            return f"No matches found for: {query}"
        if result.returncode != 0:
            return result.stderr.strip() or "search failed"

        return _clip_text_output(result.stdout.strip(), MAX_FILE_CHARS)

    @tool
    def search_files(
        pattern: str,
        path: str = ".",
        max_results: int = MAX_SEARCH_RESULTS,
    ) -> str:
        """按文件名 glob 模式搜索工作区内的文件路径。"""
        target = _resolve_workspace_path(workspace_root, path)
        if not target.exists():
            return f"Path not found: {path}"
        if max_results < 1:
            return "max_results must be >= 1"

        if target.is_file():
            matches = [target] if target.match(pattern) else []
        else:
            matches = sorted(p for p in target.rglob(pattern) if p.is_file())

        if not matches:
            return f"No files matching pattern: {pattern}"

        truncated = len(matches) > max_results
        matches = matches[:max_results]

        lines: list[str] = []
        for match in matches:
            relative = match.relative_to(workspace_root)
            lines.append(str(relative))

        output = "\n".join(lines)
        if truncated:
            output += f"\n... [truncated to first {max_results} results]"
        return _clip_text_output(output, MAX_FILE_CHARS)

    @tool
    def write_file(path: str, content: str) -> str:
        """将指定内容写入工作区文件，不存在时自动创建。"""
        target = _resolve_workspace_path(workspace_root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        logger.info("write_file: %s (%d chars)", path, len(content))
        return f"已写入文件: {path}"

    @tool
    def replace_in_file(
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        """在工作区文件中替换指定文本片段。默认只替换第一处匹配，设置 replace_all=True 替换全部。"""
        target = _resolve_workspace_path(workspace_root, path)
        if not target.exists():
            return f"Path not found: {path}"
        if not target.is_file():
            return f"Not a file: {path}"
        if not old_text:
            return "old_text must not be empty"

        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            return "未找到要替换的文本"

        if replace_all:
            updated = content.replace(old_text, new_text)
            target.write_text(updated, encoding="utf-8")
            logger.info("replace_in_file: %s, 替换全部 %d 处", path, count)
            return f"已完成替换: {path}，共替换 {count} 处"

        if count > 1:
            logger.warning("replace_in_file: %s 有 %d 处匹配，拒绝模糊替换", path, count)
            return (
                f"在 {path} 中找到 {count} 处匹配，但 replace_all=False，未执行替换。"
                "请提供更精确的 old_text 以唯一匹配目标位置，或设置 replace_all=True 替换全部。"
            )

        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        logger.info("replace_in_file: %s, 替换 1 处", path)
        return f"已完成替换: {path}，共替换 1 处"

    @tool
    def batch_edit(edits: list[dict]) -> str:
        """原子性批量替换多个文件中的文本片段。所有替换要么全部成功，要么全部回滚。

        参数 edits 是一个列表，每个元素包含:
        - path: 文件路径
        - old_text: 要替换的原始文本
        - new_text: 替换后的新文本
        """
        if not edits:
            return "edits 列表不能为空"

        validation_errors: list[str] = []
        for i, edit in enumerate(edits):
            path = edit.get("path", "")
            old_text = edit.get("old_text", "")
            new_text = edit.get("new_text", "")

            if not path:
                validation_errors.append(f"edit[{i}]: path 不能为空")
                continue
            if not old_text:
                validation_errors.append(f"edit[{i}]: old_text 不能为空")
                continue

            target = _resolve_workspace_path(workspace_root, path)
            if not target.exists():
                validation_errors.append(f"edit[{i}]: 文件不存在: {path}")
                continue
            if not target.is_file():
                validation_errors.append(f"edit[{i}]: 不是文件: {path}")
                continue

            content = target.read_text(encoding="utf-8")
            count = content.count(old_text)
            if count == 0:
                validation_errors.append(f"edit[{i}]: 在 {path} 中未找到要替换的文本")
            elif count > 1:
                validation_errors.append(
                    f"edit[{i}]: 在 {path} 中找到 {count} 处匹配，请提供更精确的 old_text"
                )

        if validation_errors:
            return "批量替换预校验失败，未执行任何修改:\n" + "\n".join(
                f"  - {e}" for e in validation_errors
            )

        snapshots: dict[str, str] = {}
        for edit in edits:
            path = edit["path"]
            target = _resolve_workspace_path(workspace_root, path)
            if path not in snapshots:
                snapshots[path] = target.read_text(encoding="utf-8")

        results: list[str] = []
        try:
            for edit in edits:
                path = edit["path"]
                old_text = edit["old_text"]
                new_text = edit["new_text"]
                target = _resolve_workspace_path(workspace_root, path)
                content = target.read_text(encoding="utf-8")
                updated = content.replace(old_text, new_text, 1)
                target.write_text(updated, encoding="utf-8")
                results.append(f"{path}: 替换 1 处")
        except Exception as exc:
            for path, original in snapshots.items():
                target = _resolve_workspace_path(workspace_root, path)
                target.write_text(original, encoding="utf-8")
            logger.error("batch_edit: 执行失败，已回滚所有修改: %s", exc)
            return f"批量替换执行失败，已回滚所有修改: {exc}"

        logger.info("batch_edit: 成功完成 %d 处替换", len(results))
        return f"批量替换完成 ({len(results)} 处):\n" + "\n".join(f"  - {r}" for r in results)

    @tool
    def run_command(command: str, timeout: int = DEFAULT_COMMAND_TIMEOUT) -> str:
        """在工作区根目录执行一条 shell 命令并返回输出。"""
        return _execute_command(command, timeout, workspace_root, sandbox_config)

    @tool
    def write_todos(todos: list[str]) -> str:
        """为复杂的多步骤任务写入待办列表。仅在任务涉及2个及以上独立子步骤时使用。
        单文件修改、简单查询等任务不需要创建待办。

        参数 todos 是待办描述列表，每个元素是一个子步骤的描述。
        """
        if todo_store is None:
            return "待办功能不可用"

        if len(todos) < 2:
            return "待办至少需要 2 项。简单任务请直接执行，无需创建待办。"

        items: list[dict] = []
        for i, desc in enumerate(todos):
            items.append({
                "id": str(i + 1),
                "desc": desc,
                "status": "pending",
            })

        todo_store.set(items)

        lines: list[str] = [f"已写入待办列表（{len(items)} 项）:"]
        for item in items:
            lines.append(f"  [{item['id']}] {item['desc']} - pending")
        return "\n".join(lines)

    @tool
    def update_todo(todo_id: str, status: str) -> str:
        """更新待办列表中某项的状态。

        参数:
        - todo_id: 待办编号（如 "1", "2"）
        - status: 新状态，必须是 "in_progress"、"done" 或 "pending" 之一
        """
        if todo_store is None:
            return "待办功能不可用"

        valid_statuses = {"pending", "in_progress", "done"}
        if status not in valid_statuses:
            return f"无效状态: {status}，必须是 {', '.join(sorted(valid_statuses))} 之一"

        items = todo_store.get()
        if not items:
            return "当前没有待办列表。请先使用 write_todos 创建待办。"

        found = False
        for item in items:
            if item["id"] == todo_id:
                item["status"] = status
                found = True
                break

        if not found:
            return f"未找到待办 {todo_id}，当前待办包含: {', '.join(i['id'] for i in items)}"

        todo_store.set(items)

        lines: list[str] = ["待办状态已更新:"]
        for item in items:
            lines.append(f"  [{item['id']}] {item['desc']} - {item['status']}")
        return "\n".join(lines)

    tools = [
        list_files,
        read_file,
        search_text,
        search_files,
        write_file,
        replace_in_file,
        batch_edit,
        run_command,
        create_plan,
    ]
    if todo_store is not None:
        tools.extend([write_todos, update_todo])
    tools.extend(create_git_tools(workspace_root))
    tools.extend(create_test_tools(workspace_root))
    tools.extend(create_lint_tools(workspace_root))
    return tools


def _execute_command(
    command: str,
    timeout: int,
    workspace_root: Path,
    sandbox_config: SandboxConfig | None = None,
) -> str:
    if not command.strip():
        return "command must not be empty"
    if timeout < 1:
        return "timeout must be >= 1"

    block_reason = check_command(command)
    if block_reason is not None:
        logger.warning("命令被安全策略拦截: %s, 原因: %s", command[:80], block_reason)
        return f"命令被安全策略拦截: {command}，原因: {block_reason}"

    effective_sandbox = sandbox_config
    if effective_sandbox is not None and effective_sandbox.enabled and not _probe_bwrap():
        logger.warning("run_command: 沙箱已启用但 bwrap 不可用，降级为直接执行")
        effective_sandbox = None

    logger.info("run_command: %s (timeout=%ds, sandbox=%s)", command[:120], timeout,
                 "on" if effective_sandbox and effective_sandbox.enabled else "off")

    try:
        if effective_sandbox is not None and effective_sandbox.enabled:
            result = run_sandboxed(command, workspace_root, effective_sandbox, timeout=timeout)
        else:
            result = subprocess.run(
                command,
                shell=True,
                check=False,
                capture_output=True,
                text=True,
                cwd=workspace_root,
                timeout=timeout,
            )
    except subprocess.TimeoutExpired:
        logger.warning("run_command: 超时 (%ds): %s", timeout, command[:80])
        return f"命令执行超时 ({timeout}s): {command}"

    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    if len(stdout) > MAX_COMMAND_OUTPUT_CHARS:
        logger.info("run_command: stdout 截断 %d → %d chars", len(stdout), MAX_COMMAND_OUTPUT_CHARS)
        stdout = stdout[:MAX_COMMAND_OUTPUT_CHARS] + f"\n... [stdout 截断，共 {len(result.stdout.strip())} 字符]"
    if len(stderr) > MAX_COMMAND_OUTPUT_CHARS:
        logger.info("run_command: stderr 截断 %d → %d chars", len(stderr), MAX_COMMAND_OUTPUT_CHARS)
        stderr = stderr[:MAX_COMMAND_OUTPUT_CHARS] + f"\n... [stderr 截断，共 {len(result.stderr.strip())} 字符]"
    logger.debug("run_command: exit=%d, stdout=%d chars, stderr=%d chars", result.returncode, len(stdout), len(stderr))
    parts = [f"exit_code={result.returncode}"]
    if stdout:
        parts.append(f"stdout:\n{stdout}")
    if stderr:
        parts.append(f"stderr:\n{stderr}")
    return _clip_text_output("\n".join(parts), MAX_FILE_CHARS)


def create_todo_tools(todo_store: "TodoStore") -> list:
    """返回待办管理工具列表，供 MCP 等非本地后端复用。"""
    all_tools = create_workspace_tools(Path("."), todo_store=todo_store)
    todo_names = {"write_todos", "update_todo", "create_plan"}
    return [t for t in all_tools if t.name in todo_names]


def create_command_tool(workspace_root: Path, sandbox_config: SandboxConfig | None = None):
    workspace_root = workspace_root.resolve()

    @tool
    def run_command(command: str, timeout: int = DEFAULT_COMMAND_TIMEOUT) -> str:
        """在工作区根目录执行一条 shell 命令并返回输出。"""
        return _execute_command(command, timeout, workspace_root, sandbox_config)

    return run_command


def create_readonly_tools(workspace_root: Path) -> list:
    """兼容旧调用，返回当前完整的工作区工具集合。"""
    return create_workspace_tools(workspace_root)
