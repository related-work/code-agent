from __future__ import annotations

import difflib
import logging
from pathlib import Path

logger = logging.getLogger("code_agent.diff_view")

MAX_DIFF_LINES = 200


def generate_diff(
    file_path: str | Path,
    old_content: str,
    new_content: str,
    context_lines: int = 3,
) -> str:
    """生成 unified diff 文本。

    Parameters
    ----------
    file_path : str | Path
        文件路径，用于 diff 头部。
    old_content : str
        修改前的内容。
    new_content : str
        修改后的内容。
    context_lines : int
        上下文行数，默认 3。

    Returns
    -------
    str
        unified diff 格式的文本。
    """
    file_path = str(file_path)
    old_lines = old_content.splitlines(keepends=True)
    new_lines = new_content.splitlines(keepends=True)

    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=f"a/{file_path}",
        tofile=f"b/{file_path}",
        n=context_lines,
    )
    diff_lines = list(diff)
    if not diff_lines:
        return f"(文件 {file_path} 没有变化)"

    if len(diff_lines) > MAX_DIFF_LINES:
        truncated = diff_lines[:MAX_DIFF_LINES]
        truncated.append(
            f"\n... [diff 截断，共 {len(diff_lines)} 行，仅显示前 {MAX_DIFF_LINES} 行]"
        )
        return "".join(truncated)

    return "".join(diff_lines)


def print_colored_diff(diff_text: str) -> None:
    """在终端中以 ANSI 颜色输出 diff。

    - 以 ``+`` 开头的行显示为绿色
    - 以 ``-`` 开头的行显示为红色
    - 以 ``@@`` 开头的行显示为青色
    - 其他行保持默认颜色
    """
    GREEN = "\033[32m"
    RED = "\033[31m"
    CYAN = "\033[36m"
    RESET = "\033[0m"

    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            print(f"{line}")
        elif line.startswith("@@"):
            print(f"{CYAN}{line}{RESET}")
        elif line.startswith("+"):
            print(f"{GREEN}{line}{RESET}")
        elif line.startswith("-"):
            print(f"{RED}{line}{RESET}")
        else:
            print(line)


def compute_file_diff(
    workspace_root: Path,
    file_path: str,
    old_content: str,
) -> str | None:
    """计算文件修改前后的 diff。

    读取磁盘上的当前内容作为 new_content，与传入的 old_content 对比。

    Parameters
    ----------
    workspace_root : Path
        工作区根目录。
    file_path : str
        相对于工作区的文件路径。
    old_content : str
        修改前的内容。

    Returns
    -------
    str | None
        diff 文本，如果文件不存在或没有变化则返回 None。
    """
    target = (workspace_root / file_path).resolve()
    if not target.is_file():
        return None

    try:
        new_content = target.read_text(encoding="utf-8")
    except OSError:
        return None

    if old_content == new_content:
        return None

    return generate_diff(file_path, old_content, new_content)


def compute_diff_summary(diff_text: str, max_chars: int = 300) -> str:
    """从 diff 文本中提取简短摘要，用于存入 events。

    Parameters
    ----------
    diff_text : str
        完整的 diff 文本。
    max_chars : int
        摘要最大字符数。

    Returns
    -------
    str
        摘要文本。
    """
    if len(diff_text) <= max_chars:
        return diff_text

    added = diff_text.count("\n+") - diff_text.count("\n+++")
    removed = diff_text.count("\n-") - diff_text.count("\n---")
    return f"+{added} -{removed} 行变更\n{diff_text[:max_chars]}..."