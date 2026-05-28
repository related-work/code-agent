from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.tools import tool as lc_tool

logger = logging.getLogger("code_agent.memory")

MEMORY_FILE = ".code-agent/memory.md"

DEFAULT_MEMORY_TEMPLATE = """\
# Agent Memory

## User Preferences
<!-- 用户偏好：编码风格、工具选择、交互方式等 -->

## Project Conventions
<!-- 项目约定：目录结构、命名规范、框架选择等 -->

## Learned Corrections
<!-- 历史纠错：用户纠正过的错误模式 -->

## Frequently Used
<!-- 常用信息：命令、文件路径、配置等 -->
"""


class AgentMemory:
    """管理 .code-agent/memory.md 的读写。

    启动时读取并注入 system prompt，运行时 LLM 可通过工具更新。
    """

    def __init__(self, workspace_root: Path) -> None:
        self._workspace_root = workspace_root
        self._path = workspace_root / MEMORY_FILE

    @property
    def path(self) -> Path:
        return self._path

    def read(self) -> str:
        if not self._path.exists():
            return ""
        try:
            return self._path.read_text(encoding="utf-8")
        except Exception:
            logger.warning("读取 memory 文件失败: %s", self._path, exc_info=True)
            return ""

    def write(self, content: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(content, encoding="utf-8")

    def ensure_exists(self) -> None:
        if not self._path.exists():
            self.write(DEFAULT_MEMORY_TEMPLATE)

    def update_section(self, section: str, content: str) -> str:
        """更新或追加指定 section 的内容。

        section 名称如 "User Preferences", "Project Conventions" 等。
        content 为要设置的新内容（覆盖该 section 下的条目）。
        """
        current = self.read()
        if not current:
            current = DEFAULT_MEMORY_TEMPLATE

        header = f"## {section}"
        lines = current.splitlines(keepends=True)

        section_start: int | None = None
        section_end: int | None = None

        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped == header:
                section_start = i
            elif section_start is not None and stripped.startswith("## "):
                section_end = i
                break

        if section_start is None:
            new_lines = list(lines)
            new_lines.append(f"\n{header}\n{content}\n")
            self.write("".join(new_lines))
            return f"已新增 section: {section}"

        if section_end is None:
            section_end = len(lines)

        new_lines = list(lines[: section_start + 1])
        new_lines.append(f"{content}\n")
        if section_end < len(lines):
            new_lines.append("\n")
        new_lines.extend(lines[section_end:])

        self.write("".join(new_lines))
        return f"已更新 section: {section}"

    def reset(self) -> None:
        self.write(DEFAULT_MEMORY_TEMPLATE)

    def delete(self) -> None:
        if self._path.exists():
            self._path.unlink()


def _make_update_memory_tool(memory: AgentMemory):
    @lc_tool
    def update_memory(section: str, content: str) -> str:
        """更新 agent 长期记忆的指定 section。

        section 可选值: "User Preferences", "Project Conventions", "Learned Corrections", "Frequently Used"
        content: 该 section 的新内容（Markdown 格式，覆盖旧内容）。

        当用户纠正你的错误、表达偏好、或你发现项目约定时，主动调用此工具记录。
        """
        valid_sections = {"User Preferences", "Project Conventions", "Learned Corrections", "Frequently Used"}
        if section not in valid_sections:
            return f"无效的 section: {section}。可选值: {', '.join(sorted(valid_sections))}"
        return memory.update_section(section, content)

    return update_memory


def _make_read_memory_tool(memory: AgentMemory):
    @lc_tool
    def read_memory() -> str:
        """读取 agent 的长期记忆，包含用户偏好、项目约定、历史纠错和常用信息。"""
        content = memory.read()
        if not content:
            return "(暂无记忆)"
        return content

    return read_memory


def make_memory_tools(memory: AgentMemory) -> list:
    return [
        _make_update_memory_tool(memory),
        _make_read_memory_tool(memory),
    ]