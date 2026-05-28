from __future__ import annotations

import asyncio
import json
import logging
import operator
import shlex
import sys
from pathlib import Path
from typing import Annotated, Callable, Literal, Protocol
from typing_extensions import TypedDict

from code_agent.context import compact_messages, trim_messages, microcompact_messages, ingest_tool_result, apply_aggregate_budget
from code_agent.config import VALID_APPROVAL_MODES
from code_agent.diff_view import compute_file_diff, generate_diff, print_colored_diff
from code_agent.git_tools import get_git_context
from code_agent.lint_runner import get_lint_context
from code_agent.test_runner import get_test_context
from code_agent.tools import TodoStore
from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

logger = logging.getLogger("code_agent.graph")

class SupportsInvoke(Protocol):
    def invoke(self, input: list[AnyMessage]) -> AIMessage:
        """根据当前消息列表生成下一条助手消息。"""
        ...

    async def ainvoke(self, input: list[AnyMessage]) -> AIMessage:
        """以异步方式根据当前消息列表生成下一条助手消息。"""
        ...

    async def astream(self, input: list[AnyMessage]):
        """以异步流式方式生成消息块。"""
        ...

    def bind_tools(self, tools: list):
        """将工具绑定到模型上，使模型能够发起工具调用。"""
        ...


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    llm_calls: Annotated[int, operator.add]
    token_usage: Annotated[int, operator.add]
    step_count: int
    pending_verification: bool
    pending_verification_paths: list[str]
    todo_list: list[dict]
    confirm_approved: bool
    plan: list[str]
    current_step: int
    file_snapshots: dict[str, str]


LOCAL_SYSTEM_PROMPT = (
    "You are a coding agent for local repository work. "
    "Be precise, propose safe changes, and stay within the current workspace. "
    "Use the available tools to inspect files, edit files, and run commands when needed. "
    "After edits, the system may automatically verify changed files before the task ends.\n\n"
    "Search tools:\n"
    "- `search_text`: search file contents with ripgrep (by text pattern).\n"
    "- `search_files`: find files by name using glob patterns (e.g. `*.py`, `**/test_*.py`).\n"
    "Use `search_files` when you know the file name but not its path; "
    "use `search_text` when you need to find where specific code or text appears.\n\n"
    "Task planning:\n"
    "- `create_plan`: create an ordered execution plan for complex multi-step tasks. "
    "The system will track your progress and guide you step by step. "
    "Call this FIRST for tasks that clearly involve 3+ sequential steps. "
    "For simple tasks, just execute directly without planning.\n"
    "- `write_todos`: write a todo list for complex multi-step tasks (requires 2+ items).\n"
    "- `update_todo`: mark a todo item as in_progress or done.\n"
    "Only use write_todos/update_todo for tasks with independent parallel steps. "
    "For sequential tasks, prefer `create_plan`. "
    "When a plan exists, follow it step by step."
)

MCP_FILESYSTEM_SYSTEM_PROMPT = """
You are a coding agent working inside a local repository through MCP filesystem tools.
Be precise, make the smallest viable change, and stay within the allowed workspace.

Rules:
1. Use the MCP filesystem tools exactly as they are exposed.
2. Do not invent project-specific tool names that do not exist.
3. Prefer the smallest useful sequence of tool calls.
4. Do not repeat the same tool call with the same arguments unless the previous result makes a retry necessary.
5. Before editing, read the target file or inspect the relevant directory unless the user already gave exact content to write.
6. After editing, verify by reading the changed file. If the task involves execution, then run a verification command only after the edit is done.
7. The system may automatically perform a final read-back verification after edit tools run, so incorporate that result before giving your final answer.

Task planning:
- For sequential multi-step tasks (3+ steps), use `create_plan` to create an execution plan FIRST.
  The system will track progress and guide you step by step.
- For tasks with independent parallel steps, use `write_todos` to create a todo list.
- Work through each step, calling `update_todo` to mark items in_progress and then done.
- DO NOT write TODO.md files or describe todos in chat — use the tools.

Recommended workflow:
1. Skip `list_allowed_directories` unless you are genuinely unsure of the workspace root.
    Most tasks don't need it — go directly to the work.
2. Use `list_directory` (NOT `directory_tree`) to explore. `directory_tree` dumps
    the ENTIRE recursive tree which is almost always too much data — prefer
    `list_directory` with a focused path and explore incrementally.
3. Use `read_file` to inspect the current content before editing.
4. Use `edit_file` for targeted changes.
5. Use `write_file` only when replacing the whole file is clearly simpler.
6. Read the file again to confirm the final content.

When editing files:
- `write_file` creates a new file or overwrites an existing one. Use it when creating
  a file from scratch or replacing the entire content.
- `edit_file` makes targeted text replacements in an EXISTING file. The file must
  already exist — never use `edit_file` to create a new file.
- `edit_file` expects:
  - `path`: file path (file must exist)
  - `edits`: a list of edit objects
  - each edit object must contain:
    - `oldText`: the exact old text to replace
    - `newText`: the replacement text
  - To create a new file, use `write_file` instead.

Example:
{
  "path": "demo_mcp.txt",
  "edits": [
    {
      "oldText": "mcp",
      "newText": "agent"
    }
  ]
}

Use the real filesystem MCP tool names directly, especially:
- `list_directory`
- `read_file`
- `write_file`
- `edit_file`
- `search_files`

Important parameter names:
- `search_files` expects:
  - `path`: directory to search from
  - `pattern`: text pattern to search
- Do not use `start_path`; use `path`.
""".strip()


def _parse_toml(text: str) -> dict:
    """解析 TOML 文本，兼容 Python 3.10（无 tomllib）和 3.11+。"""
    try:
        import tomllib
        return tomllib.loads(text)
    except ImportError:
        pass
    try:
        import tomli
        return tomli.loads(text)
    except ImportError:
        pass
    return {}


def _scan_project_context(workspace_root: Path) -> str | None:
    """扫描工作区根目录的项目配置文件，提取语言/框架/依赖信息。"""
    parts: list[str] = []

    pyproject = workspace_root / "pyproject.toml"
    if pyproject.exists():
        data = _parse_toml(pyproject.read_text(encoding="utf-8"))
        if data:
            project = data.get("project", {})
            name = project.get("name", "")
            if name:
                parts.append(f"Project: {name}")
            deps = project.get("dependencies", [])
            if deps:
                parts.append(f"Python dependencies: {', '.join(deps[:15])}")
                if len(deps) > 15:
                    parts.append(f"  ... and {len(deps) - 15} more")

    package_json = workspace_root / "package.json"
    if package_json.exists():
        try:
            data = json.loads(package_json.read_text(encoding="utf-8"))
            name = data.get("name", "")
            if name:
                parts.append(f"Project: {name}")
            deps = data.get("dependencies", {})
            if deps:
                dep_names = list(deps.keys())[:15]
                parts.append(f"JS dependencies: {', '.join(dep_names)}")
                if len(deps) > 15:
                    parts.append(f"  ... and {len(deps) - 15} more")
            dev_deps = data.get("devDependencies", {})
            if dev_deps:
                dev_names = list(dev_deps.keys())[:10]
                parts.append(f"JS devDependencies: {', '.join(dev_names)}")
        except Exception:
            pass

    cargo_toml = workspace_root / "Cargo.toml"
    if cargo_toml.exists():
        data = _parse_toml(cargo_toml.read_text(encoding="utf-8"))
        if data:
            pkg = data.get("package", {})
            name = pkg.get("name", "")
            if name:
                parts.append(f"Project: {name} (Rust)")
            deps = data.get("dependencies", {})
            if deps:
                dep_names = list(deps.keys())[:15]
                parts.append(f"Rust dependencies: {', '.join(dep_names)}")

    go_mod = workspace_root / "go.mod"
    if go_mod.exists():
        try:
            first_line = go_mod.read_text(encoding="utf-8").splitlines()[0]
            if first_line.startswith("module "):
                parts.append(f"Go module: {first_line.split(' ', 1)[1].strip()}")
        except Exception:
            pass

    detected: list[str] = []
    if (workspace_root / "pyproject.toml").exists() or (workspace_root / "setup.py").exists():
        detected.append("Python")
    if (workspace_root / "package.json").exists():
        detected.append("JavaScript/TypeScript")
    if (workspace_root / "Cargo.toml").exists():
        detected.append("Rust")
    if (workspace_root / "go.mod").exists():
        detected.append("Go")
    if detected:
        parts.insert(0, f"Languages: {', '.join(detected)}")

    if not parts:
        return None
    return "\n".join(parts)


def _capture_file_snapshots(
    edited_paths: list[str], workspace_root: Path | None
) -> dict[str, str]:
    """在工具执行前读取将被编辑的文件内容，保存为快照。"""
    if workspace_root is None:
        return {}
    snapshots: dict[str, str] = {}
    for path in edited_paths:
        file_path = workspace_root / path
        if file_path.is_file():
            try:
                snapshots[path] = file_path.read_text(encoding="utf-8")
            except Exception:
                pass
    return snapshots


def _show_edit_diffs_with_snapshots(
    edited_paths: list[str],
    workspace_root: Path | None,
    snapshots: dict[str, str],
) -> None:
    """使用快照生成准确的增减 diff。"""
    if workspace_root is None:
        return
    import subprocess
    for path in edited_paths:
        try:
            result = subprocess.run(
                ["git", "diff", "--", path],
                capture_output=True,
                text=True,
                cwd=workspace_root,
                timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                print(f"\n[diff] {path}")
                print_colored_diff(result.stdout.strip())
                continue

            file_path = workspace_root / path
            if not file_path.exists():
                if path in snapshots:
                    diff_text = generate_diff(path, snapshots[path], "")
                    print(f"\n[diff] {path} (已删除)")
                    print_colored_diff(diff_text)
                continue

            old_content = snapshots.get(path, "")
            new_content = file_path.read_text(encoding="utf-8")
            if old_content == new_content:
                continue
            diff_text = generate_diff(path, old_content, new_content)
            if diff_text:
                tag = " (新文件)" if not old_content else ""
                print(f"\n[diff] {path}{tag}")
                print_colored_diff(diff_text)
        except Exception:
            pass


def build_system_prompt(
    tool_backend: str,
    skill_prompt: str | None = None,
    workspace_root: Path | None = None,
    active_skill_name: str | None = None,
    memory_content: str | None = None,
) -> str:
    """根据工具后端、项目上下文和可用 skill 列表构建系统提示。"""
    if tool_backend == "mcp":
        base_prompt = MCP_FILESYSTEM_SYSTEM_PROMPT
    else:
        base_prompt = LOCAL_SYSTEM_PROMPT

    sections = [base_prompt]

    if memory_content and memory_content.strip():
        sections.append(f"## Agent Memory\n{memory_content}")

    if workspace_root is not None:
        project_ctx = _scan_project_context(workspace_root)
        if project_ctx is not None:
            sections.append(f"Project context:\n{project_ctx}")

        git_ctx = get_git_context(workspace_root)
        if git_ctx is not None:
            sections.append(f"Git context:\n{git_ctx}")

        test_ctx = get_test_context(workspace_root)
        if test_ctx is not None:
            sections.append(test_ctx)

        lint_ctx = get_lint_context(workspace_root)
        if lint_ctx is not None:
            sections.append(lint_ctx)

    if skill_prompt:
        sections.append(f"Active skill guidance:\n{skill_prompt}")

    # --- available skills for agent-driven activation ---
    from code_agent.skills import list_skill_metas as _lsm
    skill_lines: list[str] = ["## Available Skills"]
    skill_lines.append(
        "When a skill matches the task, call activate_skill(name) directly to enable it — "
        "the list below is always up to date, so you NEVER need to call list_available_skills. "
        "Call deactivate_skill() when task scope changes."
    )
    for m in _lsm():
        tag = " (已激活)" if m.name == active_skill_name else ""
        flags: list[str] = list(m.tags)
        if m.readonly:
            flags.append("只读")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        boundary_str = f" | 边界: {m.boundaries}" if m.boundaries else ""
        skill_lines.append(f"- **{m.name}**{tag}{flag_str}: {m.description}{boundary_str}")
    sections.append("\n".join(skill_lines))

    return "\n\n".join(sections)


MCP_TOOL_ARG_ALIASES: dict[str, dict[str, str]] = {
    "search_files": {
        "start_path": "path",
        "root_path": "path",
        "query": "pattern",
    },
    "list_directory": {
        "start_path": "path",
        "dir_path": "path",
    },
    "directory_tree": {
        "start_path": "path",
        "dir_path": "path",
    },
    "read_file": {
        "file_path": "path",
    },
    "write_file": {
        "file_path": "path",
    },
    "edit_file": {
        "file_path": "path",
    },
}


def normalize_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """对常见 MCP 参数别名做轻量归一化，减少工具参数错配。"""
    normalized_calls: list[dict] = []
    for tool_call in tool_calls:
        args = dict(tool_call.get("args", {}))
        alias_map = MCP_TOOL_ARG_ALIASES.get(tool_call.get("name", ""), {})
        for source_key, target_key in alias_map.items():
            if source_key in args and target_key not in args:
                args[target_key] = args.pop(source_key)

        normalized_call = dict(tool_call)
        normalized_call["args"] = args
        normalized_calls.append(normalized_call)
    return normalized_calls


def normalize_ai_message_tool_calls(message: AIMessage) -> AIMessage:
    """把 AIMessage 中的工具调用参数归一化后返回新消息对象。"""
    return AIMessage(
        content=message.content,
        additional_kwargs=message.additional_kwargs,
        tool_calls=normalize_tool_calls(getattr(message, "tool_calls", [])),
        response_metadata=message.response_metadata,
        name=message.name,
        id=message.id,
    )


def _is_retryable_error(exc: Exception) -> bool:
    """检测异常是否值得重试（token 超限或服务端临时错误）。"""
    msg = str(exc).lower()
    keywords = [
        # token 超限
        "token limit",
        "input token",
        "max token",
        "context length",
        "too many token",
        "too long",
        "maximum context",
        "reduce the length",
        # 服务端临时错误
        "system is busy",
        "engine busy",
        "please try again later",
        "service unavailable",
        "internal server error",
        "rate limit",
        "too many requests",
        "timeout",
        # 连接错误（requests/httpx 超时异常 str 可能为空）
    ]
    # 空消息但 exception 类型是超时或连接错误也值得重试
    # langchain_openai 底层用 httpx，所以也要覆盖 httpx 的超时类型
    if not msg:
        try:
            import httpx as _httpx
            _httpx_timeout = (_httpx.ReadTimeout, _httpx.ConnectTimeout, _httpx.RemoteProtocolError)
        except ImportError:
            _httpx_timeout = ()
        try:
            import requests as _requests
            _req_timeout = (_requests.Timeout, _requests.ConnectionError)
        except ImportError:
            _req_timeout = ()
        if isinstance(exc, (*_req_timeout, *_httpx_timeout, TimeoutError, ConnectionError)):
            return True
    return any(kw in msg for kw in keywords)


_MAX_RETRY_ATTEMPTS = 2
_TOKEN_LIMIT_RETRY_RATIO = 0.75


async def _invoke_model(
    model: SupportsInvoke,
    messages: list[AnyMessage],
    on_llm_token: Callable[[str], None] | None,
) -> AIMessage:
    """执行一次模型调用（非流式或流式），返回响应消息。"""
    if on_llm_token is None:
        if hasattr(model, "ainvoke"):
            return await model.ainvoke(messages)
        else:
            return model.invoke(messages)
    else:
        if hasattr(model, "astream"):
            merged_chunk: AIMessageChunk | None = None
            async for chunk in model.astream(messages):
                if merged_chunk is None:
                    merged_chunk = chunk
                else:
                    merged_chunk = merged_chunk + chunk

                if isinstance(chunk.content, str) and chunk.content:
                    on_llm_token(chunk.content)

            if merged_chunk is None:
                raise RuntimeError("模型流式调用未返回任何内容")

            return normalize_ai_message_tool_calls(
                AIMessage(
                content=merged_chunk.content,
                additional_kwargs=merged_chunk.additional_kwargs,
                tool_calls=getattr(merged_chunk, "tool_calls", []),
                response_metadata=merged_chunk.response_metadata,
                usage_metadata=getattr(merged_chunk, "usage_metadata", None),
                )
            )
        else:
            response = model.invoke(messages)
            if response.content:
                on_llm_token(str(response.content))
            return normalize_ai_message_tool_calls(response)


async def call_model(
    state: AgentState,
    model: SupportsInvoke,
    system_prompt: str,
    on_llm_token: Callable[[str], None] | None = None,
    max_context_tokens: int = 97_280,
    compact_model=None,
    workspace_root: Path | None = None,
    todo_store: TodoStore | None = None,
    active_skill_name: str | None = None,
    on_archive: Callable[[list[AnyMessage], str], None] | None = None,
) -> AgentState:
    """执行一次模型调用，并把响应追加到图状态中。

    当上下文压缩发生时，会用 RemoveMessage 删除旧消息，
    然后追加压缩后的消息，避免原始大消息留在 state 中导致循环压缩。
    """
    original_state_messages = state["messages"]
    # 如果 state 中已有 SystemMessage（如 /compact 后恢复），合并而非重复添加
    if original_state_messages and isinstance(original_state_messages[0], SystemMessage):
        existing_sys = str(original_state_messages[0].content)
        merged_sys = f"{system_prompt}\n\n{existing_sys}"
        messages = [SystemMessage(content=merged_sys), *original_state_messages[1:]]
    else:
        messages = [SystemMessage(content=system_prompt), *original_state_messages]

    todo_list = state.get("todo_list", [])
    if todo_store is not None:
        store_todos = todo_store.get()
        if store_todos:
            todo_list = store_todos

    messages = microcompact_messages(messages, workspace_root=workspace_root)

    # 消息数超阈值时强制压缩（token 预算之外的补充防线）
    msg_threshold = _get_msg_count_threshold(max_context_tokens)
    force_compact = len(messages) > msg_threshold
    if force_compact:
        logger.info(
            "call_model: 消息数 %d > 阈值 %d，强制压缩",
            len(messages), msg_threshold,
        )

    if compact_model is not None:
        messages = await compact_messages(
            messages, compact_model,
            max_tokens=max_context_tokens,
            workspace_root=workspace_root,
            active_skill_name=active_skill_name,
            force=force_compact,
        )
    else:
        messages = trim_messages(messages, max_tokens=max_context_tokens)

    compacted = len(messages) < len(original_state_messages) + 1
    if compacted and on_archive is not None:
        try:
            on_archive(original_state_messages, "auto_compact")
        except Exception as exc:
            logger.warning("call_model: 自动压缩归档失败: %s", exc)

    logger.debug("call_model: 输入 %d 条消息", len(messages))

    output_messages: list[AnyMessage] = []

    if compacted:
        for msg in original_state_messages:
            msg_id = getattr(msg, "id", None)
            if msg_id:
                output_messages.append(RemoveMessage(id=msg_id))
        for msg in messages:
            if not isinstance(msg, SystemMessage) or not getattr(msg, "id", None):
                output_messages.append(msg)
        logger.info(
            "call_model: 上下文已压缩，%d 条旧消息替换为 %d 条压缩消息",
            len(original_state_messages), len(messages),
        )

    current_messages = messages
    current_max_tokens = max_context_tokens

    # 在送模型之前注入 todo 列表（放在 output_messages 构建之后，
    # 避免 pollute 图状态）。压缩之后 LLM 需要重新看到当前任务进度。
    if todo_list:
        plan_lines: list[str] = ["[当前待办列表]"]
        for item in todo_list:
            status = item.get("status", "pending")
            plan_lines.append(f"  [{item.get('id', '?')}] {item.get('desc', '')} - {status}")
        pending = [i for i in todo_list if i.get("status") != "done"]
        if pending:
            next_item = pending[0]
            plan_lines.append(f"下一步应执行: [{next_item.get('id', '?')}] {next_item.get('desc', '')}")
        current_messages = [current_messages[0], SystemMessage(content="\n".join(plan_lines)), *current_messages[1:]]

    plan = state.get("plan", [])
    current_step = state.get("current_step", 0)
    if plan:
        plan_lines: list[str] = ["[当前执行计划]"]
        for i, step in enumerate(plan):
            if i < current_step:
                plan_lines.append(f"  {i + 1}. ~~{step}~~ ✓")
            elif i == current_step:
                plan_lines.append(f"  {i + 1}. **{step}** ← 当前")
            else:
                plan_lines.append(f"  {i + 1}. {step}")
        remaining = len(plan) - current_step
        plan_lines.append(f"进度: {current_step}/{len(plan)}，剩余 {remaining} 步")
        plan_lines.append("请按照计划顺序执行当前步骤。如需调整，可调用 create_plan 重新规划。")
        current_messages = [current_messages[0], SystemMessage(content="\n".join(plan_lines)), *current_messages[1:]]

    for attempt in range(_MAX_RETRY_ATTEMPTS + 1):
        try:
            response = await _invoke_model(model, current_messages, on_llm_token)
            break
        except Exception as exc:
            if attempt < _MAX_RETRY_ATTEMPTS and _is_retryable_error(exc):
                current_max_tokens = int(current_max_tokens * _TOKEN_LIMIT_RETRY_RATIO)
                logger.warning(
                    "call_model: API 错误可重试 (attempt %d/%d)，"
                    "max_tokens=%d: %s",
                    attempt + 1, _MAX_RETRY_ATTEMPTS + 1, current_max_tokens, exc,
                )
                current_messages = trim_messages(messages, max_tokens=current_max_tokens)
                continue
            raise

    if on_llm_token is None:
        response = normalize_ai_message_tool_calls(response)

    tool_calls = getattr(response, "tool_calls", [])
    if tool_calls:
        logger.info("call_model: 模型发起 %d 个工具调用: %s", len(tool_calls), [tc.get("name") for tc in tool_calls])
    else:
        logger.debug("call_model: 模型返回纯文本响应 (%d chars)", len(str(response.content)))

    token_usage = _estimate_token_usage(current_messages, response)

    output_messages.append(response)

    return {
        "messages": output_messages,
        "llm_calls": 1,
        "token_usage": token_usage,
    }


def _extract_plan_from_tool_calls(
    tool_calls: list[dict],
    current_plan: list[str],
    current_step: int,
) -> tuple[list[str], int]:
    """从工具调用列表中提取 create_plan 并更新计划进度。

    返回 (plan, current_step)：
    - create_plan 调用会替换现有计划并重置 current_step
    - 非 create_plan 工具调用会递增 current_step
    - 所有步骤完成后清空计划
    """
    plan = list(current_plan)
    step = current_step

    for tc in tool_calls:
        tc_name = tc.get("name", "")
        if tc_name == "create_plan":
            steps = tc.get("args", {}).get("steps", [])
            if steps:
                plan = steps
                step = 0
                logger.info("_extract_plan_from_tool_calls: create_plan %d 步", len(steps))

    if plan and step < len(plan):
        has_non_plan_tool = any(
            tc.get("name", "") not in ("create_plan",)
            for tc in tool_calls
        )
        if has_non_plan_tool:
            step += 1
            logger.debug("_extract_plan_from_tool_calls: 步进到 %d/%d", step, len(plan))

    if plan and step >= len(plan):
        logger.info("_extract_plan_from_tool_calls: 计划已完成，清空")
        plan = []
        step = 0

    return plan, step


EDIT_TOOL_NAMES = {"write_file", "replace_in_file", "edit_file", "batch_edit"}
READ_TOOL_CANDIDATES = ("read_text_file", "read_file")
CONFIRM_TOOL_NAMES = {"write_file", "replace_in_file", "edit_file", "batch_edit", "run_command", "git_commit"}

MAX_STEPS = 50
MAX_REPEATED_CALLS = 3

# 消息数超过此阈值时强制压缩。作为 token 预算的补充防线：
# microcompact 会缩小单条消息体积使 token 估算偏低，但消息数本身
# 也会增加 API 处理延迟（DeepSeek V3.2 的思考时间随消息数增长）。
# 取上下文窗口的 1/400 或 100 条的较大值作为兜底。
def _get_msg_count_threshold(max_context_tokens: int) -> int:
    return max(100, max_context_tokens // 400)

VERIFY_COMPRESS_MAX_LINES = 5
VERIFY_COMPRESS_MAX_CHARS = 300


def _ingest_tool_messages(
    messages: list[AnyMessage],
    workspace_root: Path | None = None,
) -> list[AnyMessage]:
    """对所有 ToolMessage 进行摄入时截断 + 验证消息压缩。

    1. 验证消息（auto_verify_*）：压缩为摘要，节省上下文空间
    2. 普通工具结果：基于规则的截断（head+tail），大结果缓存到磁盘
    3. 非 ToolMessage：原样保留

    返回的消息列表保留原始消息的 id，以便 add_messages reducer 正确替换。
    """
    result: list[AnyMessage] = []
    for msg in messages:
        tool_call_id = getattr(msg, "tool_call_id", "")

        if not isinstance(msg, ToolMessage):
            result.append(msg)
            continue

        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        name = getattr(msg, "name", "")
        msg_id = getattr(msg, "id", None)

        if isinstance(tool_call_id, str) and tool_call_id.startswith("auto_verify_"):
            if name in READ_TOOL_CANDIDATES:
                result.append(ToolMessage(
                    content=_summarize_read_result(content),
                    tool_call_id=tool_call_id,
                    name=name,
                    id=msg_id,
                ))
            elif name == "run_command":
                result.append(ToolMessage(
                    content=_summarize_command_result(content),
                    tool_call_id=tool_call_id,
                    name=name,
                    id=msg_id,
                ))
            else:
                result.append(msg)
            continue

        truncated = ingest_tool_result(
            content,
            str(tool_call_id),
            name,
            workspace_root,
        )
        result.append(ToolMessage(
            content=truncated,
            tool_call_id=msg.tool_call_id,
            name=name,
            id=msg_id,
        ))

    # 聚合预算：单轮内多个"新鲜"结果合计超过阈值时，
    # 将最大的几条持久化到磁盘
    result = apply_aggregate_budget(result, workspace_root)

    return result


def _summarize_read_result(content: str) -> str:
    """将 read_file 的完整输出压缩为摘要。"""
    lines = content.strip().splitlines()
    total_lines = len(lines)
    if total_lines <= VERIFY_COMPRESS_MAX_LINES:
        return content

    head_lines = lines[:VERIFY_COMPRESS_MAX_LINES]
    head_text = "\n".join(head_lines)
    return f"验证回读: 共 {total_lines} 行，前 {VERIFY_COMPRESS_MAX_LINES} 行:\n{head_text}\n... (已省略 {total_lines - VERIFY_COMPRESS_MAX_LINES} 行)"


def _summarize_command_result(content: str) -> str:
    """将 run_command 的完整输出压缩为摘要。"""
    if len(content) <= VERIFY_COMPRESS_MAX_CHARS:
        return content

    exit_code_line = ""
    for line in content.splitlines():
        if line.startswith("exit_code="):
            exit_code_line = line
            break

    if exit_code_line:
        return f"{exit_code_line} (输出已省略，共 {len(content)} 字符)"
    return f"{content[:VERIFY_COMPRESS_MAX_CHARS]}... (已省略)"


def _estimate_token_usage(messages: list, response: AIMessage) -> int:
    """估算本轮调用的总 token 用量。

    优先使用 API 返回的精确值（OpenAI 官方 API 支持），
    取不到时基于字符数粗估（适用于所有 OpenAI 兼容 API）。
    """
    exact = _try_extract_exact_usage(response)
    if exact > 0:
        return exact

    from code_agent.context import RoughTokenEstimator, _message_token_cost
    estimator = RoughTokenEstimator()
    input_tokens = sum(_message_token_cost(m, estimator) for m in messages)
    output_tokens = estimator.estimate(str(response.content) or "")
    for tc in getattr(response, "tool_calls", []):
        output_tokens += estimator.estimate(str(tc.get("args", "")))
    return input_tokens + output_tokens


def _try_extract_exact_usage(response: AIMessage) -> int:
    """尝试从 API 响应中提取精确 token 用量，失败返回 0。"""
    usage_metadata = getattr(response, "usage_metadata", None)
    if isinstance(usage_metadata, dict) and usage_metadata:
        total = usage_metadata.get("total_tokens", 0)
        if total:
            return int(total)
        input_t = usage_metadata.get("input_tokens", 0)
        output_t = usage_metadata.get("output_tokens", 0)
        if input_t or output_t:
            return int(input_t) + int(output_t)

    metadata = getattr(response, "response_metadata", {})
    if not metadata:
        return 0

    for key in ("token_usage", "usage"):
        usage_data = metadata.get(key, {})
        if not isinstance(usage_data, dict) or not usage_data:
            continue
        total = usage_data.get("total_tokens", 0)
        if total:
            return int(total)
        prompt = usage_data.get("prompt_tokens", 0) or usage_data.get("input_tokens", 0)
        completion = usage_data.get("completion_tokens", 0) or usage_data.get("output_tokens", 0)
        if prompt or completion:
            return int(prompt) + int(completion)

    return 0


def _tool_calls_need_confirmation(tool_calls: list[dict]) -> bool:
    """检查工具调用列表中是否有需要用户确认的操作。"""
    for tool_call in tool_calls:
        name = tool_call.get("name", "")
        tool_call_id = tool_call.get("id", "")
        if name in CONFIRM_TOOL_NAMES and not str(tool_call_id).startswith("auto_verify_"):
            return True
    return False


def _tool_call_signature(tool_call: dict) -> str:
    """生成工具调用的唯一签名，用于死循环检测。"""
    name = tool_call.get("name", "")
    args = tool_call.get("args", {})
    sorted_args = sorted(args.items())
    return f"{name}:{sorted_args}"


def detect_repeated_calls(messages: list[AnyMessage], max_repeats: int = MAX_REPEATED_CALLS) -> str | None:
    """检测消息历史中是否存在连续重复的工具调用，返回描述或 None。"""
    recent_signatures: list[str] = []
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            break
        tool_calls = getattr(message, "tool_calls", [])
        if not tool_calls:
            break
        for tc in tool_calls:
            tc_id = tc.get("id", "")
            if str(tc_id).startswith("auto_verify_"):
                continue
            recent_signatures.append(_tool_call_signature(tc))

    if not recent_signatures:
        return None

    recent_signatures.reverse()
    last_sig = recent_signatures[-1]
    consecutive = 0
    for sig in reversed(recent_signatures):
        if sig == last_sig:
            consecutive += 1
        else:
            break

    if consecutive >= max_repeats:
        name = last_sig.split(":")[0]
        return f"检测到工具 {name} 连续调用 {consecutive} 次，可能陷入死循环"
    return None


def _deduplicate_paths(paths: list[str]) -> list[str]:
    """按原始顺序去重路径，避免重复验证同一个文件。"""
    unique_paths: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        unique_paths.append(path)
    return unique_paths


def extract_edited_paths(tool_calls: list[dict]) -> list[str]:
    """从本轮工具调用中提取被编辑过的文件路径。"""
    edited_paths: list[str] = []
    for tool_call in tool_calls:
        name = tool_call.get("name")
        if name not in EDIT_TOOL_NAMES:
            continue
        args = tool_call.get("args", {})
        if name == "batch_edit":
            for edit in args.get("edits", []):
                path = edit.get("path")
                if isinstance(path, str) and path.strip():
                    edited_paths.append(path.strip())
        else:
            path = args.get("path")
            if isinstance(path, str) and path.strip():
                edited_paths.append(path.strip())
    return _deduplicate_paths(edited_paths)


def find_latest_tool_call_message(messages: list[AnyMessage]) -> AIMessage | None:
    """找到最近一次发起工具调用的 AIMessage。"""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
            return message
    return None


def _show_edit_diffs(edited_paths: list[str], workspace_root: Path | None) -> None:
    """通过 git diff 展示文件修改的差异，对未跟踪文件回退到全文 diff。"""
    if workspace_root is None:
        return
    import subprocess
    for path in edited_paths:
        try:
            result = subprocess.run(
                ["git", "diff", "--", path],
                capture_output=True,
                text=True,
                cwd=workspace_root,
                timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                print(f"\n[diff] {path}")
                print_colored_diff(result.stdout.strip())
                continue

            file_path = workspace_root / path
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                diff_text = generate_diff(path, "", content)
                if diff_text:
                    print(f"\n[diff] {path} (新文件/未跟踪)")
                    print_colored_diff(diff_text)
        except Exception:
            pass


def _build_command_verification_call(pending_paths: list[str], tools: list) -> dict | None:
    """为本地 Python 文件生成命令级验证调用。"""
    tool_map = {tool.name: tool for tool in tools}
    if "run_command" not in tool_map:
        return None

    python_paths = [path for path in pending_paths if path.endswith(".py")]
    if not python_paths:
        return None

    quoted_paths = " ".join(shlex.quote(path) for path in python_paths)
    return {
        "name": "run_command",
        "args": {"command": f"python -m py_compile {quoted_paths}"},
        "id": "auto_verify_command",
        "type": "tool_call",
    }


def build_verification_tool_calls(pending_paths: list[str], tools: list) -> list[dict]:
    """根据待验证文件构造自动验证工具调用，包含回读和命令验证。"""
    tool_map = {tool.name: tool for tool in tools}
    read_tool_name = None
    for candidate_name in READ_TOOL_CANDIDATES:
        if candidate_name in tool_map:
            read_tool_name = candidate_name
            break

    verification_tool_calls: list[dict] = []
    if read_tool_name is not None:
        for index, path in enumerate(pending_paths):
            verification_tool_calls.append(
                {
                    "name": read_tool_name,
                    "args": {"path": path},
                    "id": f"auto_verify_read_{index}",
                    "type": "tool_call",
                }
            )

    command_call = _build_command_verification_call(pending_paths, tools)
    if command_call is not None:
        verification_tool_calls.append(command_call)

    return verification_tool_calls


def _append_auto_lint_test_calls(
    verification_tool_calls: list[dict],
    pending_paths: list[str],
    tools: list,
) -> list[dict]:
    """在验证调用后追加自动 lint 和 test 调用。"""
    tool_map = {tool.name: tool for tool in tools}
    result = list(verification_tool_calls)

    if "lint" in tool_map and pending_paths:
        result.append(
            {
                "name": "lint",
                "args": {"paths": pending_paths},
                "id": "auto_verify_lint",
                "type": "tool_call",
            }
        )

    if "run_tests" in tool_map:
        from code_agent.test_runner import find_related_tests
        related = find_related_tests(pending_paths, Path.cwd())
        result.append(
            {
                "name": "run_tests",
                "args": {"paths": related} if related else {},
                "id": "auto_verify_test",
                "type": "tool_call",
            }
        )

    return result


def should_continue(state: AgentState) -> Literal["confirm_node", "verify_node", END]:
    """根据最后一条模型消息、步数限制和死循环检测判断下一步流转。"""
    step_count = state.get("step_count", 0)
    if step_count >= MAX_STEPS:
        logger.warning("should_continue: 已达最大步数 %d，终止", step_count)
        return END

    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        loop_warning = detect_repeated_calls(state["messages"])
        if loop_warning is not None:
            logger.warning("should_continue: %s，终止", loop_warning)
            return END
        return "confirm_node"
    if state.get("pending_verification"):
        logger.debug("should_continue: 进入验证节点")
        return "verify_node"
    return END


def should_continue_after_confirm(state: AgentState) -> Literal["snapshot_node", "llm_call"]:
    """确认节点后，根据是否还有待执行的工具调用决定下一步。"""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "snapshot_node"
    return "llm_call"


def should_continue_after_verify(state: AgentState) -> Literal["tool_node", "llm_call"]:
    """根据验证节点产物判断是执行自动验证工具还是直接回到模型。"""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tool_node"
    return "llm_call"


def build_confirm_node(
    confirm_mode: str = "task",
    skill: "Skill | None" = None,
    on_mode_change: Callable[[str], None] | None = None,
):
    """构造确认节点，根据 confirm_mode 决定确认策略。

    confirm_mode:
      - "never": 所有工具调用直接放行，不询问用户
      - "auto":  写文件类自动放行，仅危险命令需确认
      - "file":  文件编辑和危险命令需确认，安全命令自动放行
      - "task":  每轮对话首次写操作确认，确认后本轮自动放行（默认）

    当 skill.readonly 为 True 时，自动拒绝所有写操作（不受 mode 影响）。

    on_mode_change: 当用户在确认提示中切换模式时回调，用于同步外部状态。
    """

    from code_agent.safety import check_for_confirmation

    _current_mode = confirm_mode

    def _empty_result(step_count: int, state: AgentState) -> AgentState:
        return {
            "messages": [],
            "llm_calls": 0,
            "token_usage": 0,
            "step_count": step_count,
            "pending_verification": False,
            "pending_verification_paths": [],
            "todo_list": state.get("todo_list", []),
            "plan": state.get("plan", []),
            "current_step": state.get("current_step", 0),
            "file_snapshots": state.get("file_snapshots", {}),
        }

    def confirm_node(state: AgentState) -> AgentState:
        nonlocal _current_mode
        last_message = state["messages"][-1]
        step_count = state.get("step_count", 0)

        if not isinstance(last_message, AIMessage):
            return _empty_result(step_count, state)

        tool_calls = getattr(last_message, "tool_calls", None)
        if not tool_calls:
            return _empty_result(step_count, state)

        # --- readonly skill: reject all writes ---
        if skill is not None and skill.readonly:
            denied: list[str] = []
            rejection_messages: list[AnyMessage] = []
            for tc in tool_calls:
                tc_name = tc.get("name", "")
                tc_id = tc.get("id", "")
                if tc_name in CONFIRM_TOOL_NAMES and not str(tc_id).startswith("auto_verify_"):
                    denied.append(tc_name)
                    rejection_messages.append(
                        ToolMessage(
                            content=f"当前 skill ({skill.name}) 为只读模式，禁止执行: {tc_name}",
                            tool_call_id=tc_id,
                            name=tc_name,
                        )
                    )
            if denied:
                logger.info("confirm_node: readonly skill 拒绝操作 %s", denied)
                rejection_messages.append(
                    AIMessage(
                        content=f"当前 skill 为只读模式，以下操作被禁止: {', '.join(denied)}。"
                        "请仅使用只读工具完成任务。"
                    )
                )
                return {
                    "messages": rejection_messages,
                    "llm_calls": 0,
                    "token_usage": 0,
                    "step_count": step_count,
                    "pending_verification": False,
                    "pending_verification_paths": [],
                    "todo_list": state.get("todo_list", []),
                }
            return _empty_result(step_count, state)

        # --- filter: which tools need confirmation based on mode ---
        confirm_targets: list[dict] = []
        for tc in tool_calls:
            tc_name = tc.get("name", "")
            tc_id = tc.get("id", "")
            if str(tc_id).startswith("auto_verify_"):
                continue

            if _current_mode == "never":
                continue

            if _current_mode == "auto":
                if tc_name in EDIT_TOOL_NAMES:
                    continue
                if tc_name == "run_command":
                    command = tc.get("args", {}).get("command", "")
                    if check_for_confirmation(command) is not None:
                        confirm_targets.append(tc)
                continue

            if _current_mode == "file":
                if tc_name in EDIT_TOOL_NAMES:
                    confirm_targets.append(tc)
                elif tc_name == "run_command":
                    command = tc.get("args", {}).get("command", "")
                    if check_for_confirmation(command) is not None:
                        confirm_targets.append(tc)
                continue

            if _current_mode == "task":
                if state.get("confirm_approved", False):
                    continue
                if tc_name in CONFIRM_TOOL_NAMES:
                    confirm_targets.append(tc)
                continue

        if not confirm_targets:
            return _empty_result(step_count, state)

        # --- interactive confirmation ---
        lines: list[str] = ["\n--- 待确认操作 ---"]
        for tc in confirm_targets:
            name = tc.get("name", "")
            args = tc.get("args", {})
            detail = json.dumps(args, ensure_ascii=False, indent=4)
            lines.append(f"  [{name}] {detail}")
            if name == "run_command":
                command = args.get("command", "")
                warning = check_for_confirmation(command)
                if warning is not None:
                    lines.append(f"    [!] 安全警告: {warning}")
        lines.append("--------------------")
        lines.append(f"当前审批模式: {_current_mode}")
        lines.append("操作: [y] 确认 / [n] 拒绝 / [never|auto|file|task] 切换模式")
        print("\n".join(lines))

        if not sys.stdin.isatty():
            print("[非交互模式，自动放行]")
            result: AgentState = _empty_result(step_count, state)
            if _current_mode == "task":
                result["confirm_approved"] = True
            return result

        while True:
            try:
                choice = input("确认执行以上操作? ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("已取消操作。")
                choice = "n"

            if choice in {"y", "yes"}:
                result = _empty_result(step_count, state)
                if _current_mode == "task":
                    result["confirm_approved"] = True
                return result

            if choice in {"n", "no"}:
                break

            if choice in VALID_APPROVAL_MODES:
                _current_mode = choice
                if on_mode_change is not None:
                    on_mode_change(choice)
                print(f"审批模式已切换为: {_current_mode}")
                if _current_mode == "never":
                    return _empty_result(step_count, state)
                confirm_targets.clear()
                for tc in tool_calls:
                    tc_name = tc.get("name", "")
                    tc_id = tc.get("id", "")
                    if str(tc_id).startswith("auto_verify_"):
                        continue
                    if _current_mode == "auto":
                        if tc_name in EDIT_TOOL_NAMES:
                            continue
                        if tc_name == "run_command":
                            command = tc.get("args", {}).get("command", "")
                            if check_for_confirmation(command) is not None:
                                confirm_targets.append(tc)
                    elif _current_mode == "file":
                        if tc_name in EDIT_TOOL_NAMES:
                            confirm_targets.append(tc)
                        elif tc_name == "run_command":
                            command = tc.get("args", {}).get("command", "")
                            if check_for_confirmation(command) is not None:
                                confirm_targets.append(tc)
                    elif _current_mode == "task":
                        if tc_name in CONFIRM_TOOL_NAMES:
                            confirm_targets.append(tc)
                if not confirm_targets:
                    result = _empty_result(step_count, state)
                    if _current_mode == "task":
                        result["confirm_approved"] = True
                    return result
                lines = ["\n--- 待确认操作 ---"]
                for tc in confirm_targets:
                    name = tc.get("name", "")
                    args = tc.get("args", {})
                    detail = json.dumps(args, ensure_ascii=False, indent=4)
                    lines.append(f"  [{name}] {detail}")
                    if name == "run_command":
                        command = args.get("command", "")
                        warning = check_for_confirmation(command)
                        if warning is not None:
                            lines.append(f"    [!] 安全警告: {warning}")
                lines.append("--------------------")
                lines.append(f"当前审批模式: {_current_mode}")
                lines.append("操作: [y] 确认 / [n] 拒绝 / [never|auto|file|task] 切换模式")
                print("\n".join(lines))
                continue

            print("请输入 y/n 或模式名 (never/auto/file/task)")

        # --- rejection ---
        denied_names: list[str] = []
        rejection_messages: list[AnyMessage] = []
        for tc in confirm_targets:
            tc_name = tc.get("name", "")
            tc_id = tc.get("id", "")
            denied_names.append(tc_name)
            rejection_messages.append(
                ToolMessage(
                    content=f"操作被用户拒绝: {tc_name}",
                    tool_call_id=tc_id,
                    name=tc_name,
                )
            )

        logger.info("confirm_node: 用户拒绝操作 %s", denied_names)
        rejection_messages.append(
            AIMessage(
                content=f"用户拒绝了以下操作: {', '.join(denied_names)}。"
                "请调整方案后重试。"
            )
        )

        return {
            "messages": rejection_messages,
            "llm_calls": 0,
            "token_usage": 0,
            "step_count": step_count,
            "pending_verification": False,
            "pending_verification_paths": [],
            "todo_list": state.get("todo_list", []),
        }

    return confirm_node


READ_ONLY_TOOL_NAMES = {
    "list_files", "read_file", "search_text", "search_files",
    "git_status", "git_diff", "git_log",
    "run_tests", "lint", "typecheck",
}

WRITE_TOOL_NAMES = {
    "write_file", "replace_in_file", "edit_file", "batch_edit",
    "run_command", "git_commit",
}

CACHE_MAX_SIZE = 64


class ToolCache:
    """LRU 风格的工具结果缓存，避免同一轮对话中重复 I/O。"""

    def __init__(self, max_size: int = CACHE_MAX_SIZE) -> None:
        self._cache: dict[str, str] = {}
        self._max_size = max_size
        self._access_order: list[str] = []

    def _make_key(self, tool_name: str, args: dict) -> str:
        sorted_items = tuple(sorted(args.items()))
        return f"{tool_name}:{sorted_items}"

    def get(self, tool_name: str, args: dict) -> str | None:
        key = self._make_key(tool_name, args)
        if key in self._cache:
            self._access_order.remove(key)
            self._access_order.append(key)
            return self._cache[key]
        return None

    def set(self, tool_name: str, args: dict, result: str) -> None:
        key = self._make_key(tool_name, args)
        if key in self._cache:
            self._access_order.remove(key)
        elif len(self._cache) >= self._max_size:
            oldest = self._access_order.pop(0)
            del self._cache[oldest]
        self._cache[key] = result
        self._access_order.append(key)

    def invalidate_for_path(self, path: str) -> None:
        to_remove = [k for k in self._cache if path in k]
        for k in to_remove:
            del self._cache[k]
            self._access_order.remove(k)


def _create_parallel_tool_node(
    tools: list,
    cache: ToolCache | None = None,
) -> Callable:
    """创建并行工具执行节点，替代 LangGraph 的 ToolNode。

    所有工具调用通过 asyncio.gather 并发执行。
    只读工具结果会被缓存，写操作会使相关路径的缓存失效。
    """
    tool_map: dict[str, object] = {}
    for t in tools:
        name = getattr(t, "name", None)
        if name:
            tool_map[name] = t

    async def _execute_one(tc: dict) -> AnyMessage:
        tc_name = tc.get("name", "")
        tc_args = tc.get("args", {})
        tc_id = tc.get("id", "")

        if tc_name not in tool_map:
            return ToolMessage(
                content=f"未知工具: {tc_name}",
                tool_call_id=tc_id,
                name=tc_name,
            )

        if cache is not None and tc_name in READ_ONLY_TOOL_NAMES:
            cached = cache.get(tc_name, tc_args)
            if cached is not None:
                return ToolMessage(
                    content=cached,
                    tool_call_id=tc_id,
                    name=tc_name,
                )

        tool = tool_map[tc_name]
        try:
            if hasattr(tool, "ainvoke"):
                result = await tool.ainvoke(tc_args)
            elif hasattr(tool, "invoke"):
                result = tool.invoke(tc_args)
            else:
                result = tool(**tc_args)
        except Exception as exc:
            return ToolMessage(
                content=f"工具执行失败: {exc}",
                tool_call_id=tc_id,
                name=tc_name,
            )

        result_str = str(result)

        if cache is not None and tc_name in READ_ONLY_TOOL_NAMES:
            cache.set(tc_name, tc_args, result_str)

        if cache is not None and tc_name in WRITE_TOOL_NAMES:
            path = tc_args.get("path", "")
            if path:
                cache.invalidate_for_path(path)

        return ToolMessage(
            content=result_str,
            tool_call_id=tc_id,
            name=tc_name,
        )

    async def parallel_tool_node(state: AgentState) -> AgentState:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            return _empty_tool_result(state)

        tool_calls = getattr(last_message, "tool_calls", [])
        if not tool_calls:
            return _empty_tool_result(state)

        results = await asyncio.gather(*[_execute_one(tc) for tc in tool_calls])

        return {
            "messages": list(results),
            "llm_calls": 0,
            "token_usage": 0,
            "step_count": state.get("step_count", 0),
            "pending_verification": state.get("pending_verification", False),
            "pending_verification_paths": state.get("pending_verification_paths", []),
            "todo_list": state.get("todo_list", []),
            "plan": state.get("plan", []),
            "current_step": state.get("current_step", 0),
            "file_snapshots": state.get("file_snapshots", {}),
        }

    return parallel_tool_node


def _empty_tool_result(state: AgentState) -> AgentState:
    return {
        "messages": [],
        "llm_calls": 0,
        "token_usage": 0,
        "step_count": state.get("step_count", 0),
        "pending_verification": state.get("pending_verification", False),
        "pending_verification_paths": state.get("pending_verification_paths", []),
        "todo_list": state.get("todo_list", []),
        "plan": state.get("plan", []),
        "current_step": state.get("current_step", 0),
        "file_snapshots": state.get("file_snapshots", {}),
    }


def build_graph(
    model: SupportsInvoke,
    tools: list,
    system_prompt: str,
    on_llm_token: Callable[[str], None] | None = None,
    confirm_mode: str = "task",
    skill: "Skill | None" = None,
    max_context_tokens: int = 97_280,
    workspace_root: Path | None = None,
    todo_store: TodoStore | None = None,
    on_archive: Callable[[list[AnyMessage], str], None] | None = None,
    on_mode_change: Callable[[str], None] | None = None,
):
    """组装一个用于读写代码和执行命令的最小 LangGraph 工作流。"""
    model_with_tools = model.bind_tools(tools)
    tool_cache = ToolCache()
    tool_node = _create_parallel_tool_node(tools, cache=tool_cache)
    confirm_node_fn = build_confirm_node(confirm_mode=confirm_mode, skill=skill, on_mode_change=on_mode_change)

    async def llm_call_node(state: AgentState) -> AgentState:
        """封装异步模型节点，供 LangGraph 正确调度。"""
        step_count = state.get("step_count", 0)
        logger.debug("llm_call_node: step=%d", step_count)

        if step_count >= MAX_STEPS:
            logger.warning("llm_call_node: 已达最大步数 %d，终止", step_count)
            return {
                "messages": [AIMessage(content=f"已达到最大步数限制 ({MAX_STEPS})，自动终止执行。")],
                "llm_calls": 0,
                "token_usage": 0,
                "step_count": step_count,
                "todo_list": state.get("todo_list", []),
                "plan": state.get("plan", []),
                "current_step": state.get("current_step", 0),
            }

        loop_warning = detect_repeated_calls(state["messages"])
        if loop_warning is not None:
            logger.warning("llm_call_node: %s，终止", loop_warning)
            return {
                "messages": [AIMessage(content=f"{loop_warning}，自动终止执行。请检查工具参数或换一种方式完成任务。")],
                "llm_calls": 0,
                "token_usage": 0,
                "step_count": step_count,
                "todo_list": state.get("todo_list", []),
                "plan": state.get("plan", []),
                "current_step": state.get("current_step", 0),
            }

        try:
            result = await call_model(
                state,
                model_with_tools,
                system_prompt,
                on_llm_token=on_llm_token,
                max_context_tokens=max_context_tokens,
                compact_model=model,
                workspace_root=workspace_root,
                todo_store=todo_store,
                active_skill_name=skill.name if skill else None,
                on_archive=on_archive,
            )
        except Exception as exc:
            exc_info = f"{type(exc).__name__}: {exc}" if str(exc) else f"{type(exc).__name__} (无详细信息)"
            logger.error("llm_call_node: 模型调用失败: %s", exc_info)
            return {
                "messages": [AIMessage(content=f"模型调用失败({exc_info})。请稍后重试。")],
                "llm_calls": 0,
                "token_usage": 0,
                "step_count": step_count,
                "todo_list": state.get("todo_list", []),
                "plan": state.get("plan", []),
                "current_step": state.get("current_step", 0),
            }
        result["step_count"] = step_count + 1
        return result

    def snapshot_node(state: AgentState) -> AgentState:
        """在工具执行前捕获将被编辑文件的旧内容快照。"""
        tool_call_message = find_latest_tool_call_message(state["messages"])
        tool_calls = getattr(tool_call_message, "tool_calls", []) if tool_call_message else []
        edited_paths = extract_edited_paths(tool_calls)
        snapshots = _capture_file_snapshots(edited_paths, workspace_root)
        return {
            "messages": [],
            "llm_calls": 0,
            "token_usage": 0,
            "step_count": state.get("step_count", 0),
            "pending_verification": state.get("pending_verification", False),
            "pending_verification_paths": state.get("pending_verification_paths", []),
            "todo_list": state.get("todo_list", []),
            "plan": state.get("plan", []),
            "current_step": state.get("current_step", 0),
            "file_snapshots": snapshots,
        }

    def post_tool_node(state: AgentState) -> AgentState:
        """在工具执行完成后，记录本轮是否产生了需要验证的文件修改，并压缩验证消息。"""
        tool_call_message = find_latest_tool_call_message(state["messages"])
        tool_calls = getattr(tool_call_message, "tool_calls", []) if tool_call_message else []
        edited_paths = extract_edited_paths(tool_calls)
        if edited_paths:
            logger.info("post_tool_node: 检测到文件修改 %s，标记待验证", edited_paths)
            _show_edit_diffs_with_snapshots(edited_paths, workspace_root, state.get("file_snapshots", {}))

        compressed_messages = _ingest_tool_messages(state["messages"], workspace_root)

        diff_messages: list[AnyMessage] = []
        for orig, new in zip(state["messages"], compressed_messages):
            if orig is not new:
                diff_messages.append(new)

        current_todos = state.get("todo_list", [])
        if todo_store is not None:
            store_todos = todo_store.get()
            if store_todos:
                current_todos = store_todos

        current_plan, current_step = _extract_plan_from_tool_calls(
            tool_calls,
            state.get("plan", []),
            state.get("current_step", 0),
        )

        update: AgentState = {
            "llm_calls": 0,
            "token_usage": 0,
            "step_count": state.get("step_count", 0),
            "pending_verification": state.get("pending_verification", False),
            "pending_verification_paths": state.get("pending_verification_paths", []),
            "todo_list": current_todos,
            "plan": current_plan,
            "current_step": current_step,
            "messages": diff_messages,
            "file_snapshots": state.get("file_snapshots", {}),
        }
        if edited_paths:
            update["pending_verification"] = True
            update["pending_verification_paths"] = edited_paths
        return update

    def verify_node(state: AgentState) -> AgentState:
        """在编辑完成后自动回读目标文件，形成最小验证闭环。"""
        pending_paths = state.get("pending_verification_paths", [])
        logger.info("verify_node: 验证文件 %s", pending_paths)

        if skill is not None and skill.verify_command:
            tool_map = {tool.name: tool for tool in tools}
            if "run_command" in tool_map:
                quoted_paths = " ".join(shlex.quote(p) for p in pending_paths)
                command = skill.verify_command.format(paths=quoted_paths)
                verification_tool_calls = []
                read_tool_name = None
                for candidate_name in READ_TOOL_CANDIDATES:
                    if candidate_name in tool_map:
                        read_tool_name = candidate_name
                        break
                if read_tool_name is not None:
                    for index, path in enumerate(pending_paths):
                        verification_tool_calls.append(
                            {
                                "name": read_tool_name,
                                "args": {"path": path},
                                "id": f"auto_verify_read_{index}",
                                "type": "tool_call",
                            }
                        )
                verification_tool_calls.append(
                    {
                        "name": "run_command",
                        "args": {"command": command},
                        "id": "auto_verify_command",
                        "type": "tool_call",
                    }
                )
            else:
                verification_tool_calls = build_verification_tool_calls(pending_paths, tools)
        else:
            verification_tool_calls = build_verification_tool_calls(pending_paths, tools)

        verification_tool_calls = _append_auto_lint_test_calls(
            verification_tool_calls, pending_paths, tools
        )

        if verification_tool_calls:
            verification_message: AnyMessage = AIMessage(
                content="系统正在自动验证已修改文件。",
                tool_calls=verification_tool_calls,
            )
        else:
            verification_message = ToolMessage(
                content="自动验证跳过：当前后端没有可用的读文件工具。",
                tool_call_id="auto_verify_skip",
                name="auto_verify",
            )
        return {
            "messages": [verification_message],
            "llm_calls": 0,
            "token_usage": 0,
            "step_count": state.get("step_count", 0),
            "pending_verification": False,
            "pending_verification_paths": [],
            "todo_list": state.get("todo_list", []),
            "plan": state.get("plan", []),
            "current_step": state.get("current_step", 0),
        }

    workflow = StateGraph(AgentState)
    workflow.add_node("llm_call", llm_call_node)
    workflow.add_node("confirm_node", confirm_node_fn)
    workflow.add_node("snapshot_node", snapshot_node)
    workflow.add_node("tool_node", tool_node)
    workflow.add_node("post_tool_node", post_tool_node)
    workflow.add_node("verify_node", verify_node)
    workflow.add_edge(START, "llm_call")
    workflow.add_conditional_edges(
        "llm_call", should_continue, ["confirm_node", "verify_node", END]
    )
    workflow.add_conditional_edges(
        "confirm_node", should_continue_after_confirm, ["snapshot_node", "llm_call"]
    )
    workflow.add_edge("snapshot_node", "tool_node")
    workflow.add_edge("tool_node", "post_tool_node")
    workflow.add_edge("post_tool_node", "llm_call")
    workflow.add_conditional_edges(
        "verify_node", should_continue_after_verify, ["tool_node", "llm_call"]
    )
    return workflow.compile()
