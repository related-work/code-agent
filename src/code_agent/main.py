from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

from code_agent.config import AgentConfig
from code_agent.graph import build_graph, build_system_prompt
from code_agent.logging_config import setup_logging
from code_agent.memory import AgentMemory, make_memory_tools
from code_agent.model import build_chat_model
from code_agent.sandbox import SandboxConfig, format_sandbox_status
from code_agent.session_store import SESSION_ID_PATTERN, SessionStore
from code_agent.skills import BUILTIN_SKILL_METAS, SkillManager, get_skill, get_skill_meta, list_skill_metas, make_skill_tools
from code_agent.tool_provider import build_tool_provider
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from prompt_toolkit import PromptSession

logger = logging.getLogger("code_agent.main")


def build_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器，只保留工程运行需要的最小参数。"""
    parser = argparse.ArgumentParser(description="Code agent bootstrap CLI")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="仅检查配置并打印当前启动信息。",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="工具可访问的工作区根目录，默认为当前目录。",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default="default",
        help="当前要加载和保存的会话标识。默认自动生成新会话ID。",
    )
    parser.add_argument(
        "--skill",
        type=str,
        default=None,
        help="启动时启用的 skill 名称，例如 python-edit 或 repo-review。",
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=None,
        help=".env 配置文件路径，默认依次查找当前目录和 ~/.config/code-agent/.env。",
    )
    return parser


def _format_tool_args(tool_call: dict) -> str:
    """将工具调用参数格式化为便于终端阅读的字符串。"""
    args = tool_call.get("args", {})
    return json.dumps(args, ensure_ascii=False, indent=2)


def _summarize_text(value: Any, max_chars: int = 200) -> str:
    """把工具输出统一转成字符串摘要，避免终端日志过长。"""
    if isinstance(value, str):
        normalized = value.strip()
    else:
        normalized = json.dumps(value, ensure_ascii=False, indent=2).strip()

    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[:max_chars]}..."


def _is_verification_tool_call(tool_call: dict) -> bool:
    """判断当前工具调用是否属于自动验证阶段。"""
    return str(tool_call.get("id", "")).startswith("auto_verify_")


def _is_verification_tool_result(message: AnyMessage) -> bool:
    """判断当前工具结果是否属于自动验证阶段。"""
    tool_call_id = getattr(message, "tool_call_id", "")
    return isinstance(tool_call_id, str) and tool_call_id.startswith("auto_verify_")


def _message_to_events(message: AnyMessage) -> list[dict[str, Any]]:
    """把消息转换为可落盘的工具/验证事件。"""
    events: list[dict[str, Any]] = []
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for tool_call in tool_calls:
            events.append(
                {
                    "kind": "tool_call",
                    "name": tool_call.get("name", ""),
                    "args": tool_call.get("args", {}),
                    "tool_call_id": tool_call.get("id", ""),
                    "verification": _is_verification_tool_call(tool_call),
                }
            )
        return events

    if message.__class__.__name__ == "ToolMessage":
        events.append(
            {
                "kind": "tool_result",
                "name": getattr(message, "name", ""),
                "tool_call_id": getattr(message, "tool_call_id", ""),
                "content_summary": _summarize_text(message.content),
                "verification": _is_verification_tool_result(message),
            }
        )
    return events


def _print_message_trace(message: AnyMessage) -> None:
    """打印单条消息对应的工具调用或工具结果。"""
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for tool_call in tool_calls:
            label = "[自动验证]" if _is_verification_tool_call(tool_call) else "[工具调用]"
            print(f"\n{label}")
            print(f"name: {tool_call.get('name', '')}")
            print(f"args: {_format_tool_args(tool_call)}")
        return

    if message.__class__.__name__ == "ToolMessage":
        label = "[验证结果]" if _is_verification_tool_result(message) else "[工具结果]"
        print(f"\n{label}")
        print(f"name: {getattr(message, 'name', '')}")
        print(f"content: {_summarize_text(message.content)}")


class LLMStreamPrinter:
    """负责在终端中按 token 流式打印模型输出。"""

    def __init__(self) -> None:
        self.started = False

    def write(self, text: str) -> None:
        """打印单段流式文本，并在首次输出时补上前缀。"""
        if not text:
            return
        if not self.started:
            print("\nagent> ", end="", flush=True)
            self.started = True
        print(text, end="", flush=True)

    def finish(self) -> bool:
        """在本轮流式输出结束时补一个换行，并返回本轮是否真的流式输出过。"""
        had_output = self.started
        if self.started:
            print()
            self.started = False
        return had_output


def _read_user_input(session: PromptSession) -> str:
    """统一封装用户输入读取，使用稳定的终端输入组件。"""
    return session.prompt("\n你> ").strip()


def _normalize_skill_name(skill_name: str | None) -> str | None:
    """把输入 skill 名称归一化，并支持 none 关闭 skill。"""
    if skill_name is None:
        return None
    normalized = skill_name.strip()
    if not normalized or normalized.lower() == "none":
        return None
    if get_skill_meta(normalized) is None:
        raise ValueError(f"未知 skill: {normalized}")
    return normalized


def _format_skill_list(active_skill: str | None) -> list[str]:
    """格式化当前可选 skill 列表，显示来源和关键属性。"""
    lines: list[str] = []
    for meta in list_skill_metas():
        suffix = " (current)" if meta.name == active_skill else ""
        source = "builtin" if meta.name in BUILTIN_SKILL_METAS else "external"
        tags: list[str] = [source]
        if meta.readonly:
            tags.append("readonly")
        if meta.verify_command:
            tags.append(f"verify: {meta.verify_command}")
        if meta.tags:
            tags.append(f"tags: {', '.join(meta.tags)}")
        if meta.boundaries:
            tags.append(f"边界: {meta.boundaries}")
        tag_str = ", ".join(tags)
        lines.append(f"  {meta.name}{suffix} [{tag_str}]: {meta.description}")
    if not lines:
        lines.append("  (none)")
    return lines


def _print_session_status(
    session_store: SessionStore,
    history: list[AnyMessage],
    events: list[dict[str, Any]],
    active_skill: str | None,
) -> None:
    """打印当前会话标识、文件路径和已加载的历史数量。"""
    print(f"session_id={session_store.session_id}")
    print(f"session_path={session_store.session_path}")
    print(f"active_skill={active_skill or 'none'}")
    print(f"history_messages={len(history)}")
    print(f"event_count={len(events)}")


def _generate_new_session_id() -> str:
    return datetime.datetime.now().strftime("s-%Y%m%d-%H%M%S")


def _prompt_new_session_id() -> str | None:
    try:
        name = input("新会话名称: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if not name:
        return None
    if not SESSION_ID_PATTERN.fullmatch(name):
        print("无效的会话名称: 只允许字母、数字、点、下划线和短横线")
        return None
    return name


def _format_session_list(sessions: list[dict[str, Any]], current_id: str = "") -> list[str]:
    """格式化会话列表，返回可打印的行。"""
    lines: list[str] = []
    for i, s in enumerate(sessions, 1):
        sid = s["session_id"]
        msg_count = s.get("message_count", 0)
        skill = s.get("active_skill") or ""
        mtime = s.get("mtime", 0)
        time_str = time.strftime("%m-%d %H:%M", time.localtime(mtime)) if mtime else ""
        marker = " *" if sid == current_id else ""
        skill_str = f" [{skill}]" if skill else ""
        first_msg = s.get("first_user_msg", "")
        header = f"  [{i}] {sid}{skill_str}  {msg_count}msgs  {time_str}{marker}"
        lines.append(header)
        if first_msg:
            lines.append(f"      首: {first_msg}")
    return lines


def _pick_session_interactive(
    sessions: list[dict[str, Any]], current_id: str = "", allow_new: bool = False,
) -> str | None:
    """交互式选择会话，返回选中的 session_id 或 None（取消）。

    当 allow_new=True 时，额外显示"新建会话"选项，输入 n 可创建新会话。
    """
    if not sessions and not allow_new:
        print("没有可用的历史会话。")
        return None

    if sessions:
        print("可用会话:")
        for line in _format_session_list(sessions, current_id):
            print(line)
    if allow_new:
        print("  [n] 新建会话")

    hint = "输入编号选择会话"
    if allow_new:
        hint += "，n 新建会话"
    hint += "，直接回车取消。"
    print(hint)

    try:
        choice = input("选择> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None

    if not choice:
        return None

    if allow_new and choice.lower() == "n":
        return _prompt_new_session_id()

    try:
        idx = int(choice)
        if 1 <= idx <= len(sessions):
            return sessions[idx - 1]["session_id"]
        print(f"无效编号: {idx}，范围 1-{len(sessions)}")
        return None
    except ValueError:
        for s in sessions:
            if s["session_id"] == choice:
                return s["session_id"]
        print(f"未找到会话: {choice}")
        return None


def _handle_help_command() -> bool:
    """打印可用命令列表。"""
    print(
        "可用命令:\n"
        "  /help            - 显示此帮助\n"
        "  /exit, /quit     - 退出对话\n"
        "  /reset           - 清空当前会话\n"
        "  /delete-session  - 删除当前会话（文件+归档+缓存）并切换到新会话\n"
        "  /compact         - 压缩上下文（LLM 摘要 + 再水化，保留工作状态）\n"
        "  /session         - 查看当前会话及可用会话列表（可创建新会话）\n"
        "  /session <id>    - 切换到指定会话（支持编号或名称）\n"
        "  /session --list  - 列出所有会话\n"
        "  /session --pick  - 交互式选择会话或创建新会话\n"
        "  /skill           - 查看当前 skill\n"
        "  /skill <name>    - 切换到指定 skill\n"
        "  /skill none      - 关闭当前 skill\n"
        "  /skill --list    - 列出所有 skill\n"
        "  /memory          - 查看当前长期记忆\n"
        "  /memory edit     - 用编辑器打开 memory.md 手动编辑\n"
        "  /memory reset    - 重置长期记忆为默认模板\n"
        "  /archives        - 列出压缩归档\n"
        "  /archive <序号|文件名> - 查看指定归档内容\n"
        "  /never           - 审批模式: 全部放行（极端危险操作仍硬拦截）\n"
        "  /auto            - 审批模式: 写文件自动放行，仅危险命令需确认\n"
        "  /file            - 审批模式: 文件编辑和危险命令需确认\n"
        "  /task            - 审批模式: 每轮首次确认后自动放行（默认）"
    )
    return True


def _handle_memory_command(
    user_text: str,
    memory: "AgentMemory | None" = None,
) -> bool:
    """处理 /memory 命令：查看、编辑、重置长期记忆。"""
    command = user_text.strip()
    if not command.startswith("/memory"):
        return False

    if memory is None:
        print("memory 模块未初始化。")
        return True

    parts = command.split(maxsplit=1)
    if len(parts) == 1:
        content = memory.read()
        if not content:
            print("(暂无长期记忆)")
        else:
            print(f"长期记忆 ({memory.path}):")
            print(content)
        return True

    sub = parts[1].strip()
    if sub == "edit":
        import os
        editor = os.environ.get("EDITOR", "vim")
        os.system(f"{editor} {memory.path}")
        return True

    if sub == "reset":
        try:
            confirm = input("确认重置长期记忆? (y/N): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return True
        if confirm in {"y", "yes"}:
            memory.reset()
            print("长期记忆已重置为默认模板。")
        else:
            print("已取消。")
        return True

    print(f"未知子命令: {sub}。可用: edit, reset")
    return True


def _handle_compact_command(
    user_text: str,
    history: list[AnyMessage],
    session_store: SessionStore,
    active_skill: str | None,
    max_context_tokens: int = 97_280,
    model=None,
    workspace_root: Path | None = None,
    todo_store: "TodoStore | None" = None,
) -> tuple[list[AnyMessage], bool]:
    """处理 /compact 命令，用 LLM 摘要压缩上下文历史。"""
    if user_text.strip() != "/compact":
        return history, False

    from code_agent.context import RoughTokenEstimator, _message_token_cost, compact_messages, trim_messages

    estimator = RoughTokenEstimator()
    before_tokens = sum(_message_token_cost(m, estimator) for m in history)
    before_count = len(history)

    # 压缩前先归档完整历史，避免对话细节永久丢失
    archive_path = session_store.save_archive(
        history,
        session_store.load_events(),
        reason="compact",
    )

    if model is not None:
        try:
            compressed = asyncio.run(compact_messages(history, model, max_tokens=max_context_tokens, force=True, workspace_root=workspace_root, active_skill_name=active_skill, todo_list=todo_store.get() if todo_store else None))
        except Exception as exc:
            logger.warning("compact: LLM 摘要失败 (%s)，降级为简单截断", exc)
            compressed = trim_messages(history, max_tokens=max_context_tokens, force=True)
    else:
        compressed = trim_messages(history, max_tokens=max_context_tokens, force=True)

    after_tokens = sum(_message_token_cost(m, estimator) for m in compressed)
    after_count = len(compressed)

    session_store.save_session(compressed, session_store.load_events()[-200:], active_skill, todo_items=todo_store.get() if todo_store else None)
    logger.info("compact: %d 条消息 → %d 条，%d tokens → %d tokens", before_count, after_count, before_tokens, after_tokens)
    print(f"上下文已压缩: {before_count} 条消息 → {after_count} 条（约 {before_tokens} → {after_tokens} tokens）")
    if archive_path:
        print(f"完整历史已归档到: {archive_path}")
    return compressed, True


def _handle_archive_command(
    user_text: str,
    session_store: SessionStore,
) -> bool:
    """处理归档查看命令：/archives 列出归档，/archive <filename> 查看详情。"""
    command = user_text.strip()

    if command == "/archives":
        archives = session_store.list_archives()
        if not archives:
            print("(暂无归档)")
            return True

        print(f"{'#':>3}  {'时间':<20}  {'原因':<12}  {'消息数':>6}  {'文件名'}")
        print("-" * 72)
        for i, entry in enumerate(archives, 1):
            ts_str = _format_timestamp(entry["archived_at"])
            print(
                f"{i:>3}  {ts_str:<20}  {entry['reason']:<12}  "
                f"{entry['message_count']:>6}  {entry['filename']}"
            )
        return True

    if command.startswith("/archive "):
        parts = command.split(maxsplit=1)
        if len(parts) < 2:
            print("用法: /archive <filename>  或  /archive <序号>")
            return True

        arg = parts[1].strip()
        filename = arg

        # 支持按序号引用
        try:
            index = int(arg)
            archives = session_store.list_archives()
            if 1 <= index <= len(archives):
                filename = archives[index - 1]["filename"]
            else:
                print(f"序号超出范围 (1-{len(archives)})")
                return True
        except ValueError:
            pass

        try:
            messages, events = session_store.load_archive(filename)
        except FileNotFoundError:
            print(f"归档文件不存在: {filename}")
            return True

        print(f"归档: {filename}")
        print(f"消息数: {len(messages)}, 事件数: {len(events)}")
        print("-" * 60)
        for i, msg in enumerate(messages):
            role = msg.__class__.__name__
            content = str(getattr(msg, "content", ""))
            if len(content) > 500:
                content = content[:500] + f"... ({len(content)} chars total)"
            print(f"[{i}] [{role}] {content}")
        return True

    return False


def _format_timestamp(ts: int | float) -> str:
    """将 Unix 时间戳格式化为可读字符串。"""
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _handle_reset_command(
    user_text: str,
    session_store: SessionStore,
    active_skill: str | None,
    todo_store: "TodoStore | None" = None,
) -> tuple[list[AnyMessage], list[dict[str, Any]], bool]:
    """处理当前会话清空命令，并返回清空后的历史。"""
    if user_text.strip() != "/reset":
        return [], [], False

    session_store.reset_history()
    if todo_store is not None:
        todo_store.set([])
    history: list[AnyMessage] = []
    events: list[dict[str, Any]] = []
    logger.info("会话已清空: %s", session_store.session_id)
    print(f"已清空当前会话: {session_store.session_id}")
    _print_session_status(session_store, history, events, active_skill)
    return history, events, True


def _handle_delete_session_command(
    user_text: str,
    session_store: SessionStore,
    active_skill: str | None,
    todo_store: "TodoStore | None" = None,
) -> tuple[SessionStore, list[AnyMessage], list[dict[str, Any]], str | None, bool]:
    """删除当前会话（文件+归档+缓存），并切换到新会话。"""
    if user_text.strip() != "/delete-session":
        return session_store, [], [], active_skill, False

    old_id = session_store.session_id
    print(f"即将删除会话: {old_id}")
    print("  将删除: 会话文件、归档目录、工具结果缓存")
    try:
        confirm = input("确认删除? (y/N): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        history = session_store.load_history()
        events = session_store.load_events()
        _print_session_status(session_store, history, events, active_skill)
        return session_store, history, events, active_skill, True
    if confirm not in {"y", "yes"}:
        print("已取消删除。")
        history = session_store.load_history()
        events = session_store.load_events()
        _print_session_status(session_store, history, events, active_skill)
        return session_store, history, events, active_skill, True

    session_store.reset_history()
    if todo_store is not None:
        todo_store.set([])

    new_id = _generate_new_session_id()
    new_session_store = SessionStore(session_store.workspace_root, new_id)
    logger.info("会话已删除: %s, 已切换到新会话: %s", old_id, new_id)
    print(f"已删除会话: {old_id}")
    print(f"已切换到新会话: {new_id}")
    history: list[AnyMessage] = []
    events: list[dict[str, Any]] = []
    _print_session_status(new_session_store, history, events, None)
    return new_session_store, history, events, None, True


def _switch_to_session(
    session_store: SessionStore,
    next_session_id: str,
) -> tuple[SessionStore, list[AnyMessage], list[dict[str, Any]], str | None]:
    next_session_store = SessionStore(session_store.workspace_root, next_session_id)
    history = next_session_store.load_history()
    events = next_session_store.load_events()
    next_active_skill = next_session_store.load_active_skill()
    logger.info("会话切换: %s -> %s", session_store.session_id, next_session_store.session_id)
    print(f"已切换会话到: {next_session_store.session_id}")
    if history:
        print(f"已加载该会话的历史消息：{len(history)} 条。")
    else:
        print("这是一个新会话，当前还没有历史消息。")
    _print_session_status(next_session_store, history, events, next_active_skill)
    return next_session_store, history, events, next_active_skill


def _handle_session_command(
    user_text: str,
    session_store: SessionStore,
    active_skill: str | None,
) -> tuple[SessionStore, list[AnyMessage], list[dict[str, Any]], str | None, bool]:
    """处理会话查看和切换命令，返回最新会话对象与历史。"""
    command = user_text.strip()
    if not command.startswith("/session"):
        return session_store, [], [], active_skill, False

    parts = command.split(maxsplit=1)
    if len(parts) == 1:
        sessions = session_store.list_sessions()
        chosen = _pick_session_interactive(sessions, session_store.session_id, allow_new=True)
        if chosen is not None and chosen != session_store.session_id:
            next_store, history, events, next_skill = _switch_to_session(session_store, chosen)
            return next_store, history, events, next_skill, True
        history = session_store.load_history()
        events = session_store.load_events()
        _print_session_status(session_store, history, events, active_skill)
        return session_store, history, events, active_skill, True

    arg = parts[1].strip()

    if arg == "--list":
        sessions = session_store.list_sessions()
        if sessions:
            print("可用会话:")
            for line in _format_session_list(sessions, session_store.session_id):
                print(line)
        else:
            print("没有可用的历史会话。")
        history = session_store.load_history()
        events = session_store.load_events()
        _print_session_status(session_store, history, events, active_skill)
        return session_store, history, events, active_skill, True

    if arg == "--pick":
        sessions = session_store.list_sessions()
        chosen = _pick_session_interactive(sessions, session_store.session_id, allow_new=True)
        if chosen is None or chosen == session_store.session_id:
            history = session_store.load_history()
            events = session_store.load_events()
            _print_session_status(session_store, history, events, active_skill)
            return session_store, history, events, active_skill, True
        next_store, history, events, next_skill = _switch_to_session(session_store, chosen)
        return next_store, history, events, next_skill, True

    next_session_id = arg
    try:
        idx = int(next_session_id)
        sessions = session_store.list_sessions()
        if 1 <= idx <= len(sessions):
            next_session_id = sessions[idx - 1]["session_id"]
        else:
            print(f"无效编号: {idx}，范围 1-{len(sessions)}")
            history = session_store.load_history()
            events = session_store.load_events()
            _print_session_status(session_store, history, events, active_skill)
            return session_store, history, events, active_skill, True
    except ValueError:
        pass

    existing_ids = {s["session_id"] for s in session_store.list_sessions()}
    if next_session_id not in existing_ids:
        print(f"会话 '{next_session_id}' 不存在，将创建新会话。")

    next_store, history, events, next_skill = _switch_to_session(session_store, next_session_id)
    return next_store, history, events, next_skill, True


def _handle_skill_command(
    user_text: str,
    session_store: SessionStore,
    history: list[AnyMessage],
    events: list[dict[str, Any]],
    skill_manager: SkillManager,
    todo_store: "TodoStore | None" = None,
) -> tuple[bool, bool]:
    """处理 skill 查看/列表/切换。返回 (handled, graph_changed)。"""
    command = user_text.strip()
    if not command.startswith("/skill"):
        return False, False

    parts = command.split(maxsplit=1)
    if len(parts) == 1:
        active = skill_manager.get_active()
        print(f"active_skill={active.name if active else 'none'}")
        for line in _format_skill_list(skill_manager.active):
            print(line)
        return True, False

    target = parts[1].strip()
    if target == "--list":
        active = skill_manager.get_active()
        print(f"active_skill={active.name if active else 'none'}")
        for line in _format_skill_list(skill_manager.active):
            print(line)
        return True, False

    next_skill_name = _normalize_skill_name(target)
    if next_skill_name is None:
        result = skill_manager.deactivate()
    else:
        result = skill_manager.activate(next_skill_name)
        if "不存在" in result:
            raise ValueError(result)

    changed = skill_manager.consume_changed()
    session_store.save_session(history, events, skill_manager.active, todo_items=todo_store.get() if todo_store else None)
    logger.info("skill 切换: -> %s", skill_manager.active)
    print(result)
    print(f"active_skill={skill_manager.active or 'none'}")
    return True, changed


def build_runtime_graph(
    model,
    tools: list,
    tool_backend: str,
    llm_stream_printer: LLMStreamPrinter,
    skill_manager: SkillManager,
    max_context_tokens: int = 97_280,
    confirm_mode: str = "task",
    workspace_root: Path | None = None,
    todo_store=None,
    on_archive: Callable | None = None,
    on_mode_change: Callable[[str], None] | None = None,
    memory=None,
):
    """根据当前工具后端和 skill_manager 构建运行时的 LangGraph。"""
    active_skill = skill_manager.get_active()
    skill_prompt = active_skill.prompt_fragment if active_skill is not None else None
    memory_content = memory.read() if memory is not None else None
    system_prompt = build_system_prompt(
        tool_backend,
        skill_prompt=skill_prompt,
        workspace_root=workspace_root,
        active_skill_name=skill_manager.active,
        memory_content=memory_content,
    )
    return build_graph(
        model,
        tools,
        system_prompt,
        on_llm_token=llm_stream_printer.write,
        confirm_mode=confirm_mode,
        skill=active_skill,
        max_context_tokens=max_context_tokens,
        workspace_root=workspace_root,
        todo_store=todo_store,
        on_archive=on_archive,
        on_mode_change=on_mode_change,
    )


async def _run_agent_turn_async(
    graph,
    history: list[AnyMessage],
    user_text: str,
    session_store: SessionStore | None = None,
    active_skill: str | None = None,
    todo_store: "TodoStore | None" = None,
) -> tuple[list[AnyMessage], AIMessage, int, int, list[dict[str, Any]]]:
    """以节点级流式更新执行一轮 agent，并实时打印工具事件。"""
    next_history = [*history, HumanMessage(content=user_text)]
    llm_calls = 0
    token_usage = 0
    final_message: AIMessage | None = None
    turn_events: list[dict[str, Any]] = []
    logger.info("agent 轮次开始: user_text=%s", user_text[:100])

    async for update in graph.astream(
        {
            "messages": [*history, HumanMessage(content=user_text)],
            "llm_calls": 0,
            "token_usage": 0,
            "step_count": 0,
            "pending_verification": False,
            "pending_verification_paths": [],
            "todo_list": [],
            "confirm_approved": False,
            "plan": [],
            "current_step": 0,
            "file_snapshots": {},
        },
        stream_mode="updates",
    ):
        if not isinstance(update, dict):
            continue

        for node_output in update.values():
            messages = node_output.get("messages", [])
            new_llm_calls = node_output.get("llm_calls", 0)
            llm_calls += new_llm_calls
            token_usage += node_output.get("token_usage", 0)

            for message in messages:
                if isinstance(message, RemoveMessage):
                    remove_id = message.id
                    next_history = [
                        m for m in next_history
                        if getattr(m, "id", None) != remove_id
                    ]
                    continue
                msg_id = getattr(message, "id", None)
                if msg_id is not None:
                    replaced = False
                    for i, existing in enumerate(next_history):
                        if getattr(existing, "id", None) == msg_id:
                            next_history[i] = message
                            replaced = True
                            break
                    if replaced:
                        continue
                next_history.append(message)
                _print_message_trace(message)
                turn_events.extend(_message_to_events(message))
                if isinstance(message, AIMessage):
                    final_message = message

            if new_llm_calls > 0 and session_store is not None:
                try:
                    todo_items = todo_store.get() if todo_store is not None else None
                    session_store.save_session(next_history, turn_events, active_skill, todo_items=todo_items)
                except Exception as exc:
                    logger.warning("增量落盘失败: %s", exc)

    if final_message is None:
        raise RuntimeError("本轮执行未产生最终 AIMessage")

    logger.info("agent 轮次结束: llm_calls=%d, tokens=%d, events=%d", llm_calls, token_usage, len(turn_events))
    return next_history, final_message, llm_calls, token_usage, turn_events


def run_agent_turn(
    graph,
    history: list[AnyMessage],
    user_text: str,
    session_store: SessionStore | None = None,
    active_skill: str | None = None,
    todo_store: "TodoStore | None" = None,
) -> tuple[list[AnyMessage], AIMessage, int, int, list[dict[str, Any]]]:
    """执行一轮 agent，对历史消息追加当前用户输入并返回最新状态。"""
    return asyncio.run(_run_agent_turn_async(graph, history, user_text, session_store=session_store, active_skill=active_skill, todo_store=todo_store))


def _apply_session_switch(
    next_session_store: SessionStore,
    next_history: list[AnyMessage],
    next_events: list[dict[str, Any]],
    next_active_skill: str | None,
    skill_manager: SkillManager,
    graph_builder: Callable[[], Any],
) -> tuple[SessionStore, list[AnyMessage], list[dict[str, Any]], Any]:
    if next_active_skill:
        skill_manager.activate(next_active_skill)
    elif skill_manager.active:
        skill_manager.deactivate()
    skill_manager.consume_changed()
    return next_session_store, next_history, next_events, graph_builder()


def run_chat_loop(
    graph_builder: Callable[[], Any],
    llm_stream_printer: LLMStreamPrinter,
    session_store: SessionStore,
    skill_manager: SkillManager,
    max_context_tokens: int = 97_280,
    model=None,
    workspace_root: Path | None = None,
    todo_store: "TodoStore | None" = None,
    approval_state: dict | None = None,
    memory: "AgentMemory | None" = None,
) -> None:
    """启动交互式对话循环。skill_manager.changed 触发 Graph 重建。"""
    history = session_store.load_history()
    events = session_store.load_events()
    graph = graph_builder()
    session = PromptSession()
    print("进入对话模式，输入 /exit 或 /quit 结束。")
    _print_session_status(session_store, history, events, skill_manager.active)
    if history:
        print(f"已加载历史对话：{len(history)} 条消息。")

    while True:
        try:
            user_text = _read_user_input(session)
        except (EOFError, KeyboardInterrupt):
            break

        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            break
        if user_text.strip() == "/help":
            _handle_help_command()
            continue
        if _handle_memory_command(user_text, memory=memory):
            continue
        if user_text.strip() in {"/never", "/auto", "/file", "/task"}:
            new_mode = user_text.strip()[1:]
            if approval_state is not None:
                approval_state["mode"] = new_mode
            graph = graph_builder()
            _mode_desc = {
                "never": "全部放行（极端危险操作仍硬拦截）",
                "auto": "写文件自动放行，仅危险命令需确认",
                "file": "文件编辑和危险命令需确认",
                "task": "每轮首次确认后自动放行",
            }
            print(f"审批模式已切换为: {new_mode} — {_mode_desc.get(new_mode, '')}")
            continue
        next_history, handled = _handle_compact_command(
            user_text, history, session_store, skill_manager.active,
            max_context_tokens, model,
            workspace_root=workspace_root,
            todo_store=todo_store,
        )
        if handled:
            history = next_history
            continue
        handled = _handle_archive_command(user_text, session_store)
        if handled:
            continue
        next_history, next_events, handled = _handle_reset_command(
            user_text, session_store, skill_manager.active,
            todo_store=todo_store,
        )
        if handled:
            history, events = next_history, next_events
            continue

        try:
            next_session_store, next_history, next_events, next_active_skill, handled = (
                _handle_delete_session_command(
                    user_text, session_store, skill_manager.active,
                    todo_store=todo_store,
                )
            )
        except ValueError as error:
            print(f"会话删除失败: {error}")
            continue
        if handled:
            session_store, history, events, graph = _apply_session_switch(
                next_session_store, next_history, next_events, next_active_skill,
                skill_manager, graph_builder,
            )
            continue

        # --- skill commands ---
        try:
            skill_handled, graph_changed = _handle_skill_command(
                user_text,
                session_store,
                history,
                events,
                skill_manager,
                todo_store=todo_store,
            )
        except ValueError as error:
            print(f"skill 切换失败: {error}")
            continue
        if skill_handled:
            if graph_changed:
                graph = graph_builder()
            continue

        # --- session commands ---
        try:
            next_session_store, next_history, next_events, next_active_skill, handled = (
                _handle_session_command(user_text, session_store, skill_manager.active)
            )
        except ValueError as error:
            print(f"会话切换失败: {error}")
            continue
        if handled:
            session_store, history, events, graph = _apply_session_switch(
                next_session_store, next_history, next_events, next_active_skill,
                skill_manager, graph_builder,
            )
            continue

        history, final_message, llm_calls, token_usage, turn_events = run_agent_turn(
            graph, history, user_text,
            session_store=session_store,
            active_skill=skill_manager.active,
            todo_store=todo_store,
        )
        events = [*events, *turn_events]
        session_store.save_session(history, events, skill_manager.active, todo_items=todo_store.get() if todo_store else None)
        had_stream_output = llm_stream_printer.finish()

        # rebuild graph if agent changed skill via tool call
        if skill_manager.consume_changed():
            graph = graph_builder()
            logger.info("agent 换了 skill: %s, graph 已重建", skill_manager.active)

        if had_stream_output:
            print(f"[完成] llm_calls={llm_calls}, tokens={token_usage}")
        else:
            print(f"\nagent(llm_calls={llm_calls}, tokens={token_usage})> {final_message.content}")

    print("\n对话结束。")
    session_store.save_session(history, events, skill_manager.active, todo_items=todo_store.get() if todo_store else None)


def main() -> None:
    """加载配置、构建状态图，并启动默认交互式对话入口。"""
    parser = build_parser()
    args = parser.parse_args()

    config = AgentConfig.from_env(args.env)

    setup_logging(
        log_to_file=config.log_to_file,
        log_verbose=config.log_verbose,
        workspace_root=args.workspace.resolve(),
    )
    logger.info("code-agent 启动: model=%s, workspace=%s, tool_backend=%s", config.llm_model_id, args.workspace.resolve(), config.tool_backend)

    print("code-agent langgraph bootstrap ready")
    print(f"model={config.llm_model_id}")
    print(f"workspace={args.workspace.resolve()}")
    print(f"tool_backend={config.tool_backend}")
    if config.loaded_from is not None:
        print(f"env_file={config.loaded_from}")
    else:
        print("env_file=(none, using environment variables)")

    sandbox_config = SandboxConfig(
        enabled=config.sandbox_enabled,
        network=config.sandbox_network,
        memory=config.sandbox_memory,
        cpu_quota=config.sandbox_cpu_quota,
        max_procs=config.sandbox_max_procs,
        extra_binds=config.sandbox_extra_binds,
    )
    print(format_sandbox_status(sandbox_config))

    if args.session_id == "default":
        initial_session_id = _generate_new_session_id()
    else:
        initial_session_id = args.session_id

    session_store = SessionStore(args.workspace.resolve(), initial_session_id)

    existing_sessions = session_store.list_sessions()
    if existing_sessions:
        print(f"检测到历史会话。直接回车使用新会话({initial_session_id})，或选择已有会话。")
        chosen = _pick_session_interactive(existing_sessions, current_id=initial_session_id, allow_new=True)
        if chosen is not None and chosen != initial_session_id:
            session_store = SessionStore(args.workspace.resolve(), chosen)

    cli_skill = _normalize_skill_name(args.skill)
    active_skill = cli_skill if cli_skill is not None else session_store.load_active_skill()
    if args.check_config:
        print("graph_nodes=llm_call,tool_node")
        print(f"log_verbose={config.log_verbose}")
        print(f"log_to_file={config.log_to_file}")
        print(f"timeout={config.llm_timeout}")
        print(f"session_id={session_store.session_id}")
        print(f"session_path={session_store.session_path}")
        print(f"active_skill={active_skill or 'none'}")
        print(format_sandbox_status(sandbox_config))
        return

    model = build_chat_model(config)
    from code_agent.tools import TodoPrinter, TodoStore
    todo_printer = TodoPrinter()
    todo_store = TodoStore(on_change=todo_printer.display)

    skill_manager = SkillManager(initial=active_skill)
    if cli_skill is not None:
        session_store.save_session(session_store.load_history(), session_store.load_events(), cli_skill)

    tool_provider = build_tool_provider(config, args.workspace, todo_store=todo_store)
    tools = tool_provider.get_tools()
    tools.extend(make_skill_tools(skill_manager))

    memory = AgentMemory(args.workspace.resolve())
    memory.ensure_exists()
    tools.extend(make_memory_tools(memory))

    llm_stream_printer = LLMStreamPrinter()

    def _on_archive(messages, reason: str):
        session_store.save_archive(messages, session_store.load_events(), reason=reason)

    _approval_state = {"mode": config.approval_mode}

    def _on_mode_change(new_mode: str):
        _approval_state["mode"] = new_mode

    def graph_builder():
        return build_runtime_graph(
            model,
            tools,
            config.tool_backend,
            llm_stream_printer,
            skill_manager,
            max_context_tokens=config.llm_max_context_tokens,
            confirm_mode=_approval_state["mode"],
            workspace_root=args.workspace.resolve(),
            todo_store=todo_store,
            on_archive=_on_archive,
            on_mode_change=_on_mode_change,
            memory=memory,
        )

    # 恢复持久化的 todo 列表
    saved_todos = session_store.load_todo_items()
    if saved_todos:
        todo_store.set(saved_todos)
        logger.info("已恢复 %d 条 todo 项", len(saved_todos))

    print("graph_nodes=llm_call,tool_node")
    print(f"approval_mode={_approval_state['mode']}")
    try:
        run_chat_loop(
            graph_builder, llm_stream_printer, session_store,
            skill_manager, config.llm_max_context_tokens, model,
            workspace_root=args.workspace.resolve(),
            todo_store=todo_store,
            approval_state=_approval_state,
            memory=memory,
        )
    finally:
        llm_stream_printer.finish()


if __name__ == "__main__":
    main()
