from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Protocol

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage

logger = logging.getLogger("code_agent.context")

CHARS_PER_TOKEN_EN = 3.0
CHARS_PER_TOKEN_CJK = 1.2
DEFAULT_MAX_CONTEXT_TOKENS = 97_280
DEFAULT_SAFETY_RATIO = 0.20
COMPACT_KEEP_RECENT = 6
COMPACT_REHYDRATE_MAX_FILES = 5
MICROCOMPACT_KEEP_RECENT = 8
MICROCOMPACT_TOOL_RESULT_THRESHOLD = 1000
MSG_OVERHEAD_TOKENS = 4
MAX_TOOL_ARG_CHARS = 300


def _get_safety_ratio() -> float:
    """从环境变量读取安全比例，默认 0.20。"""
    try:
        value = float(os.environ.get("LLM_CONTEXT_SAFETY_RATIO", str(DEFAULT_SAFETY_RATIO)).strip())
        if 0.05 <= value <= 0.50:
            return value
        logger.warning("LLM_CONTEXT_SAFETY_RATIO=%s 超出范围 [0.05, 0.50]，使用默认值 %s", value, DEFAULT_SAFETY_RATIO)
        return DEFAULT_SAFETY_RATIO
    except (ValueError, TypeError):
        return DEFAULT_SAFETY_RATIO


def _get_max_input_budget(max_tokens: int, safety_ratio: float | None = None) -> int:
    """计算输入 token 预算 = 总窗口 * (1 - safety_ratio)。

    同时以 max_tokens 的 96% 作为硬上限，确保不会因为 safety_ratio 过小
    而导致输入超过模型实际限制。
    """
    if safety_ratio is None:
        safety_ratio = _get_safety_ratio()
    soft_budget = int(max_tokens * (1 - safety_ratio))
    hard_cap = int(max_tokens * 0.96)
    return min(soft_budget, hard_cap)

TOOL_RESULT_CACHE_DIR = Path(".code-agent") / "cache" / "tool-results"

COMPACT_SYSTEM_PROMPT = """\
You are a context compaction assistant. Your task is to summarize the conversation history into a structured working state that allows the AI agent to continue working seamlessly.

You MUST produce a summary with exactly these sections, in this order:

## Technical Context
Development environment, tools, frameworks, and configuration relevant to the work.

## Project Overview
Project goals, features, and scope.

## Files Examined
Every file that was read or modified. For each file, list:
- Path
- Whether it was only read, or also modified
- Key findings or changes made
If many files were read, group them by purpose (e.g. "Config files: Cargo.toml, .env").

## Code Changes
Files that were modified, and what was changed in each. For read-only files, write "Read-only analysis, see Files Examined."

## Debugging & Issues
Problems encountered and how they were resolved. Include exact error messages and the fix applied.

## Current Status
What was just completed and the current state of work. Be specific about which step of the task is done.

## Pending Tasks
Remaining to-do items and their priorities. If a todo list exists (from write_todos tool), you MUST reproduce it verbatim with all item IDs, descriptions, and statuses.

## User Preferences
Coding style, communication preferences, or constraints the user mentioned.

## Key Decisions
Important technical decisions made and the reasoning behind them.

## Next Step
The single most logical next step based on the most recent user intent.

Rules:
- Be specific: mention file paths, function names, error messages — not vague descriptions.
- Preserve intent: the agent must be able to continue without re-asking the user what they want.
- Be concise: each section should be 2-5 sentences unless more detail is truly necessary.
- If a section has no relevant content, write "None." for that section.
- CRITICAL: List EVERY file that was read in the "Files Examined" section. This prevents the agent from re-reading files unnecessarily after compaction.\
"""


COMPACT_SUMMARY_PREFIX = "[上下文压缩摘要"
COMPACT_META_SUMMARY_RATIO = 0.40
COMPACT_MODEL_INPUT_RESERVE = 1000
COMPACT_MAX_TOOL_MSG_CHARS = 2000


def _is_summary_message(msg: AnyMessage) -> bool:
    content = getattr(msg, "content", "")
    return isinstance(msg, SystemMessage) and str(content).startswith(COMPACT_SUMMARY_PREFIX)


def _separate_summaries_and_new(
    messages: list[AnyMessage],
) -> tuple[list[AnyMessage], list[AnyMessage]]:
    existing_summaries: list[AnyMessage] = []
    new_messages: list[AnyMessage] = []

    for msg in messages:
        if _is_summary_message(msg):
            existing_summaries.append(msg)
        else:
            new_messages.append(msg)

    return existing_summaries, new_messages


def _parse_summary_range(content: str) -> tuple[int, int] | None:
    if not content.startswith("[上下文压缩摘要 #"):
        return None
    try:
        end = content.index("]", len("[上下文压缩摘要 #"))
        range_str = content[len("[上下文压缩摘要 #"):end]
        range_str = range_str.replace(" 合并", "").strip()
        if "-" in range_str:
            parts = range_str.split("-")
            return (int(parts[0].strip()), int(parts[1].strip()))
        else:
            n = int(range_str)
            return (n, n)
    except (ValueError, IndexError):
        return None


def _next_summary_number(summaries: list[AnyMessage]) -> int:
    max_num = 0
    for msg in summaries:
        content = str(getattr(msg, "content", ""))
        r = _parse_summary_range(content)
        if r is not None:
            if r[1] > max_num:
                max_num = r[1]
    return max_num + 1


async def _merge_old_summaries(
    summaries: list[AnyMessage],
    model,
    estimator: TokenEstimator,
    todo_list: list[dict] | None = None,
) -> AnyMessage | None:
    if len(summaries) < 2:
        return None

    texts: list[str] = []
    ranges: list[tuple[int, int]] = []
    for msg in summaries:
        content = str(getattr(msg, "content", ""))
        texts.append(content)
        r = _parse_summary_range(content)
        if r:
            ranges.append(r)

    combined = "\n\n---\n\n".join(texts)

    todo_block = ""
    if todo_list:
        todo_lines = ["[当前待办列表 - 必须在 Pending Tasks 部分完整保留]"]
        for item in todo_list:
            todo_lines.append(f"  [{item.get('id', '?')}] {item.get('desc', '')} - {item.get('status', 'pending')}")
        todo_block = "\n\n" + "\n".join(todo_lines)

    merge_prompt = (
        "Merge the following context summaries into a single concise summary. "
        "Preserve all important details: file paths, function names, error messages, "
        "todo items, user preferences, and key decisions. "
        "Use the same structured format with the same sections."
        f"{todo_block}\n\n"
        f"--- SUMMARIES TO MERGE ---\n{combined}\n--- END ---"
    )

    try:
        response = await model.ainvoke([
            SystemMessage(content=COMPACT_SYSTEM_PROMPT),
            HumanMessage(content=merge_prompt),
        ])
        merged_text = str(response.content) if response.content else ""
        if not merged_text.strip():
            return None

        if ranges:
            min_num = min(r[0] for r in ranges)
            max_num = max(r[1] for r in ranges)
            header = f"[上下文压缩摘要 #{min_num}-{max_num} 合并]"
        else:
            header = "[上下文压缩摘要 合并]"

        return SystemMessage(content=f"{header}\n\n{merged_text}")
    except Exception as exc:
        logger.warning("_merge_old_summaries: 合并摘要失败: %s", exc)
        return None


def _split_into_batches(
    messages: list[AnyMessage],
    max_tokens_per_batch: int,
    estimator: TokenEstimator,
) -> list[list[AnyMessage]]:
    """将消息列表按 token 预算分批，每批不超过 max_tokens_per_batch。"""
    if not messages:
        return []

    batches: list[list[AnyMessage]] = []
    current_batch: list[AnyMessage] = []
    current_tokens = 0

    for msg in messages:
        msg_tokens = _message_token_cost(msg, estimator)

        if msg_tokens > max_tokens_per_batch:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
            batches.append([msg])
            continue

        if current_tokens + msg_tokens > max_tokens_per_batch:
            if current_batch:
                batches.append(current_batch)
            current_batch = [msg]
            current_tokens = msg_tokens
        else:
            current_batch.append(msg)
            current_tokens += msg_tokens

    if current_batch:
        batches.append(current_batch)

    return batches if batches else [messages]


async def _summarize_batch(
    batch: list[AnyMessage],
    model,
    batch_index: int,
    total_batches: int,
    max_input_tokens: int,
    estimator: TokenEstimator,
    todo_list: list[dict] | None = None,
) -> str | None:
    """对一批消息生成摘要。单条消息过大时截断其内容再摘要。"""
    prepped: list[AnyMessage] = []
    for msg in batch:
        content = getattr(msg, "content", "")
        if isinstance(msg, ToolMessage) and len(str(content)) > COMPACT_MAX_TOOL_MSG_CHARS:
            content_str = str(content)
            truncated = content_str[:COMPACT_MAX_TOOL_MSG_CHARS]
            msg = ToolMessage(
                content=f"{truncated}\n... [截断，原文 {len(content_str)} 字符]",
                tool_call_id=getattr(msg, "tool_call_id", ""),
                name=getattr(msg, "name", ""),
            )
        prepped.append(msg)

    conversation_text = _format_messages_for_compact(prepped)

    text_tokens = estimator.estimate(conversation_text)
    prompt_overhead = estimator.estimate(COMPACT_SYSTEM_PROMPT) + COMPACT_MODEL_INPUT_RESERVE
    if text_tokens + prompt_overhead > max_input_tokens:
        max_text_chars = int((max_input_tokens - prompt_overhead) * CHARS_PER_TOKEN_EN)
        if max_text_chars <= 0:
            return None
        conversation_text = conversation_text[-max_text_chars:]

    batch_label = f" (batch {batch_index + 1}/{total_batches})" if total_batches > 1 else ""
    todo_block = ""
    if todo_list:
        todo_lines = ["[当前待办列表 - 必须在 Pending Tasks 部分完整保留]"]
        for item in todo_list:
            todo_lines.append(f"  [{item.get('id', '?')}] {item.get('desc', '')} - {item.get('status', 'pending')}")
        todo_block = "\n\n" + "\n".join(todo_lines)
    compact_prompt = (
        f"Please summarize the following conversation history into a structured working state. "
        f"The conversation has {len(batch)} messages that need to be compacted{batch_label}.{todo_block}\n\n"
        f"--- CONVERSATION HISTORY ---\n{conversation_text}\n--- END ---"
    )

    try:
        response = await model.ainvoke([
            SystemMessage(content=COMPACT_SYSTEM_PROMPT),
            HumanMessage(content=compact_prompt),
        ])
        return str(response.content).strip() if response.content else None
    except Exception as exc:
        logger.warning("_summarize_batch: 批次 %d 摘要失败: %s", batch_index + 1, exc)
        return None


async def _merge_batch_summaries(
    summaries: list[str],
    model,
    todo_list: list[dict] | None = None,
) -> str | None:
    """合并多个批次摘要为最终摘要。"""
    if len(summaries) == 1:
        return summaries[0]

    combined = "\n\n---\n\n".join(
        f"## Batch {i + 1} Summary\n\n{s}" for i, s in enumerate(summaries)
    )

    todo_block = ""
    if todo_list:
        todo_lines = ["[当前待办列表 - 必须在 Pending Tasks 部分完整保留]"]
        for item in todo_list:
            todo_lines.append(f"  [{item.get('id', '?')}] {item.get('desc', '')} - {item.get('status', 'pending')}")
        todo_block = "\n\n" + "\n".join(todo_lines)

    merge_prompt = (
        "Merge the following batch summaries into a single concise summary. "
        "Preserve all important details: file paths, function names, error messages, "
        "todo items, user preferences, and key decisions. "
        "Use the same structured format with the same sections. "
        "Eliminate redundancy between batches."
        f"{todo_block}\n\n"
        f"--- BATCH SUMMARIES ---\n{combined}\n--- END ---"
    )

    try:
        response = await model.ainvoke([
            SystemMessage(content=COMPACT_SYSTEM_PROMPT),
            HumanMessage(content=merge_prompt),
        ])
        return str(response.content).strip() if response.content else None
    except Exception as exc:
        logger.warning("_merge_batch_summaries: 合并失败: %s", exc)
        return "\n\n".join(summaries)


def _format_messages_for_compact(messages: list[AnyMessage]) -> str:
    """将消息列表格式化为文本，供 LLM 生成摘要。

    对工具调用参数截断到 MAX_TOOL_ARG_CHARS，对工具结果截断到 500 字符，
    避免大文件内容撑爆压缩模型的上下文。
    """
    parts: list[str] = []
    for msg in messages:
        role = getattr(msg, "type", "unknown")
        content = getattr(msg, "content", "")
        tool_calls = getattr(msg, "tool_calls", None)
        name = getattr(msg, "name", "")

        if role == "system":
            continue

        if tool_calls:
            tc_parts = []
            for tc in tool_calls:
                tc_name = tc.get("name", "")
                tc_args = tc.get("args", {})
                args_json = json.dumps(tc_args, ensure_ascii=False)
                if len(args_json) > MAX_TOOL_ARG_CHARS:
                    args_json = args_json[:MAX_TOOL_ARG_CHARS] + f"... [截断，原文 {len(args_json)} 字符]"
                tc_parts.append(f"  [{tc_name}] {args_json}")
            parts.append(f"[{role}] {content}\n" + "\n".join(tc_parts))
        elif name:
            content_str = str(content)
            if len(content_str) > 500:
                content_str = content_str[:500] + f"... (truncated, {len(content_str)} chars total)"
            parts.append(f"[{role}:{name}] {content_str}")
        else:
            parts.append(f"[{role}] {content}")

    return "\n\n".join(parts)


def _extract_recent_edited_paths(messages: list[AnyMessage], max_paths: int = COMPACT_REHYDRATE_MAX_FILES) -> list[str]:
    """从消息历史中提取最近编辑过的文件路径。"""
    edit_tool_names = {"write_file", "replace_in_file", "edit_file"}
    paths: list[str] = []

    for msg in reversed(messages):
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            continue
        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("args", {})
            if name in edit_tool_names:
                path = args.get("path", args.get("file_path", ""))
                if path and path not in paths:
                    paths.append(path)
                    if len(paths) >= max_paths:
                        return paths
    return paths


def _extract_recent_read_paths(messages: list[AnyMessage], max_paths: int = COMPACT_REHYDRATE_MAX_FILES) -> list[str]:
    """从消息历史中提取最近读取（非编辑）过的文件路径。"""
    read_tool_names = {"read_file", "read_text_file"}
    paths: list[str] = []

    for msg in reversed(messages):
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            continue
        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("args", {})
            if name in read_tool_names:
                path = args.get("path", args.get("file_path", ""))
                if path and path not in paths:
                    paths.append(path)
                    if len(paths) >= max_paths:
                        return paths
    return paths


def _build_rehydration_messages(
    edited_paths: list[str],
    active_skill_name: str | None = None,
    read_paths: list[str] | None = None,
) -> list[AnyMessage]:
    """构建再水化消息：告知 LLM 压缩前的关键上下文，引导无缝恢复。

    包含四部分：
    1. 活跃 skill 恢复提示（如有）
    2. 最近编辑过的文件路径
    3. 最近读取过的文件路径（告知 agent 无需重复读取）
    4. 继续工作的指令

    当没有任何上下文信息时，至少返回一条基础续接消息，
    确保 agent 不会在压缩后完全丢失方向。
    """
    parts: list[str] = [
        "[再水化] 上下文刚被压缩。上方 SystemMessage 中包含完整的压缩摘要，"
        "请先仔细阅读摘要中的 Current Status、Pending Tasks、Files Examined 和 Next Step，"
        "理解当前工作状态后再决定下一步操作。"
    ]

    if active_skill_name:
        parts.append(
            f"压缩前你正在使用 **{active_skill_name}** skill。"
            f"如果需要恢复该 skill 的编辑策略和验证流程，请调用 activate_skill('{active_skill_name}')。"
        )

    if edited_paths:
        paths_str = ", ".join(edited_paths)
        parts.append(
            f"最近编辑过的文件: {paths_str}。"
            "这些修改已生效，除非需要验证，否则不要重新编辑。"
        )

    if read_paths:
        # 过滤掉同时出现在 edited_paths 中的路径，避免重复
        edited_set = set(edited_paths)
        unique_read = [p for p in read_paths if p not in edited_set]
        if unique_read:
            paths_str = ", ".join(unique_read)
            parts.append(
                f"最近读取过的文件: {paths_str}。"
                "这些文件的完整内容已在上方压缩摘要的 Files Examined 节中描述，"
                "请优先使用摘要中的信息。仅在摘要信息确实不足以完成当前步骤时，"
                "才重新读取。不要为了'确认'或'回顾'而重读。"
            )

    if not parts[1:]:  # 只有基础消息，无任何路径/skill 信息
        parts.append(
            "请根据上方的压缩摘要继续工作。如不确定当前状态，"
            "先检查最近编辑过的文件，不要重新询问用户需求。"
        )

    rehydration = SystemMessage(content=" ".join(parts))
    continuation = HumanMessage(
        content="[系统续接] 上下文已压缩。请从摘要中的 Next Step 继续，不要重新开始已完成的工作。"
    )
    return [rehydration, continuation]


def _persist_tool_result(content: str, tool_call_id: str, name: str, workspace_root: Path | None) -> str | None:
    """将工具结果内容持久化到磁盘，返回缓存文件路径。"""
    if workspace_root is None:
        return None

    cache_dir = workspace_root / TOOL_RESULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    safe_id = tool_call_id.replace("/", "_").replace("\\", "_")
    filename = f"{name}_{safe_id}.txt"
    cache_path = cache_dir / filename
    cache_path.write_text(content, encoding="utf-8")

    relative = str(TOOL_RESULT_CACHE_DIR / filename)
    return relative


_CACHE_PATH_PREFIX = "[完整输出缓存: "
_CACHE_PATH_SUFFIX = "]"


def _extract_cache_path_from_content(content: str) -> str | None:
    """从 ingest_tool_result 生成的截断内容中提取已有缓存路径。

    格式: [完整输出缓存: .code-agent/cache/tool-results/xxx.txt]
    """
    start = content.rfind(_CACHE_PATH_PREFIX)
    if start == -1:
        return None
    start += len(_CACHE_PATH_PREFIX)
    end = content.find(_CACHE_PATH_SUFFIX, start)
    if end == -1:
        return None
    return content[start:end]


INGEST_HEAD_LINES = 100
INGEST_TAIL_LINES = 20
INGEST_MAX_CHARS = 50_000
_TRUNCATION_MARKER = "[工具结果已截断]"

# Read 豁免：这些工具的返回结果不持久化到磁盘缓存
# （read_file 读到的内容原文件已有，再缓存一份是冗余，且可能过时误导 agent）
READ_EXEMPT_TOOLS = {"read_file"}


def ingest_tool_result(
    content: str,
    tool_call_id: str,
    name: str,
    workspace_root: Path | None = None,
) -> str:
    """截断大型工具结果，保留头尾。Read 豁免持久化。

    基于规则的截断（非 LLM），在工具结果摄入时执行。
    超过 INGEST_MAX_CHARS 字符时：保留头 INGEST_HEAD_LINES 行 + 尾 INGEST_TAIL_LINES 行。
    非 Read 工具：完整内容持久化到 .code-agent/cache/tool-results/。
    Read 工具：不持久化（原文件在磁盘上，需要时重新读即可）。
    """
    if not content:
        return content

    # 已截断或已缓存的跳过
    if _TRUNCATION_MARKER in content or "[工具结果已缓存]" in content:
        return content

    lines = content.splitlines()
    total_lines = len(lines)
    total_chars = len(content)

    if total_chars <= INGEST_MAX_CHARS:
        return content

    # Read 豁免：不写磁盘缓存
    skip_persist = name in READ_EXEMPT_TOOLS
    cache_path = None if skip_persist else _persist_tool_result(content, tool_call_id, name, workspace_root)

    head_lines = lines[:INGEST_HEAD_LINES]
    tail_lines = lines[-INGEST_TAIL_LINES:] if total_lines > INGEST_HEAD_LINES else []
    omitted_lines = total_lines - len(head_lines) - len(tail_lines)

    parts: list[str] = [
        f"{_TRUNCATION_MARKER} {name} 输出共 {total_lines} 行 / {total_chars} 字符，"
        f"显示前 {len(head_lines)} 行和后 {len(tail_lines)} 行:",
        "",
        "\n".join(head_lines),
    ]
    if omitted_lines > 0:
        parts.append(f"\n... [已省略 {omitted_lines} 行] ...")
    if tail_lines:
        parts.append("")
        parts.append("\n".join(tail_lines))
    if cache_path:
        parts.append(f"\n\n[完整输出缓存: {cache_path}]")

    return "\n".join(parts)


# --- Tool Result Budget（聚合预算）---

MAX_TOOL_RESULTS_PER_TURN_CHARS = 80_000


def apply_aggregate_budget(
    messages: list[AnyMessage],
    workspace_root: Path | None = None,
) -> list[AnyMessage]:
    """对单轮内所有 ToolMessage 施加聚合预算。

    单条 ToolMessage 可能各自都小于 INGEST_MAX_CHARS 阈值从而未被截断，
    但如果一轮内并行调用了大量工具，合计仍然可观。
    聚合预算按大小降序排列，将最大的几条持久化到磁盘，直到总大小低于阈值。

    已截断/已缓存的消息不计入预算（已被 ingest_tool_result 或 microcompact 处理过）。
    """
    # 收集"新鲜"的（未处理过的）ToolMessage
    fresh_indices: list[tuple[int, ToolMessage]] = []
    total_chars = 0
    for i, msg in enumerate(messages):
        if not isinstance(msg, ToolMessage):
            continue
        content = str(msg.content) if msg.content else ""
        if _TRUNCATION_MARKER in content or "[工具结果已缓存]" in content:
            continue
        if len(content) <= 0:
            continue
        fresh_indices.append((i, msg))
        total_chars += len(content)

    if total_chars <= MAX_TOOL_RESULTS_PER_TURN_CHARS:
        return messages

    # 按内容大小降序排列，将最大的持久化
    fresh_indices.sort(key=lambda x: len(str(x[1].content) if x[1].content else ""), reverse=True)

    result = list(messages)
    current_budget = total_chars

    for idx, msg in fresh_indices:
        if current_budget <= MAX_TOOL_RESULTS_PER_TURN_CHARS:
            break

        content = str(msg.content) if msg.content else ""
        tool_call_id = str(getattr(msg, "tool_call_id", ""))
        name = str(getattr(msg, "name", ""))

        cache_path = _persist_tool_result(content, tool_call_id, name, workspace_root)
        if cache_path is None:
            continue

        saved = len(content) - 200
        current_budget -= saved

        result[idx] = ToolMessage(
            content=(
                f"[工具结果已缓存] {name} (tool_call_id: {tool_call_id})\n"
                f"缓存路径: {cache_path}\n"
                f"如需完整内容，请读取缓存文件。"
            ),
            tool_call_id=msg.tool_call_id,
            name=msg.name,
            id=getattr(msg, "id", None),
        )

    if current_budget < total_chars:
        logger.info(
            "aggregate_budget: 单轮工具结果 %d → %d 字符（%d 条已持久化）",
            total_chars, current_budget,
            len(fresh_indices),
        )

    return result


INGEST_TOOL_CALL_ARG_CHARS = 1000


_TOOL_ARG_TRUNCATION_MARKER = "[截断，原文"


def ingest_tool_call_args(
    tool_calls: list[dict],
    workspace_root: Path | None = None,
) -> list[dict]:
    """截断 AIMessage 中大型工具调用的参数，防止写入类操作的内容撑爆上下文。

    保留 path 等关键字段完整，对 content/old_str/new_str 等字段截断到
    INGEST_TOOL_CALL_ARG_CHARS 字符。已截断的参数（含标记）不会重复截断。
    """
    if not tool_calls:
        return tool_calls

    large_arg_keys = {"content", "old_str", "new_str", "text", "source", "data"}
    result: list[dict] = []
    for tc in tool_calls:
        args = tc.get("args", {})
        truncated_args: dict[str, object] = {}
        for key, value in args.items():
            if (
                isinstance(value, str)
                and key in large_arg_keys
                and len(value) > INGEST_TOOL_CALL_ARG_CHARS
                and _TOOL_ARG_TRUNCATION_MARKER not in value
            ):
                truncated_args[key] = (
                    value[:INGEST_TOOL_CALL_ARG_CHARS]
                    + f"\n... [{_TOOL_ARG_TRUNCATION_MARKER} {len(value)} 字符]"
                )
            else:
                truncated_args[key] = value
        result.append({**tc, "args": truncated_args})
    return result


def microcompact_messages(
    messages: list[AnyMessage],
    workspace_root: Path | None = None,
) -> list[AnyMessage]:
    """对旧工具结果进行微压缩：持久化到磁盘，上下文中只保留摘要引用。

    注意：工具结果在摄入时已由 ingest_tool_result 截断并缓存完整内容到磁盘。
    对于带 [工具结果已截断] 标记的消息，不再重复持久化（避免用截断后的内容
    覆盖磁盘上的完整数据），而是直接提取已有的缓存路径生成引用。

    策略：
    1. 保留最近 MICROCOMPACT_KEEP_RECENT 条 ToolMessage 的完整内容
    2. 更早的 ToolMessage 如果内容超过阈值：
       - 已截断（含 [工具结果已截断] 标记）：提取已有缓存路径，生成引用
       - 未截断：持久化完整内容到磁盘后生成引用
    3. 非 ToolMessage 不受影响

    Parameters
    ----------
    messages : list[AnyMessage]
        消息列表。
    workspace_root : Path | None
        工作区根目录，用于持久化缓存。为 None 时不执行持久化。
    """
    tool_message_indices: list[int] = []
    for i, msg in enumerate(messages):
        if isinstance(msg, ToolMessage):
            tool_message_indices.append(i)

    if len(tool_message_indices) <= MICROCOMPACT_KEEP_RECENT:
        return messages

    recent_indices = set(tool_message_indices[-MICROCOMPACT_KEEP_RECENT:])
    result = list(messages)
    compacted_count = 0
    saved_tokens = 0

    for idx in tool_message_indices:
        if idx in recent_indices:
            continue

        msg = result[idx]
        content = str(msg.content) if msg.content else ""
        if len(content) <= MICROCOMPACT_TOOL_RESULT_THRESHOLD:
            continue

        tool_call_id = getattr(msg, "tool_call_id", "") or f"unknown_{idx}"
        name = getattr(msg, "name", "") or "tool"

        # 如果 ingest_tool_result 已经缓存了完整内容到磁盘，不要再写一次
        # （否则会用截断后的内容覆盖磁盘上的完整数据）
        if _TRUNCATION_MARKER in content:
            # 从截断消息末尾提取已有缓存路径
            existing_cache = _extract_cache_path_from_content(content)
            if existing_cache is None:
                continue  # 没找到缓存路径，跳过
            cache_path = existing_cache
        else:
            cache_path = _persist_tool_result(content, tool_call_id, name, workspace_root)

        if cache_path is not None:
            content_lines = content.strip().splitlines()
            head_preview = "\n".join(content_lines[:3])
            if len(content_lines) > 3:
                head_preview += f"\n... ({len(content_lines)} lines total)"

            new_content = (
                f"[工具结果已缓存] {name} (tool_call_id: {tool_call_id})\n"
                f"缓存路径: {cache_path}\n"
                f"预览:\n{head_preview}\n"
                f"如需完整内容，请读取缓存文件。"
            )

            estimator = RoughTokenEstimator()
            old_tokens = estimator.estimate(content)
            new_tokens = estimator.estimate(new_content)

            if new_tokens >= old_tokens:
                continue

            saved_tokens += old_tokens - new_tokens

            result[idx] = ToolMessage(
                content=new_content,
                tool_call_id=msg.tool_call_id,
                name=msg.name,
                id=getattr(msg, "id", None),
            )
            compacted_count += 1

    if compacted_count > 0:
        logger.info(
            "microcompact: 压缩 %d 条旧工具结果，节省约 %d tokens",
            compacted_count, saved_tokens,
        )

    return result


async def compact_messages(
    messages: list[AnyMessage],
    model,
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    safety_ratio: float | None = None,
    estimator: TokenEstimator | None = None,
    force: bool = False,
    workspace_root: Path | None = None,
    compact_max_input_tokens: int | None = None,
    active_skill_name: str | None = None,
    todo_list: list[dict] | None = None,
) -> list[AnyMessage]:
    """用 LLM 增量摘要压缩消息列表。

    增量式策略：
    1. 先执行 microcompact（旧工具结果持久化到磁盘）
    2. 保留 SystemMessage（第一条）
    3. 保留最近 N 条消息（COMPACT_KEEP_RECENT）
    4. 对早期消息：分离已有摘要和新消息
    5. 只对新的早期消息生成增量摘要，已有摘要原样保留
    6. 如果新早期消息超过摘要模型输入限制，只取最近的部分
    7. 如果已有摘要的 token 总量超过预算的 COMPACT_META_SUMMARY_RATIO，
       将最旧的摘要合并为元摘要
    8. 压缩后追加再水化消息
    9. 如果 LLM 摘要失败，降级为 trim_messages

    Parameters
    ----------
    messages : list[AnyMessage]
        完整消息列表，第一条通常为 SystemMessage。
    model : SupportsAsyncInvoke
        用于生成摘要的 LLM 模型。
    max_tokens : int
        主模型上下文窗口大小。
    safety_ratio : float
        为模型回复预留的比例。
    estimator : TokenEstimator | None
        token 估算器。
    force : bool
        为 True 时即使未超预算也强制压缩（用于 /compact 命令）。
    workspace_root : Path | None
        工作区根目录，用于 microcompact 持久化缓存。
    compact_max_input_tokens : int | None
        摘要模型的最大输入 token 数。如果为 None，默认使用 max_tokens。
        当早期消息超过此限制时，只取最近的部分进行摘要。
    """
    if estimator is None:
        estimator = RoughTokenEstimator()

    if safety_ratio is None:
        safety_ratio = _get_safety_ratio()
    budget = _get_max_input_budget(max_tokens, safety_ratio)

    if not messages:
        return messages

    system_msg: AnyMessage | None = None
    conv_messages = messages
    if isinstance(messages[0], SystemMessage):
        system_msg = messages[0]
        conv_messages = messages[1:]

    if not conv_messages:
        return messages

    system_cost = _message_token_cost(system_msg, estimator) if system_msg else 0
    total_cost = system_cost + sum(_message_token_cost(m, estimator) for m in conv_messages)
    if total_cost <= budget and not force:
        return messages

    recent = conv_messages[-COMPACT_KEEP_RECENT:] if len(conv_messages) > COMPACT_KEEP_RECENT else []
    early = conv_messages[:-COMPACT_KEEP_RECENT] if len(conv_messages) > COMPACT_KEEP_RECENT else conv_messages

    if not early:
        return trim_messages(messages, max_tokens, safety_ratio, estimator, force=force)

    try:
        existing_summaries, new_early = _separate_summaries_and_new(early)

        summary_budget = int(budget * COMPACT_META_SUMMARY_RATIO)
        summaries_cost = sum(_message_token_cost(s, estimator) for s in existing_summaries)

        should_merge = False
        if summaries_cost > summary_budget:
            if len(existing_summaries) >= 2:
                should_merge = True  # 多摘要总计超预算
            elif len(existing_summaries) == 1:
                # 单个摘要超过预算：重新压缩自身（缩小冗余）
                single_cost = _message_token_cost(existing_summaries[0], estimator)
                if single_cost > summary_budget:
                    should_merge = True
                    logger.info(
                        "compact_messages: 单个摘要超预算 (%d > %d)，触发自压缩",
                        single_cost, summary_budget,
                    )

        if should_merge:
            merged = await _merge_old_summaries(existing_summaries, model, estimator, todo_list=todo_list)
            if merged is not None:
                existing_summaries = [merged]

        if new_early:
            compact_input_limit = compact_max_input_tokens or int(max_tokens * (1 - safety_ratio))
            prompt_overhead = estimator.estimate(COMPACT_SYSTEM_PROMPT) + COMPACT_MODEL_INPUT_RESERVE
            available_tokens = compact_input_limit - prompt_overhead

            if available_tokens <= 0:
                logger.warning("compact_messages: 摘要模型输入空间不足，降级为 trim_messages")
                return trim_messages(messages, max_tokens, safety_ratio, estimator, force=force)

            batches = _split_into_batches(new_early, available_tokens, estimator)
            logger.info("compact_messages: 分 %d 批摘要 %d 条新早期消息", len(batches), len(new_early))

            batch_summaries: list[str] = []
            for i, batch in enumerate(batches):
                summary = await _summarize_batch(
                    batch, model, i, len(batches),
                    compact_input_limit, estimator,
                    todo_list=todo_list,
                )
                if summary:
                    batch_summaries.append(summary)

            if not batch_summaries:
                logger.warning("compact_messages: 所有批次摘要均失败，降级为 trim_messages")
                return trim_messages(messages, max_tokens, safety_ratio, estimator, force=force)

            final_summary_text: str
            if len(batch_summaries) == 1:
                final_summary_text = batch_summaries[0]
            else:
                merged = await _merge_batch_summaries(batch_summaries, model, todo_list=todo_list)
                final_summary_text = merged if merged else "\n\n".join(batch_summaries)

            if not final_summary_text.strip():
                logger.warning("compact_messages: 合并摘要为空，降级为 trim_messages")
                return trim_messages(messages, max_tokens, safety_ratio, estimator, force=force)

            next_num = _next_summary_number(existing_summaries)
            summary_msg = SystemMessage(
                content=f"[上下文压缩摘要 #{next_num}]\n\n{final_summary_text}"
            )
        else:
            if existing_summaries:
                summary_msg = None
            else:
                logger.warning("compact_messages: 无新消息也无旧摘要，降级为 trim_messages")
                return trim_messages(messages, max_tokens, safety_ratio, estimator, force=force)

        edited_paths = _extract_recent_edited_paths(conv_messages)
        read_paths = _extract_recent_read_paths(conv_messages)
        rehydration = _build_rehydration_messages(edited_paths, active_skill_name, read_paths=read_paths)

        summary_parts: list[str] = []
        for s in existing_summaries:
            summary_parts.append(str(getattr(s, "content", "")))
        if summary_msg is not None:
            summary_parts.append(str(summary_msg.content))

        combined_summary = "\n\n".join(summary_parts)

        result: list[AnyMessage] = []
        if system_msg:
            if combined_summary:
                merged_content = f"{system_msg.content}\n\n{combined_summary}"
                result.append(SystemMessage(content=merged_content))
            else:
                result.append(system_msg)
        elif combined_summary:
            result.append(SystemMessage(content=combined_summary))
        result.extend(recent)
        result.extend(rehydration)

        result_cost = sum(_message_token_cost(m, estimator) for m in result)
        if result_cost > budget:
            logger.warning("compact_messages: 摘要后仍超预算 (%d > %d)，降级为 trim_messages", result_cost, budget)
            return trim_messages(messages, max_tokens, safety_ratio, estimator, force=force)

        new_early_tokens = sum(_message_token_cost(m, estimator) for m in new_early)
        summary_count = len(existing_summaries) + (1 if summary_msg is not None else 0)
        logger.info(
            "compact_messages: %d 条新早期消息 → %d 批摘要（%d → %d tokens），"
            "保留 %d 条旧摘要，%d 条最近消息",
            len(new_early), len(batches) if new_early else 0,
            new_early_tokens,
            _message_token_cost(summary_msg, estimator) if summary_msg else 0,
            len(existing_summaries), len(recent),
        )
        return result

    except Exception as exc:
        logger.error("compact_messages: LLM 摘要失败: %s，降级为 trim_messages", exc)
        return trim_messages(messages, max_tokens, safety_ratio, estimator, force=force)


class TokenEstimator(Protocol):
    def estimate(self, text: str) -> int: ...


class RoughTokenEstimator:
    """基于字符数的粗略 token 估算，区分中文和英文字符。"""

    @staticmethod
    def _is_cjk(ch: str) -> bool:
        cp = ord(ch)
        return (
            (0x4E00 <= cp <= 0x9FFF)
            or (0x3400 <= cp <= 0x4DBF)
            or (0x20000 <= cp <= 0x2A6DF)
            or (0x2A700 <= cp <= 0x2B73F)
            or (0xF900 <= cp <= 0xFAFF)
            or (0x2F800 <= cp <= 0x2FA1F)
            or (0x3000 <= cp <= 0x303F)
            or (0x3040 <= cp <= 0x309F)
            or (0x30A0 <= cp <= 0x30FF)
            or (0xAC00 <= cp <= 0xD7AF)
        )

    def estimate(self, text: str) -> int:
        if not text:
            return 1
        cjk_count = 0
        en_count = 0
        for ch in text:
            if self._is_cjk(ch):
                cjk_count += 1
            elif ch.isascii() and not ch.isspace():
                en_count += 1
            else:
                en_count += 1
        tokens = int(cjk_count / CHARS_PER_TOKEN_CJK + en_count / CHARS_PER_TOKEN_EN)
        return max(1, tokens)


def _message_token_cost(message: AnyMessage, estimator: TokenEstimator) -> int:
    """估算单条消息的 token 开销，包含 content、工具调用参数和消息格式开销。"""
    total = MSG_OVERHEAD_TOKENS
    content = getattr(message, "content", None)
    if content:
        total += estimator.estimate(str(content))

    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for tc in tool_calls:
            args = tc.get("args", {})
            if args:
                total += estimator.estimate(json.dumps(args, ensure_ascii=False))

    return total


def trim_messages(
    messages: list[AnyMessage],
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    safety_ratio: float | None = None,
    estimator: TokenEstimator | None = None,
    force: bool = False,
) -> list[AnyMessage]:
    """将消息列表裁剪到上下文窗口内（兜底策略，不使用 LLM）。

    策略：
    1. 始终保留 SystemMessage（第一条）
    2. 从末尾向前保留尽可能多的最近消息
    3. 被裁剪的早期消息替换为一条占位提示
    4. 预留 safety_ratio 的空间给模型回复
    """
    if estimator is None:
        estimator = RoughTokenEstimator()

    if safety_ratio is None:
        safety_ratio = _get_safety_ratio()
    budget = _get_max_input_budget(max_tokens, safety_ratio)

    if not messages:
        return messages

    system_msg: AnyMessage | None = None
    conv_messages = messages
    if isinstance(messages[0], SystemMessage):
        system_msg = messages[0]
        conv_messages = messages[1:]

    if not conv_messages:
        return messages

    system_cost = _message_token_cost(system_msg, estimator) if system_msg else 0

    # 至少为对话消息保留 500 token 的预算（确保至少有一条消息）
    MIN_CONV_BUDGET = max(500, int(budget * 0.05))
    system_budget = budget - MIN_CONV_BUDGET

    if system_cost > system_budget:
        # system prompt 超出预算：截断 system prompt 内容而非丢弃所有对话
        logger.warning(
            "system prompt 超预算 (%d > %d)，截断 system prompt 以保留对话消息",
            system_cost, system_budget,
        )
        # 估算截断到 system_budget 需要的字符数
        max_system_chars = int(system_budget * CHARS_PER_TOKEN_EN)
        truncated_content = str(system_msg.content)[:max_system_chars] + "\n...[system prompt 已截断]"
        system_msg = SystemMessage(content=truncated_content)
        system_cost = _message_token_cost(system_msg, estimator)

    total_cost = system_cost + sum(_message_token_cost(m, estimator) for m in conv_messages)
    if total_cost <= budget and not force:
        return messages

    if force and total_cost <= budget:
        target_budget = max(system_cost + int((budget - system_cost) * 0.5), system_cost + 1000)
        remaining = target_budget - system_cost
    else:
        remaining = budget - system_cost

    kept: list[AnyMessage] = []
    trimmed_count = 0
    trimmed_tokens = 0

    for msg in reversed(conv_messages):
        cost = _message_token_cost(msg, estimator)
        if remaining >= cost:
            kept.append(msg)
            remaining -= cost
        else:
            trimmed_count += 1
            trimmed_tokens += cost

    # 兜底：如果所有对话消息都被裁剪，强制保留最后一条
    # 防止返回无对话消息的列表导致 API 报 "Invalid messages" 错误
    if not kept and conv_messages:
        last_msg = conv_messages[-1]
        kept = [last_msg]
        if trimmed_count > 0:
            trimmed_count -= 1
            last_cost = _message_token_cost(last_msg, estimator)
            trimmed_tokens = max(0, trimmed_tokens - last_cost)
        logger.warning(
            "trim_messages: 所有消息超预算，强制保留最后一条 %s (%d tokens)",
            last_msg.__class__.__name__,
            _message_token_cost(last_msg, estimator),
        )

    kept.reverse()

    placeholder = SystemMessage(
        content=(
            f"[上下文裁剪] 已省略 {trimmed_count} 条早期对话消息"
            f"（约 {trimmed_tokens} tokens），"
            f"保留最近 {len(kept)} 条消息。"
            "如果需要早期对话中的信息，请重新描述你的需求。"
        )
    )

    result: list[AnyMessage] = []
    if system_msg:
        merged_content = f"{system_msg.content}\n\n{placeholder.content}"
        result.append(SystemMessage(content=merged_content))
    else:
        result.append(placeholder)
    result.extend(kept)

    logger.info(
        "trim_messages: %d 条消息裁剪为 %d 条（省略 %d 条，约 %d tokens）",
        len(messages), len(result), trimmed_count, trimmed_tokens,
    )
    return result
