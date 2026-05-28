"""聊天 API 路由：发送消息、SSE 流式输出、获取历史。

核心流程:
1. POST /api/chat/send  —— 提交用户消息，立即返回 stream_url
2. GET  /api/chat/stream —— 前端建立 SSE 长连接，接收 token/tool_call/tool_result/done 事件
3. GET  /api/chat/history — 获取已完成的会话历史消息
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.messages import RemoveMessage

from code_agent.api.schemas import (
    ChatHistoryResponse,
    ChatSendRequest,
    ChatSendResponse,
    ChatStopRequest,
    DoneEvent,
    ErrorResponse,
    HistoryMessage,
    SuccessResponse,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)

logger = logging.getLogger("code_agent.api.chat")
router = APIRouter(tags=["chat"])


# ---------------------------------------------------------------------------
# SSE 事件序列化
# ---------------------------------------------------------------------------


def _sse_event(data: object) -> str:
    """将数据序列化为 SSE 格式的事件行。"""
    return f"data: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


# ---------------------------------------------------------------------------
# 消息序列化
# ---------------------------------------------------------------------------


def _message_to_history(msg: AnyMessage) -> HistoryMessage | None:
    """将 LangChain 消息转换为 API 可序列化的历史消息。"""
    if isinstance(msg, HumanMessage):
        return HistoryMessage(
            role="user",
            content=str(msg.content) if msg.content else "",
        )
    if isinstance(msg, AIMessage):
        tool_calls = None
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tool_calls = [
                {"name": tc.get("name", ""), "args": tc.get("args", {})}
                for tc in msg.tool_calls
            ]
        return HistoryMessage(
            role="agent",
            content=str(msg.content) if msg.content else "",
            tool_calls=tool_calls,
        )
    if isinstance(msg, ToolMessage):
        return HistoryMessage(
            role="tool",
            content=str(msg.content) if msg.content else "",
            tool_call_id=getattr(msg, "tool_call_id", None),
            name=getattr(msg, "name", ""),
        )
    return None


# ---------------------------------------------------------------------------
# Agent 执行与流式输出
# ---------------------------------------------------------------------------


async def _run_agent_and_stream(
    ctx,
    session_id: str,
    user_text: str,
    approval_mode: str,
    stream_queue: asyncio.Queue,
    cancel_token: asyncio.Event,
):
    """执行一轮 agent 并将事件写入 stream_queue。

    使用 LangGraph 的 astream 获取节点级更新，
    遍历每个节点输出的 messages 提取 token 和工具事件。
    """
    graph = await ctx.get_or_create_graph(session_id, approval_mode=approval_mode)
    skill_manager = await ctx.get_or_create_skill_manager(session_id)
    todo_store = await ctx.get_or_create_todo_store(session_id)
    history = await ctx.store.aload_history(session_id)

    # 拼接用户消息
    messages = [*history, HumanMessage(content=user_text)]

    initial_state = {
        "messages": messages,
        "llm_calls": 0,
        "token_usage": 0,
        "step_count": 0,
        "pending_verification": False,
        "pending_verification_paths": [],
        "todo_list": todo_store.get(),
        "confirm_approved": False,
        "plan": [],
        "current_step": 0,
        "file_snapshots": {},
    }

    total_llm_calls = 0
    total_token_usage = 0
    final_content = ""
    all_events: list[dict] = []
    next_history: list[AnyMessage] = list(messages)

    # 用于合并 token 文本的缓冲区
    token_buffer: str = ""

    try:
        async for update in graph.astream(initial_state, stream_mode="updates"):
            # 检查取消令牌
            if cancel_token.is_set():
                await stream_queue.put(_sse_event(
                    {"kind": "done", "llm_calls": total_llm_calls,
                     "token_usage": total_token_usage,
                     "final_content": final_content + "\n\n[已被用户中断]",
                     "cancelled": True}
                ))
                ctx.reset_cancel_token(session_id)
                return

            if not isinstance(update, dict):
                continue

            for node_output in update.values():
                msg_list = node_output.get("messages", [])
                new_llm_calls = node_output.get("llm_calls", 0)
                total_llm_calls += new_llm_calls
                total_token_usage += node_output.get("token_usage", 0)

                for message in msg_list:
                    if isinstance(message, RemoveMessage):
                        next_history = [m for m in next_history
                                        if getattr(m, "id", None) != message.id]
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

                    # --- AIMessage: 提取 token 和 tool_calls ---
                    if isinstance(message, AIMessage):
                        content = str(message.content) if message.content else ""
                        if content:
                            token_buffer += content
                            # 逐字符发送小增量（避免单条 token 事件过大）
                            await stream_queue.put(_sse_event(
                                TokenEvent(kind="token", text=content).model_dump()
                            ))
                            final_content += content

                        tool_calls = getattr(message, "tool_calls", None)
                        if tool_calls:
                            for tc in tool_calls:
                                event = ToolCallEvent(
                                    kind="tool_call",
                                    name=tc.get("name", ""),
                                    args=tc.get("args", {}),
                                    tool_call_id=tc.get("id", ""),
                                )
                                await stream_queue.put(_sse_event(event.model_dump()))
                                all_events.append({
                                    "kind": "tool_call",
                                    "name": event.name,
                                    "args": event.args,
                                    "tool_call_id": event.tool_call_id,
                                })

                    # --- ToolMessage: 提取工具结果 ---
                    if isinstance(message, ToolMessage):
                        content = str(message.content) if message.content else ""
                        summary = content[:300] + "..." if len(content) > 300 else content
                        event = ToolResultEvent(
                            kind="tool_result",
                            name=getattr(message, "name", ""),
                            tool_call_id=getattr(message, "tool_call_id", ""),
                            content_summary=summary,
                        )
                        await stream_queue.put(_sse_event(event.model_dump()))
                        all_events.append({
                            "kind": "tool_result",
                            "name": event.name,
                            "tool_call_id": event.tool_call_id,
                            "content_summary": event.content_summary,
                        })

        # 持久化最终状态
        await ctx.store.asave_session(
            session_id, next_history, all_events, skill_manager.active,
            todo_items=todo_store.get(),
        )

        # 检查 skill 是否被 agent 切换
        if skill_manager.consume_changed():
            ctx.invalidate_graph(session_id)

        # 发送完成事件
        await stream_queue.put(_sse_event(
            {"kind": "done", "llm_calls": total_llm_calls,
             "token_usage": total_token_usage,
             "final_content": final_content}
        ))

    except asyncio.CancelledError:
        logger.info("agent 任务被取消: session_id=%s", session_id)
        ctx.reset_cancel_token(session_id)
        await stream_queue.put(_sse_event(
            {"kind": "done", "llm_calls": total_llm_calls,
             "token_usage": total_token_usage,
             "final_content": final_content + "\n\n[已被取消]",
             "cancelled": True}
        ))
    except Exception as exc:
        logger.error("agent 执行失败: session_id=%s, error=%s", session_id, exc)
        await stream_queue.put(_sse_event({
            "kind": "error",
            "message": f"执行失败: {exc}",
        }))
        ctx.reset_cancel_token(session_id)
    finally:
        # 通知 Queue 消费者结束
        await stream_queue.put(None)  # sentinel


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------


@router.post(
    "/api/chat/send",
    response_model=ChatSendResponse,
    summary="发送聊天消息",
    description="向指定会话发送一条用户消息，立即返回 SSE 流式地址。"
    "前端应用应随即连接 GET /api/chat/stream 以接收流式响应。",
)
async def send_message(
    request: Request,
    body: ChatSendRequest,
) -> ChatSendResponse:
    """提交用户消息，启动后台 agent 执行。

    返回的 stream_url 用于建立 SSE 连接获取实时事件流。
    """
    ctx = request.app.state.ctx

    # 确保 session 资源就绪
    if not await ctx.store.asession_exists(body.session_id):
        await ctx.store.acreate_session(body.session_id)
    await ctx.get_or_create_skill_manager(body.session_id)
    ctx.reset_cancel_token(body.session_id)

    stream_url = f"/api/chat/stream?session_id={body.session_id}"

    # 将消息和参数暂存到 app.state 中，供 SSE 端点消费
    pending_key = f"_pending_{body.session_id}"
    setattr(request.app.state, pending_key, {
        "message": body.message,
        "approval_mode": body.approval_mode,
    })

    return ChatSendResponse(
        session_id=body.session_id,
        stream_url=stream_url,
        accepted=True,
    )


@router.get(
    "/api/chat/stream",
    summary="流式聊天响应（SSE）",
    description="建立 Server-Sent Events 连接，实时接收 token、tool_call、tool_result 和 done 事件。\n\n"
    "事件类型:\n"
    "- **token**: 增量文本内容，`kind: \"token\"`, `text: \"...\"`\n"
    "- **tool_call**: 模型发起工具调用，`kind: \"tool_call\"`, `name`, `args`\n"
    "- **tool_result**: 工具执行结果，`kind: \"tool_result\"`, `name`, `content_summary`\n"
    "- **done**: 本轮执行完成，`kind: \"done\"`, `llm_calls`, `token_usage`\n"
    "- **error**: 执行出错，`kind: \"error\"`, `message`\n\n"
    "注意: 必须先调用 POST /api/chat/send 提交消息后，再连接此端点。",
    responses={
        200: {
            "description": "SSE 事件流",
            "content": {"text/event-stream": {}},
        },
        400: {"model": ErrorResponse, "description": "请求错误（缺少消息或会话不存在）"},
    },
)
async def stream_chat(
    request: Request,
    session_id: str = Query(..., description="会话 ID"),
):
    """SSE 流式端点。

    从 app.state 中取出由 /api/chat/send 暂存的消息和参数，
    启动后台 agent 执行并通过 SSE 将事件推送给前端。
    """
    ctx = request.app.state.ctx

    # 取出暂存的消息
    pending_key = f"_pending_{session_id}"
    pending = getattr(request.app.state, pending_key, None)
    if pending is None:
        raise HTTPException(
            status_code=400,
            detail=f"会话 {session_id} 没有待处理的消息，请先调用 POST /api/chat/send",
        )

    delattr(request.app.state, pending_key)
    user_message = pending["message"]
    approval_mode = pending["approval_mode"]

    cancel_token = ctx.get_cancel_token(session_id)
    stream_queue: asyncio.Queue = asyncio.Queue()

    # 启动后台 agent 任务
    agent_task = asyncio.create_task(
        _run_agent_and_stream(
            ctx, session_id, user_message, approval_mode,
            stream_queue, cancel_token,
        )
    )

    async def event_generator():
        """从 stream_queue 消费事件并发送 SSE。"""
        try:
            while True:
                event_data = await stream_queue.get()
                if event_data is None:  # sentinel
                    break
                yield event_data
        except asyncio.CancelledError:
            yield _sse_event({"kind": "done", "cancelled": True,
                              "final_content": "[连接已断开]"})
        finally:
            # 确保 agent 任务被清理
            if not agent_task.done():
                agent_task.cancel()
                try:
                    await agent_task
                except asyncio.CancelledError:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 nginx 缓冲
        },
    )


@router.get(
    "/api/chat/history",
    response_model=ChatHistoryResponse,
    summary="获取会话历史消息",
    description="返回指定会话的完整历史消息列表，包含 user、agent、tool 角色的所有消息。",
)
async def get_chat_history(
    request: Request,
    session_id: str = Query(..., description="会话 ID"),
) -> ChatHistoryResponse:
    """获取会话历史消息。

    消息已通过 SQLite 持久化，可随时加载。
    """
    ctx = request.app.state.ctx
    skill_manager = await ctx.get_or_create_skill_manager(session_id)

    raw_messages = await ctx.store.aload_history(session_id)
    messages: list[HistoryMessage] = []
    for msg in raw_messages:
        history_msg = _message_to_history(msg)
        if history_msg is not None:
            messages.append(history_msg)

    return ChatHistoryResponse(
        session_id=session_id,
        messages=messages,
        active_skill=skill_manager.active,
    )


@router.post(
    "/api/chat/stop",
    response_model=SuccessResponse,
    summary="停止当前执行",
    description="向指定会话的正在执行的 agent 发送停止信号，中断当前轮次的工具执行和 LLM 调用。",
)
async def stop_chat(
    request: Request,
    body: ChatStopRequest,
) -> SuccessResponse:
    """停止指定会话的 agent 执行。

    设置取消令牌后，agent 会在下一个 yield 点检测到并优雅退出。
    """
    ctx = request.app.state.ctx

    ctx.cancel_session(body.session_id)

    return SuccessResponse(message=f"已向会话 {body.session_id} 发送停止信号")
