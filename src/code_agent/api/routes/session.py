"""会话管理 API 路由：创建、列表、删除、切换会话。"""

from __future__ import annotations

import asyncio
import datetime
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from code_agent.session_store import SESSION_ID_PATTERN
from code_agent.store import SqlStore
from code_agent.api.schemas import (
    SuccessResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    DeleteSessionRequest,
    SessionInfo,
    SessionListResponse,
    SwitchSessionRequest,
    UpdateSessionSkillRequest,
)

router = APIRouter(tags=["session"])

_SESSION_ID_REGEX = SESSION_ID_PATTERN  # compiled regex for validation


def _generate_session_id() -> str:
    """生成默认的会话 ID：s-YYYYMMDD-HHMMSS。"""
    return datetime.datetime.now().strftime("s-%Y%m%d-%H%M%S")


@router.post(
    "/api/session/create",
    response_model=CreateSessionResponse,
    summary="创建新会话",
    description="创建一个新会话并返回其 ID。"
    "如果未指定 session_id，则自动生成（格式: s-YYYYMMDD-HHMMSS）。"
    "会话数据持久化在 SQLite 数据库中。",
)
async def create_session(
    request: Request,
    body: CreateSessionRequest = CreateSessionRequest(),
) -> CreateSessionResponse:
    """创建新会话。"""
    ctx = request.app.state.ctx
    store = ctx.store

    if body.session_id:
        sid = body.session_id.strip()
        if not _SESSION_ID_REGEX.fullmatch(sid):
            raise HTTPException(
                status_code=400,
                detail="session_id 只允许字母、数字、点、下划线和短横线",
            )
    else:
        sid = _generate_session_id()

    await store.acreate_session(sid)
    # 预热资源
    await ctx.get_or_create_skill_manager(sid)
    await ctx.get_or_create_graph(sid)

    db_path = str(ctx.workspace_root / ".code-agent" / "agent.db")
    return CreateSessionResponse(
        session_id=sid,
        session_path=f"sqlite://{db_path}#{sid}",
    )


@router.get(
    "/api/session/list",
    response_model=SessionListResponse,
    summary="列出所有会话",
    description="返回当前工作区下所有会话的元信息列表，按最后修改时间倒序排列。",
)
async def list_sessions(request: Request) -> SessionListResponse:
    """列出所有已持久化的会话。"""
    ctx = request.app.state.ctx
    raw_sessions = await ctx.store.alist_sessions()

    sessions: list[SessionInfo] = []
    for s in raw_sessions:
        mtime = s.get("mtime", 0)
        mtime_str = (
            datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            if mtime else ""
        )
        sessions.append(SessionInfo(
            session_id=s["session_id"],
            message_count=s.get("message_count", 0),
            event_count=s.get("event_count", 0),
            active_skill=s.get("active_skill"),
            first_user_msg=s.get("first_user_msg", ""),
            mtime=mtime,
            mtime_str=mtime_str,
        ))

    return SessionListResponse(sessions=sessions, current_session_id="")


@router.post(
    "/api/session/delete",
    response_model=SuccessResponse,
    summary="删除会话",
    description="永久删除指定会话的 SQLite 记录及关联消息、事件和待办项。",
)
async def delete_session(
    request: Request,
    body: DeleteSessionRequest,
) -> SuccessResponse:
    """删除指定会话。CASCADE 自动清理消息、事件、待办。"""
    ctx = request.app.state.ctx

    if not _SESSION_ID_REGEX.fullmatch(body.session_id):
        raise HTTPException(status_code=400, detail="无效的 session_id 格式")

    await ctx.store.adelete_session(body.session_id)

    # 清理内存缓存
    sid = body.session_id
    ctx._graphs.pop(sid, None)
    ctx._todo_stores.pop(sid, None)
    ctx._skill_managers.pop(sid, None)
    ctx._cancel_tokens.pop(sid, None)
    ctx._tool_lists.pop(sid, None)

    return SuccessResponse(message=f"会话 {body.session_id} 已删除")


@router.post(
    "/api/session/switch",
    response_model=SuccessResponse,
    summary="设置当前活跃会话",
    description="预热指定 session 的后端资源（graph、tools、skill）。"
    "前端负责维护当前会话标识。",
)
async def switch_session(
    request: Request,
    body: SwitchSessionRequest,
) -> SuccessResponse:
    """预热 session 资源。"""
    ctx = request.app.state.ctx

    if not _SESSION_ID_REGEX.fullmatch(body.session_id):
        raise HTTPException(status_code=400, detail="无效的 session_id 格式")

    if not await ctx.store.asession_exists(body.session_id):
        await ctx.store.acreate_session(body.session_id)

    await ctx.get_or_create_skill_manager(body.session_id)
    await ctx.get_or_create_graph(body.session_id)

    return SuccessResponse(message=f"已切换到会话 {body.session_id}")


@router.post(
    "/api/session/skill",
    response_model=SuccessResponse,
    summary="更新会话 skill",
    description="激活或关闭指定会话的 skill。skill_name 为空字符串或 null 时关闭当前 skill。",
)
async def update_session_skill(
    request: Request,
    body: UpdateSessionSkillRequest,
) -> SuccessResponse:
    """更新会话关联的 skill。"""
    from code_agent.skills import get_skill_meta

    ctx = request.app.state.ctx
    sid = body.session_id

    if not _SESSION_ID_REGEX.fullmatch(sid):
        raise HTTPException(status_code=400, detail="无效的 session_id 格式")

    skill_manager = await ctx.get_or_create_skill_manager(sid)

    if body.skill_name:
        if get_skill_meta(body.skill_name) is None:
            raise HTTPException(
                status_code=400,
                detail=f"未知 skill: {body.skill_name}",
            )
        result = skill_manager.activate(body.skill_name)
    else:
        result = skill_manager.deactivate()

    changed = skill_manager.consume_changed()
    if changed:
        ctx.invalidate_graph(sid)

    # 持久化
    history = await ctx.load_history(sid)
    events = await ctx.store.aload_events(sid)
    todo = (await ctx.get_or_create_todo_store(sid)).get()
    await ctx.store.asave_session(sid, history, events, skill_manager.active, todo_items=todo)

    return SuccessResponse(message=result)


@router.get(
    "/api/session/current",
    response_model=SessionInfo,
    summary="获取当前活跃会话信息",
    description="返回指定 session_id 对应的会话详情（消息数、skill 等）。",
)
async def get_current_session(
    request: Request,
    session_id: str,
) -> SessionInfo:
    """获取指定会话详情。"""
    ctx = request.app.state.ctx

    if not SESSION_ID_PATTERN.fullmatch(session_id):
        raise HTTPException(status_code=400, detail="无效的 session_id 格式")

    if not await ctx.store.asession_exists(session_id):
        raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")

    skill_manager = await ctx.get_or_create_skill_manager(session_id)
    history = await ctx.load_history(session_id)
    events = await ctx.store.aload_events(session_id)

    return SessionInfo(
        session_id=session_id,
        message_count=len(history),
        event_count=len(events),
        active_skill=skill_manager.active,
        first_user_msg="",
        mtime=time.time(),
        mtime_str=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
