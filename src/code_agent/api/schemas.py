"""API 请求/响应数据模型。

所有模型均使用 Pydantic Field 提供描述，
FastAPI 自动生成 Swagger 文档（/docs）和 ReDoc（/redoc）。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 通用
# ---------------------------------------------------------------------------


class SuccessResponse(BaseModel):
    """通用成功响应。"""

    ok: bool = Field(True, description="是否成功")
    message: str = Field("", description="附加消息")


class ErrorResponse(BaseModel):
    """通用错误响应。"""

    ok: bool = Field(False, description="是否成功")
    error: str = Field(..., description="错误描述")
    detail: str = Field("", description="详细错误信息")


# ---------------------------------------------------------------------------
# 系统
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """健康检查响应。"""

    status: str = Field("ok", description="服务状态")
    version: str = Field("0.1.0", description="API 版本号")


class ConfigResponse(BaseModel):
    """当前服务配置信息（脱敏）。"""

    model_id: str = Field(..., description="当前使用的 LLM 模型 ID")
    tool_backend: str = Field(..., description="工具后端: local 或 mcp")
    workspace_root: str = Field(..., description="工作区根目录绝对路径")
    approval_mode: str = Field(..., description="当前审批模式")
    sandbox_enabled: bool = Field(..., description="是否启用沙箱")


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------


class SessionInfo(BaseModel):
    """会话元信息。"""

    session_id: str = Field(..., description="会话唯一标识")
    message_count: int = Field(0, description="消息数量")
    event_count: int = Field(0, description="工具调用事件数量")
    active_skill: str | None = Field(None, description="当前激活的 skill 名称")
    first_user_msg: str = Field("", description="首条用户消息摘要")
    mtime: float = Field(0, description="最后修改时间（Unix 时间戳）")
    mtime_str: str = Field("", description="最后修改时间（可读格式）")


class SessionListResponse(BaseModel):
    """会话列表响应。"""

    sessions: list[SessionInfo] = Field(default_factory=list, description="会话列表")
    current_session_id: str = Field("", description="当前活跃会话 ID")


class CreateSessionRequest(BaseModel):
    """创建会话请求。"""

    session_id: str | None = Field(
        None,
        description="可选的自定义会话 ID（字母、数字、点、下划线、短横线）。为空则自动生成。",
        pattern=r"^[A-Za-z0-9._-]*$",
    )


class CreateSessionResponse(BaseModel):
    """创建会话响应。"""

    session_id: str = Field(..., description="新创建的会话 ID")
    session_path: str = Field(..., description="会话持久化文件路径")


class DeleteSessionRequest(BaseModel):
    """删除会话请求。"""

    session_id: str = Field(..., description="要删除的会话 ID")


class SwitchSessionRequest(BaseModel):
    """切换会话请求。"""

    session_id: str = Field(..., description="要切换到的会话 ID")


class UpdateSessionSkillRequest(BaseModel):
    """更新会话 skill 请求。"""

    session_id: str = Field(..., description="会话 ID")
    skill_name: str | None = Field(
        None, description="skill 名称，为 null 或空字符串时关闭当前 skill"
    )


# ---------------------------------------------------------------------------
# 聊天
# ---------------------------------------------------------------------------


class ChatSendRequest(BaseModel):
    """发送消息请求。"""

    session_id: str = Field(..., description="目标会话 ID")
    message: str = Field(..., description="用户消息文本", min_length=1)
    approval_mode: str = Field(
        "task",
        description="审批模式: never（全部放行）/ auto（写文件自动放行）/ file（文件编辑需确认）/ task（每轮首次确认）",
        pattern=r"^(never|auto|file|task)$",
    )


class ChatSendResponse(BaseModel):
    """发送消息响应（立即返回，实际结果通过 SSE 流式获取）。"""

    session_id: str = Field(..., description="会话 ID")
    stream_url: str = Field(..., description="SSE 流式地址（相对路径）")
    accepted: bool = Field(True, description="消息是否已接受并开始处理")


class ToolCallEvent(BaseModel):
    """工具调用事件。"""

    kind: str = Field("tool_call", description="事件类型")
    name: str = Field(..., description="工具名称")
    args: dict[str, Any] = Field(default_factory=dict, description="工具参数")
    tool_call_id: str = Field("", description="工具调用唯一 ID")


class ToolResultEvent(BaseModel):
    """工具结果事件。"""

    kind: str = Field("tool_result", description="事件类型")
    name: str = Field(..., description="工具名称")
    tool_call_id: str = Field("", description="对应的工具调用 ID")
    content_summary: str = Field("", description="结果摘要（可能被截断）")


class TokenEvent(BaseModel):
    """流式文本令牌事件。"""

    kind: str = Field("token", description="事件类型")
    text: str = Field(..., description="增量文本内容")


class DoneEvent(BaseModel):
    """执行完成事件。"""

    kind: str = Field("done", description="事件类型")
    llm_calls: int = Field(0, description="本轮 LLM 调用次数")
    token_usage: int = Field(0, description="本轮 Token 总用量")
    final_content: str = Field("", description="最终文本内容")


class HistoryMessage(BaseModel):
    """历史消息（通用表示）。"""

    role: str = Field(..., description="消息角色: user / agent / tool / system")
    content: str = Field("", description="消息内容")
    tool_calls: list[dict[str, Any]] | None = Field(None, description="关联的工具调用")
    tool_call_id: str | None = Field(None, description="工具调用 ID（tool 角色）")
    name: str | None = Field(None, description="工具名称（tool 角色）")


class ChatHistoryResponse(BaseModel):
    """会话历史响应。"""

    session_id: str = Field(..., description="会话 ID")
    messages: list[HistoryMessage] = Field(default_factory=list, description="历史消息列表")
    active_skill: str | None = Field(None, description="当前激活的 skill")


class ChatStopRequest(BaseModel):
    """停止执行请求。"""

    session_id: str = Field(..., description="要停止的会话 ID")
