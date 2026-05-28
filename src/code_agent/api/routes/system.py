"""系统相关 API 路由：健康检查、配置信息。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from code_agent.api.schemas import HealthResponse, ConfigResponse

router = APIRouter(tags=["system"])


@router.get(
    "/api/system/health",
    response_model=HealthResponse,
    summary="健康检查",
    description="返回服务运行状态，可用于探活检测。",
)
async def health_check(request: Request) -> HealthResponse:
    """服务健康检查端点。"""
    return HealthResponse(status="ok", version="0.1.0")


@router.get(
    "/api/system/config",
    response_model=ConfigResponse,
    summary="当前配置信息",
    description="返回当前服务的核心配置（API Key 等敏感信息已脱敏），方便前端了解运行环境。",
)
async def get_config(request: Request) -> ConfigResponse:
    """返回脱敏后的当前服务配置。"""
    ctx = request.app.state.ctx
    return ConfigResponse(
        model_id=ctx.config.llm_model_id,
        tool_backend=ctx.config.tool_backend,
        workspace_root=str(ctx.workspace_root),
        approval_mode=ctx.config.approval_mode,
        sandbox_enabled=ctx.config.sandbox_enabled,
    )
