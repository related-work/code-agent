"""FastAPI 应用入口。

启动方式:
    python -m uvicorn code_agent.api.app:app --host 0.0.0.0 --port 8001 --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from code_agent.logging_config import setup_logging
from code_agent.api.deps import AppContext
from code_agent.api.routes import chat, session, system

logger = logging.getLogger("code_agent.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时打开 SQLite，关闭时回收连接。"""
    logger.info("API 服务启动中 ...")

    ctx = AppContext()
    await ctx.open()
    app.state.ctx = ctx

    logger.info("API 服务就绪: http://0.0.0.0:8001")
    logger.info("Swagger UI:   http://0.0.0.0:8001/docs")
    logger.info("ReDoc:        http://0.0.0.0:8001/redoc")
    logger.info("存储层:       %s", type(ctx.store).__name__)

    yield

    logger.info("API 服务关闭")
    await ctx.close()


def create_app() -> FastAPI:
    """创建并配置 FastAPI 应用实例。"""
    setup_logging(log_to_file=False, log_verbose=False)

    app = FastAPI(
        title="Code Agent API",
        description=(
            "基于 LangGraph 的代码智能体 Web API。\n\n"
            "## 功能概览\n"
            "- **会话管理**: 创建、列表、删除、切换会话\n"
            "- **聊天流式**: SSE 实时推送 token、工具调用和结果\n"
            "- **Skill 系统**: 激活/关闭 skill\n"
            "- **历史持久化**: SQLite 自动保存对话历史，支持恢复\n\n"
            "## 使用方式\n"
            "1. POST `/api/session/create` 创建会话\n"
            "2. POST `/api/chat/send`  发送消息\n"
            "3. GET  `/api/chat/stream`  接收 SSE 流式响应\n"
            "4. GET  `/api/chat/history` 查看历史记录\n\n"
            "## 存储\n"
            "默认使用 SQLite (`.code-agent/agent.db`)，"
            "可通过注入 FileStore 切换回 JSON 文件存储。"
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS: 允许前端开发服务器和任意来源
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由
    app.include_router(system.router)
    app.include_router(session.router)
    app.include_router(chat.router)

    return app


# 模块级 app 实例，供 uvicorn 引用
app = create_app()
