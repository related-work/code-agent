"""FastAPI 依赖注入：管理 config、store、graph 实例等共享资源。

使用 SqlStore (SQLite) 作为 Web API 的持久化后端，
通过 AbstractStore 接口隔离，可随时切换 FileStore。
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from code_agent.config import AgentConfig
from code_agent.graph import build_graph, build_system_prompt
from code_agent.model import build_chat_model
from code_agent.store import SqlStore, FileStore, AbstractStore
from code_agent.skills import SkillManager, make_skill_tools
from code_agent.tool_provider import build_tool_provider
from code_agent.tools import TodoPrinter, TodoStore
from code_agent.memory import AgentMemory, make_memory_tools
from langchain_core.messages import AnyMessage, HumanMessage

logger = logging.getLogger("code_agent.api.deps")


class AppContext:
    """全局共享的应用上下文，持有所有长生命周期对象。"""

    def __init__(
        self,
        env_path: str | Path | None = None,
        store: AbstractStore | None = None,
    ) -> None:
        self.config = AgentConfig.from_env(env_path)
        self.workspace_root = Path.cwd()

        self.model = build_chat_model(self.config)

        # 存储层 — 默认使用 SQLite，可通过构造参数注入 FileStore
        self._store = store

        # 每个 session 关联的 todo_store / skill_manager / graph
        self._todo_stores: dict[str, TodoStore] = {}
        self._skill_managers: dict[str, SkillManager] = {}
        self._graphs: dict[str, Any] = {}
        self._tool_lists: dict[str, list] = {}

        # 取消令牌：用于停止正在执行的 agent 轮次
        self._cancel_tokens: dict[str, asyncio.Event] = {}

        # Agent Memory（跨 session 共享）
        self.memory = AgentMemory(self.workspace_root)
        self.memory.ensure_exists()

        logger.info("AppContext 初始化完成: model=%s, workspace=%s, store=%s",
                     self.config.llm_model_id, self.workspace_root,
                     type(self._store).__name__ if self._store else "pending")

    # ---- store ----------------------------------------------------------

    @property
    def store(self) -> AbstractStore:
        if self._store is None:
            raise RuntimeError("store 尚未初始化，请先调用 ctx.open()")
        return self._store

    async def open(self) -> None:
        """打开存储层（SqlStore 需要连接池初始化）。"""
        if self._store is None:
            self._store = SqlStore(self.workspace_root)
        if isinstance(self._store, SqlStore):
            await self._store.open()

    async def close(self) -> None:
        """关闭存储层连接。"""
        if isinstance(self._store, SqlStore):
            await self._store.close()

    # ---- skill ---------------------------------------------------------

    async def get_or_create_skill_manager(self, session_id: str) -> SkillManager:
        """获取或创建指定 session 的 SkillManager。"""
        if session_id not in self._skill_managers:
            active_skill = await self.store.aload_active_skill(session_id)
            self._skill_managers[session_id] = SkillManager(initial=active_skill)
        return self._skill_managers[session_id]

    # ---- todo -----------------------------------------------------------

    async def get_or_create_todo_store(self, session_id: str) -> TodoStore:
        """获取或创建指定 session 的 TodoStore。"""
        if session_id not in self._todo_stores:
            printer = TodoPrinter()
            todo_store = TodoStore(on_change=printer.display)
            saved = await self.store.aload_todo_items(session_id)
            if saved:
                todo_store.set(saved)
            self._todo_stores[session_id] = todo_store
        return self._todo_stores[session_id]

    # ---- tools ---------------------------------------------------------

    async def get_or_create_tools(self, session_id: str) -> list:
        """获取或创建指定 session 的工具列表。"""
        if session_id not in self._tool_lists:
            todo_store = await self.get_or_create_todo_store(session_id)
            skill_manager = await self.get_or_create_skill_manager(session_id)

            tool_provider = build_tool_provider(
                self.config, self.workspace_root, todo_store=todo_store,
            )
            # MCP 后端可能需要异步加载，用 run_in_executor 隔离
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                tools = tool_provider.get_tools()
            else:
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    tools = await loop.run_in_executor(pool, tool_provider.get_tools)

            tools.extend(make_skill_tools(skill_manager))
            tools.extend(make_memory_tools(self.memory))
            self._tool_lists[session_id] = tools
        return self._tool_lists[session_id]

    # ---- graph ---------------------------------------------------------

    async def get_or_create_graph(self, session_id: str, approval_mode: str = "task"):
        """获取或重建指定 session 的 LangGraph 实例。"""
        tools = await self.get_or_create_tools(session_id)
        skill_manager = await self.get_or_create_skill_manager(session_id)
        active_skill = skill_manager.get_active()
        skill_prompt = active_skill.prompt_fragment if active_skill is not None else None
        memory_content = self.memory.read()

        system_prompt = build_system_prompt(
            self.config.tool_backend,
            skill_prompt=skill_prompt,
            workspace_root=self.workspace_root,
            active_skill_name=skill_manager.active,
            memory_content=memory_content,
        )

        model_with_tools = self.model.bind_tools(tools)

        graph = build_graph(
            model_with_tools,
            tools,
            system_prompt,
            on_llm_token=None,
            confirm_mode=approval_mode,
            skill=active_skill,
            max_context_tokens=self.config.llm_max_context_tokens,
            workspace_root=self.workspace_root,
            todo_store=await self.get_or_create_todo_store(session_id),
            on_archive=None,
            on_mode_change=None,
        )
        self._graphs[session_id] = graph
        return graph

    # ---- invalidate ----------------------------------------------------

    def invalidate_graph(self, session_id: str) -> None:
        """使指定 session 的 graph 缓存失效（skill 切换时调用）。"""
        self._graphs.pop(session_id, None)
        self._tool_lists.pop(session_id, None)

    # ---- cancel --------------------------------------------------------

    def get_cancel_token(self, session_id: str) -> asyncio.Event:
        """获取或创建取消令牌。"""
        if session_id not in self._cancel_tokens:
            self._cancel_tokens[session_id] = asyncio.Event()
        return self._cancel_tokens[session_id]

    def cancel_session(self, session_id: str) -> None:
        """设置取消令牌，通知正在执行的 agent 停止。"""
        token = self._cancel_tokens.get(session_id)
        if token is not None:
            token.set()
            logger.info("已发送取消信号: session_id=%s", session_id)

    def reset_cancel_token(self, session_id: str) -> None:
        """重置取消令牌。"""
        self._cancel_tokens[session_id] = asyncio.Event()

    # ---- history (async, 供路由直接调用) -------------------------------

    async def load_history(self, session_id: str) -> list[AnyMessage]:
        """加载指定 session 的历史消息。"""
        return await self.store.aload_history(session_id)
