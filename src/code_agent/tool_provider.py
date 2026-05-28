from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from code_agent.config import AgentConfig
from code_agent.sandbox import SandboxConfig
from code_agent.tools import TodoStore, create_workspace_tools


class ToolProvider(Protocol):
    """约束工具提供者接口，统一向 agent 返回可绑定的工具集合。"""

    def get_tools(self) -> list:
        """返回当前 provider 可用的工具列表。"""
        ...


@dataclass(slots=True)
class LocalToolProvider:
    workspace_root: Path
    todo_store: TodoStore | None = None
    sandbox_config: SandboxConfig | None = None

    def get_tools(self) -> list:
        return create_workspace_tools(self.workspace_root, todo_store=self.todo_store, sandbox_config=self.sandbox_config)


@dataclass(slots=True)
class MCPFilesystemToolProvider:
    workspace_root: Path
    server_name: str
    command: str
    package_name: str
    todo_store: TodoStore | None = None
    sandbox_config: SandboxConfig | None = None

    def get_tools(self) -> list:
        return asyncio.run(self._load_tools())

    def _build_server_config(self) -> dict:
        return {
            self.server_name: {
                "transport": "stdio",
                "command": self.command,
                "args": [
                    "-y",
                    self.package_name,
                    str(self.workspace_root.resolve()),
                ],
            }
        }

    async def _load_tools(self) -> list:
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from code_agent.tools import create_command_tool, create_todo_tools

        client = MultiServerMCPClient(self._build_server_config())
        mcp_tools = await client.get_tools()
        command_tool = create_command_tool(self.workspace_root, sandbox_config=self.sandbox_config)
        tools: list = [command_tool, *mcp_tools]
        if self.todo_store is not None:
            tools.extend(create_todo_tools(self.todo_store))
        return tools


def build_tool_provider(config: AgentConfig, workspace_root: Path, todo_store: TodoStore | None = None) -> ToolProvider:
    sandbox_config = SandboxConfig(
        enabled=config.sandbox_enabled,
        network=config.sandbox_network,
        memory=config.sandbox_memory,
        cpu_quota=config.sandbox_cpu_quota,
        max_procs=config.sandbox_max_procs,
        extra_binds=config.sandbox_extra_binds,
    )

    if config.tool_backend == "mcp":
        return MCPFilesystemToolProvider(
            workspace_root=workspace_root,
            server_name=config.mcp_server_name,
            command=config.mcp_filesystem_command,
            package_name=config.mcp_filesystem_package,
            todo_store=todo_store,
            sandbox_config=sandbox_config,
        )

    return LocalToolProvider(workspace_root=workspace_root, todo_store=todo_store, sandbox_config=sandbox_config)
