from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from code_agent.tool_provider import (
    LocalToolProvider,
    MCPFilesystemToolProvider,
    build_tool_provider,
)
from code_agent.config import AgentConfig


class ToolProviderTest(unittest.TestCase):
    def test_local_tool_provider_returns_workspace_tools(self) -> None:
        """验证本地工具提供者会返回当前工作区对应的工具集合。"""
        with TemporaryDirectory() as tmp_dir:
            provider = LocalToolProvider(workspace_root=Path(tmp_dir))
            tools = provider.get_tools()

        tool_names = {tool.name for tool in tools}
        self.assertIn("read_file", tool_names)
        self.assertIn("write_file", tool_names)
        self.assertIn("run_command", tool_names)

    def test_build_tool_provider_defaults_to_local(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            config = AgentConfig(
                llm_api_key="k",
                llm_model_id="m",
                llm_base_url=None,
                llm_timeout=60.0,
                llm_max_context_tokens=97_280,
                log_to_file=False,
                log_verbose=False,
                tool_backend="local",
                mcp_server_name="filesystem",
                mcp_filesystem_command="npx",
                mcp_filesystem_package="@modelcontextprotocol/server-filesystem@2025.8.21",
                sandbox_enabled=True,
                sandbox_network="restricted",
                sandbox_memory="1G",
                sandbox_cpu_quota="50%",
                sandbox_max_procs=100,
                sandbox_extra_binds="",
            )
            provider = build_tool_provider(config, Path(tmp_dir))

        self.assertIsInstance(provider, LocalToolProvider)

    def test_mcp_filesystem_provider_builds_stdio_config(self) -> None:
        """验证 MCP 文件系统工具提供者会构造官方 stdio 配置。"""
        with TemporaryDirectory() as tmp_dir:
            provider = MCPFilesystemToolProvider(
                workspace_root=Path(tmp_dir),
                server_name="filesystem",
                command="npx",
                package_name="@modelcontextprotocol/server-filesystem@2025.8.21",
            )
            config = provider._build_server_config()

        self.assertEqual(config["filesystem"]["transport"], "stdio")
        self.assertEqual(config["filesystem"]["command"], "npx")
        self.assertIn("@modelcontextprotocol/server-filesystem@2025.8.21", config["filesystem"]["args"])


if __name__ == "__main__":
    unittest.main()
