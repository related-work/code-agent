from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from code_agent.graph import (
    AgentState,
    END,
    MAX_STEPS,
    _extract_plan_from_tool_calls,
    _ingest_tool_messages,
    _estimate_token_usage,
    _scan_project_context,
    _try_extract_exact_usage,
    _summarize_command_result,
    _summarize_read_result,
    _tool_calls_need_confirmation,
    build_confirm_node,
    build_graph,
    build_system_prompt,
    build_verification_tool_calls,
    call_model,
    detect_repeated_calls,
    extract_edited_paths,
    normalize_tool_calls,
    should_continue,
    should_continue_after_confirm,
    should_continue_after_verify,
)


class StubAsyncModel:
    """提供最小异步模型接口，便于稳定验证图节点行为。"""

    def __init__(self, response: AIMessage) -> None:
        self.response = response
        self.seen_messages = None

    async def ainvoke(self, input):
        """记录输入消息，并返回预设响应。"""
        self.seen_messages = input
        return self.response

    def bind_tools(self, tools):
        return self


class StubReadTool:
    """模拟读文件工具元数据，供自动验证 tool call 生成测试使用。"""

    name = "read_file"


class GraphTest(unittest.TestCase):
    def test_call_model_appends_response_and_counts_call(self) -> None:
        """模型节点应把响应追加回状态，并累计一次 llm 调用。"""
        model = StubAsyncModel(AIMessage(content="分析完成。"))

        result = asyncio.run(
            call_model(
                {
                    "messages": [HumanMessage(content="请分析当前仓库")],
                    "llm_calls": 0,
                    "step_count": 0,
                    "pending_verification": False,
                    "pending_verification_paths": [],
                },
                model,
                "你是一个写代码 agent。",
            )
        )

        self.assertEqual(result["llm_calls"], 1)
        self.assertEqual(result["messages"][-1].content, "分析完成。")
        self.assertEqual(type(model.seen_messages[0]).__name__, "SystemMessage")
        self.assertEqual(model.seen_messages[1].content, "请分析当前仓库")

    def test_should_continue_routes_to_confirm_node_when_tool_calls_exist(self) -> None:
        """当最后一条 AIMessage 包含工具调用时，图应进入确认节点。"""
        decision = should_continue(
            {
                "messages": [
                    HumanMessage(content="列出项目结构"),
                    AIMessage(
                        content="我先查看目录。",
                        tool_calls=[
                            {
                                "name": "list_files",
                                "args": {"path": "."},
                                "id": "call_1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                ],
                "llm_calls": 1,
                "step_count": 1,
                "pending_verification": False,
                "pending_verification_paths": [],
            }
        )

        self.assertEqual(decision, "confirm_node")

    def test_should_continue_routes_to_verify_node_when_edit_needs_verification(self) -> None:
        """编辑后如果尚未验证，应先进入验证节点。"""
        decision = should_continue(
            {
                "messages": [
                    HumanMessage(content="总结当前实现"),
                    AIMessage(content="当前实现已经支持会话落盘。"),
                ],
                "llm_calls": 1,
                "step_count": 1,
                "pending_verification": True,
                "pending_verification_paths": ["src/code_agent/main.py"],
            }
        )

        self.assertEqual(decision, "verify_node")

    def test_should_continue_ends_when_no_tool_calls_exist(self) -> None:
        """当最后一条 AIMessage 不再请求工具且没有待验证修改时，应结束本轮执行。"""
        decision = should_continue(
            {
                "messages": [
                    HumanMessage(content="总结当前实现"),
                    AIMessage(content="当前实现已经支持会话落盘。"),
                ],
                "llm_calls": 1,
                "step_count": 1,
                "pending_verification": False,
                "pending_verification_paths": [],
            }
        )

        self.assertEqual(decision, END)

    def test_should_continue_after_verify_routes_to_tool_node(self) -> None:
        """验证节点如果产出了自动验证 tool call，应继续进入工具节点。"""
        decision = should_continue_after_verify(
            {
                "messages": [
                    AIMessage(
                        content="系统正在自动验证已修改文件。",
                        tool_calls=[
                            {
                                "name": "read_file",
                                "args": {"path": "src/code_agent/main.py"},
                                "id": "auto_verify_0",
                                "type": "tool_call",
                            }
                        ],
                    )
                ],
                "llm_calls": 0,
                "step_count": 0,
                "pending_verification": False,
                "pending_verification_paths": [],
            }
        )

        self.assertEqual(decision, "tool_node")

    def test_extract_edited_paths_collects_edit_targets(self) -> None:
        """应从编辑类工具调用中提取路径，并按原始顺序去重。"""
        paths = extract_edited_paths(
            [
                {"name": "list_files", "args": {"path": "."}},
                {"name": "write_file", "args": {"path": "a.py"}},
                {"name": "edit_file", "args": {"path": "b.py"}},
                {"name": "write_file", "args": {"path": "a.py"}},
            ]
        )

        self.assertEqual(paths, ["a.py", "b.py"])

    def test_normalize_tool_calls_rewrites_common_mcp_aliases(self) -> None:
        """常见 MCP 参数别名应在进入工具节点前归一化。"""
        tool_calls = normalize_tool_calls(
            [
                {
                    "name": "search_files",
                    "args": {"start_path": "/tmp/project", "pattern": "skill"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ]
        )

        self.assertEqual(tool_calls[0]["args"]["path"], "/tmp/project")
        self.assertNotIn("start_path", tool_calls[0]["args"])

    def test_build_verification_tool_calls_reads_back_files(self) -> None:
        """自动验证应生成回读和 Python 命令验证两层工具调用。"""
        class StubRunCommandTool:
            name = "run_command"

        tool_calls = build_verification_tool_calls(
            ["src/code_agent/main.py"],
            [StubReadTool(), StubRunCommandTool()],
        )

        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "read_file")
        self.assertEqual(tool_calls[0]["args"]["path"], "src/code_agent/main.py")
        self.assertEqual(tool_calls[1]["name"], "run_command")
        self.assertIn("python -m py_compile", tool_calls[1]["args"]["command"])

    def test_build_verification_tool_calls_handles_missing_read_tool(self) -> None:
        """没有读工具时，应返回空工具调用列表。"""
        tool_calls = build_verification_tool_calls(["a.py"], [])

        self.assertEqual(tool_calls, [])

    # --- confirm_node tests ---

    def test_should_continue_after_confirm_routes_to_tool_node(self) -> None:
        """确认节点后，若消息仍含工具调用则应进入工具节点。"""
        decision = should_continue_after_confirm(
            {
                "messages": [
                    AIMessage(
                        content="我先列目录。",
                        tool_calls=[
                            {
                                "name": "list_files",
                                "args": {"path": "."},
                                "id": "call_1",
                                "type": "tool_call",
                            }
                        ],
                    )
                ],
                "llm_calls": 1,
                "step_count": 1,
                "pending_verification": False,
                "pending_verification_paths": [],
            }
        )

        self.assertEqual(decision, "tool_node")

    def test_should_continue_after_confirm_routes_to_llm_call(self) -> None:
        """确认节点后，若消息不含工具调用则应回到模型。"""
        decision = should_continue_after_confirm(
            {
                "messages": [
                    AIMessage(content="用户拒绝了操作，请重试。"),
                ],
                "llm_calls": 0,
                "step_count": 0,
                "pending_verification": False,
                "pending_verification_paths": [],
            }
        )

        self.assertEqual(decision, "llm_call")

    def test_confirm_node_passes_without_callback(self) -> None:
        """never 模式下，确认节点应直接放行。"""
        confirm_node = build_confirm_node(confirm_mode="never")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"path": "a.py", "content": "x=1"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }

        result = confirm_node(state)

        self.assertEqual(result["messages"], [])

    def test_confirm_node_passes_readonly_tools(self) -> None:
        """只读工具调用不需要确认，应直接放行。"""
        confirm_node = build_confirm_node(confirm_mode="task")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我先看看目录结构。",
                    tool_calls=[
                        {
                            "name": "list_files",
                            "args": {"path": "."},
                            "id": "call_1",
                            "type": "tool_call",
                        },
                        {
                            "name": "read_file",
                            "args": {"path": "README.md"},
                            "id": "call_2",
                            "type": "tool_call",
                        },
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }
        result = confirm_node(state)

        self.assertEqual(result["messages"], [])

    def test_confirm_node_approves_all(self) -> None:
        """用户确认后，确认节点应放行。"""
        confirm_node = build_confirm_node(confirm_mode="task")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"path": "a.py", "content": "x=1"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }

        from unittest.mock import patch
        with patch("sys.stdin") as mock_stdin, patch("builtins.input", return_value="y"):
            mock_stdin.isatty.return_value = True
            result = confirm_node(state)

        self.assertEqual(result["messages"], [])

    def test_confirm_node_denies_all(self) -> None:
        """用户拒绝后，确认节点应注入拒绝消息并清除待执行的工具调用。"""
        confirm_node = build_confirm_node(confirm_mode="task")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件和执行命令。",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"path": "a.py", "content": "x=1"},
                            "id": "call_1",
                            "type": "tool_call",
                        },
                        {
                            "name": "run_command",
                            "args": {"command": "ls"},
                            "id": "call_2",
                            "type": "tool_call",
                        },
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }

        from unittest.mock import patch
        with patch("sys.stdin") as mock_stdin, patch("builtins.input", return_value="n"):
            mock_stdin.isatty.return_value = True
            result = confirm_node(state)

        # Should have ToolMessages for both rejected calls + one AIMessage
        messages = result["messages"]
        self.assertEqual(len(messages), 3)
        tool_messages = [m for m in messages if m.__class__.__name__ == "ToolMessage"]
        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        self.assertEqual(len(tool_messages), 2)
        self.assertEqual(len(ai_messages), 1)
        self.assertIn("write_file", tool_messages[0].content)
        self.assertIn("run_command", tool_messages[1].content)
        self.assertFalse(ai_messages[0].tool_calls)

    def test_confirm_node_skips_auto_verify_tool_calls(self) -> None:
        """自动验证工具调用不应触发确认。"""
        confirm_node = build_confirm_node(confirm_mode="task")
        state: dict = {
            "messages": [
                AIMessage(
                    content="系统正在自动验证已修改文件。",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"path": "main.py"},
                            "id": "auto_verify_read_0",
                            "type": "tool_call",
                        },
                        {
                            "name": "run_command",
                            "args": {"command": "python -m py_compile main.py"},
                            "id": "auto_verify_command",
                            "type": "tool_call",
                        },
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }

        result = confirm_node(state)

        self.assertEqual(result["messages"], [])

    def test_tool_calls_need_confirmation_detects_write_operations(self) -> None:
        """写操作和命令执行应被识别为需要确认。"""
        self.assertTrue(
            _tool_calls_need_confirmation(
                [
                    {
                        "name": "write_file",
                        "args": {"path": "a.py", "content": "x"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ]
            )
        )
        self.assertTrue(
            _tool_calls_need_confirmation(
                [
                    {
                        "name": "run_command",
                        "args": {"command": "ls"},
                        "id": "call_2",
                        "type": "tool_call",
                    }
                ]
            )
        )

    def test_tool_calls_need_confirmation_ignores_readonly(self) -> None:
        """只读工具调用不应被识别为需要确认。"""
        self.assertFalse(
            _tool_calls_need_confirmation(
                [
                    {
                        "name": "list_files",
                        "args": {"path": "."},
                        "id": "call_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "read_file",
                        "args": {"path": "README.md"},
                        "id": "call_2",
                        "type": "tool_call",
                    },
                    {
                        "name": "search_text",
                        "args": {"query": "hello"},
                        "id": "call_3",
                        "type": "tool_call",
                    },
                ]
            )
        )

    # --- step_count and loop detection tests ---

    def test_should_continue_ends_when_step_count_exceeds_max(self) -> None:
        """当步数达到最大限制时，应强制结束。"""
        decision = should_continue(
            {
                "messages": [
                    HumanMessage(content="继续"),
                    AIMessage(
                        content="我再试一次。",
                        tool_calls=[
                            {
                                "name": "read_file",
                                "args": {"path": "a.py"},
                                "id": "call_1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                ],
                "llm_calls": MAX_STEPS,
                "step_count": MAX_STEPS,
                "pending_verification": False,
                "pending_verification_paths": [],
            }
        )

        self.assertEqual(decision, END)

    def test_should_continue_ends_on_repeated_tool_calls(self) -> None:
        """当检测到连续重复工具调用时，应强制结束。"""
        repeated_tc = {
            "name": "read_file",
            "args": {"path": "a.py"},
            "id": "call_1",
            "type": "tool_call",
        }
        decision = should_continue(
            {
                "messages": [
                    HumanMessage(content="读取文件"),
                    AIMessage(content="", tool_calls=[repeated_tc]),
                    AIMessage(content="", tool_calls=[repeated_tc]),
                    AIMessage(content="", tool_calls=[repeated_tc]),
                ],
                "llm_calls": 3,
                "step_count": 3,
                "pending_verification": False,
                "pending_verification_paths": [],
            }
        )

        self.assertEqual(decision, END)

    def test_should_continue_allows_non_repeated_tool_calls(self) -> None:
        """非重复的工具调用不应被死循环检测拦截。"""
        decision = should_continue(
            {
                "messages": [
                    HumanMessage(content="读取文件"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "read_file",
                                "args": {"path": "a.py"},
                                "id": "call_1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "read_file",
                                "args": {"path": "b.py"},
                                "id": "call_2",
                                "type": "tool_call",
                            }
                        ],
                    ),
                ],
                "llm_calls": 2,
                "step_count": 2,
                "pending_verification": False,
                "pending_verification_paths": [],
            }
        )

        self.assertEqual(decision, "confirm_node")

    def test_detect_repeated_calls_returns_none_for_no_loop(self) -> None:
        """没有重复调用时，detect_repeated_calls 应返回 None。"""
        result = detect_repeated_calls(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"path": "a.py"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
            ]
        )

        self.assertIsNone(result)

    def test_detect_repeated_calls_detects_loop(self) -> None:
        """连续 3 次相同工具调用应被检测为死循环。"""
        repeated_tc = {
            "name": "read_file",
            "args": {"path": "a.py"},
            "id": "call_1",
            "type": "tool_call",
        }
        result = detect_repeated_calls(
            [
                AIMessage(content="", tool_calls=[repeated_tc]),
                AIMessage(content="", tool_calls=[repeated_tc]),
                AIMessage(content="", tool_calls=[repeated_tc]),
            ]
        )

        self.assertIsNotNone(result)
        self.assertIn("read_file", result)

    def test_detect_repeated_calls_ignores_auto_verify(self) -> None:
        """自动验证工具调用不应参与死循环检测。"""
        verify_tc = {
            "name": "read_file",
            "args": {"path": "a.py"},
            "id": "auto_verify_read_0",
            "type": "tool_call",
        }
        result = detect_repeated_calls(
            [
                AIMessage(content="", tool_calls=[verify_tc]),
                AIMessage(content="", tool_calls=[verify_tc]),
                AIMessage(content="", tool_calls=[verify_tc]),
            ]
        )

        self.assertIsNone(result)

    # --- readonly skill tests ---

    def test_confirm_node_rejects_write_in_readonly_skill(self) -> None:
        """只读 skill 下，写操作应被自动拒绝。"""
        from code_agent.skills import Skill

        readonly_skill = Skill(
            name="test-readonly",
            description="test",
            prompt_fragment="test",
            readonly=True,
        )
        confirm_node = build_confirm_node(confirm_mode="never", skill=readonly_skill)
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"path": "a.py", "content": "x=1"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }

        result = confirm_node(state)

        messages = result["messages"]
        tool_messages = [m for m in messages if m.__class__.__name__ == "ToolMessage"]
        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(len(ai_messages), 1)
        self.assertIn("只读模式", ai_messages[0].content)

    def test_confirm_node_allows_readonly_tools_in_readonly_skill(self) -> None:
        """只读 skill 下，只读工具调用应正常放行。"""
        from code_agent.skills import Skill

        readonly_skill = Skill(
            name="test-readonly",
            description="test",
            prompt_fragment="test",
            readonly=True,
        )
        confirm_node = build_confirm_node(confirm_mode="never", skill=readonly_skill)
        state: dict = {
            "messages": [
                AIMessage(
                    content="我先看看目录。",
                    tool_calls=[
                        {
                            "name": "list_files",
                            "args": {"path": "."},
                            "id": "call_1",
                            "type": "tool_call",
                        },
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }

        result = confirm_node(state)

        self.assertEqual(result["messages"], [])

    def test_confirm_node_no_skill_behaves_as_before(self) -> None:
        """没有 skill 时，confirm_node 应和之前一样工作。"""
        confirm_node = build_confirm_node(confirm_mode="never", skill=None)
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"path": "a.py", "content": "x=1"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }

        result = confirm_node(state)

        self.assertEqual(result["messages"], [])

    # --- approval mode tests ---

    def test_never_mode_passes_all(self) -> None:
        """never 模式下所有操作直接放行。"""
        confirm_node = build_confirm_node(confirm_mode="never")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {"name": "write_file", "args": {"path": "a.py", "content": "x=1"}, "id": "call_1", "type": "tool_call"},
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }
        result = confirm_node(state)
        self.assertEqual(result["messages"], [])

    def test_auto_mode_passes_write_file(self) -> None:
        """auto 模式下写文件类操作自动放行。"""
        confirm_node = build_confirm_node(confirm_mode="auto")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {"name": "write_file", "args": {"path": "a.py", "content": "x=1"}, "id": "call_1", "type": "tool_call"},
                        {"name": "replace_in_file", "args": {"path": "b.py", "old": "a", "new": "b"}, "id": "call_2", "type": "tool_call"},
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }
        result = confirm_node(state)
        self.assertEqual(result["messages"], [])

    def test_auto_mode_passes_safe_run_command(self) -> None:
        """auto 模式下安全命令自动放行。"""
        confirm_node = build_confirm_node(confirm_mode="auto")
        state: dict = {
            "messages": [
                AIMessage(
                    content="运行测试。",
                    tool_calls=[
                        {"name": "run_command", "args": {"command": "python -m pytest"}, "id": "call_1", "type": "tool_call"},
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }
        result = confirm_node(state)
        self.assertEqual(result["messages"], [])

    def test_auto_mode_confirms_dangerous_run_command(self) -> None:
        """auto 模式下危险命令需确认。"""
        from unittest.mock import patch
        confirm_node = build_confirm_node(confirm_mode="auto")
        state: dict = {
            "messages": [
                AIMessage(
                    content="删除文件。",
                    tool_calls=[
                        {"name": "run_command", "args": {"command": "rm temp.txt"}, "id": "call_1", "type": "tool_call"},
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }
        with patch("sys.stdin") as mock_stdin, patch("builtins.input", return_value="n"):
            mock_stdin.isatty.return_value = True
            result = confirm_node(state)
        tool_messages = [m for m in result["messages"] if m.__class__.__name__ == "ToolMessage"]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("run_command", tool_messages[0].content)

    def test_file_mode_confirms_write_file(self) -> None:
        """file 模式下写文件需确认。"""
        from unittest.mock import patch
        confirm_node = build_confirm_node(confirm_mode="file")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {"name": "write_file", "args": {"path": "a.py", "content": "x=1"}, "id": "call_1", "type": "tool_call"},
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }
        with patch("sys.stdin") as mock_stdin, patch("builtins.input", return_value="y"):
            mock_stdin.isatty.return_value = True
            result = confirm_node(state)
        self.assertEqual(result["messages"], [])

    def test_file_mode_passes_safe_run_command(self) -> None:
        """file 模式下安全命令自动放行。"""
        confirm_node = build_confirm_node(confirm_mode="file")
        state: dict = {
            "messages": [
                AIMessage(
                    content="运行测试。",
                    tool_calls=[
                        {"name": "run_command", "args": {"command": "python -m pytest"}, "id": "call_1", "type": "tool_call"},
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }
        result = confirm_node(state)
        self.assertEqual(result["messages"], [])

    def test_task_mode_auto_approves_after_first_confirmation(self) -> None:
        """task 模式下，confirm_approved=True 时后续工具调用自动放行。"""
        confirm_node = build_confirm_node(confirm_mode="task")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {"name": "write_file", "args": {"path": "b.py", "content": "y=2"}, "id": "call_2", "type": "tool_call"},
                    ],
                )
            ],
            "llm_calls": 2,
            "step_count": 2,
            "pending_verification": False,
            "pending_verification_paths": [],
            "confirm_approved": True,
        }
        result = confirm_node(state)
        self.assertEqual(result["messages"], [])

    def test_task_mode_sets_confirm_approved_on_approval(self) -> None:
        """task 模式下，用户确认后应返回 confirm_approved=True。"""
        from unittest.mock import patch
        confirm_node = build_confirm_node(confirm_mode="task")
        state: dict = {
            "messages": [
                AIMessage(
                    content="我来写文件。",
                    tool_calls=[
                        {"name": "write_file", "args": {"path": "a.py", "content": "x=1"}, "id": "call_1", "type": "tool_call"},
                    ],
                )
            ],
            "llm_calls": 1,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
        }
        with patch("sys.stdin") as mock_stdin, patch("builtins.input", return_value="y"):
            mock_stdin.isatty.return_value = True
            result = confirm_node(state)
        self.assertTrue(result.get("confirm_approved"))

    # --- error recovery tests ---

    def test_llm_call_node_recovers_from_model_error(self) -> None:
        """模型调用异常时，应返回错误消息而非崩溃。"""

        class FailingModel:
            async def ainvoke(self, input):
                raise RuntimeError("API rate limit exceeded")

            def bind_tools(self, tools):
                return self

        from langchain_core.tools import tool as lc_tool

        @lc_tool
        def dummy_tool(query: str) -> str:
            """A dummy tool for testing."""
            return "ok"

        graph = build_graph(
            model=FailingModel(),
            tools=[dummy_tool],
            system_prompt="test",
        )

        result = asyncio.run(
            graph.ainvoke(
                {
                    "messages": [HumanMessage(content="hello")],
                    "llm_calls": 0,
                    "step_count": 0,
                    "pending_verification": False,
                    "pending_verification_paths": [],
                }
            )
        )

        last_message = result["messages"][-1]
        self.assertIsInstance(last_message, AIMessage)
        self.assertIn("模型调用失败", last_message.content)

    def test_tool_node_handles_tool_error_gracefully(self) -> None:
        """工具执行异常时，handle_tool_errors 应将错误转为 ToolMessage。"""

        class SimpleModel:
            def __init__(self):
                self.call_count = 0

            async def ainvoke(self, input):
                self.call_count += 1
                if self.call_count == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "failing_tool",
                                "args": {"x": "1"},
                                "id": "call_1",
                                "type": "tool_call",
                            }
                        ],
                    )
                return AIMessage(content="已处理错误。")

            def bind_tools(self, tools):
                return self

        from langchain_core.tools import tool as lc_tool

        @lc_tool
        def failing_tool(x: str) -> str:
            """A tool that always fails."""
            raise ValueError("intentional failure")

        graph = build_graph(
            model=SimpleModel(),
            tools=[failing_tool],
            system_prompt="test",
        )

        result = asyncio.run(
            graph.ainvoke(
                {
                    "messages": [HumanMessage(content="test")],
                    "llm_calls": 0,
                    "step_count": 0,
                    "pending_verification": False,
                    "pending_verification_paths": [],
                }
            )
        )

        tool_messages = [
            m for m in result["messages"]
            if m.__class__.__name__ == "ToolMessage"
        ]
        self.assertTrue(len(tool_messages) > 0)
        self.assertIn("intentional failure", tool_messages[0].content)

    # --- token usage tests ---

    def test_try_extract_exact_from_usage_metadata(self) -> None:
        """验证从 usage_metadata（流式模式）中提取精确 token 用量。"""
        msg = AIMessage(
            content="hello",
            usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        )
        self.assertEqual(_try_extract_exact_usage(msg), 150)

    def test_try_extract_exact_from_usage_metadata_no_total(self) -> None:
        """验证 usage_metadata 中 total_tokens=0 时从 input+output 计算。"""
        msg = AIMessage(
            content="hello",
            usage_metadata={"input_tokens": 80, "output_tokens": 40, "total_tokens": 0},
        )
        self.assertEqual(_try_extract_exact_usage(msg), 120)

    def test_try_extract_exact_from_openai_format(self) -> None:
        """验证从 OpenAI 格式的 response_metadata 中提取精确 token 用量。"""
        msg = AIMessage(
            content="hello",
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                }
            },
        )
        self.assertEqual(_try_extract_exact_usage(msg), 150)

    def test_try_extract_exact_from_anthropic_format(self) -> None:
        """验证从 Anthropic 格式的 response_metadata 中提取精确 token 用量。"""
        msg = AIMessage(
            content="hello",
            response_metadata={
                "usage": {
                    "input_tokens": 80,
                    "output_tokens": 40,
                }
            },
        )
        self.assertEqual(_try_extract_exact_usage(msg), 120)

    def test_try_extract_exact_no_metadata(self) -> None:
        """验证无 metadata 时精确提取返回 0。"""
        msg = AIMessage(content="hello")
        self.assertEqual(_try_extract_exact_usage(msg), 0)

    def test_estimate_token_usage_with_exact(self) -> None:
        """验证有精确值时 _estimate_token_usage 优先使用。"""
        msg = AIMessage(
            content="hello",
            usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        )
        self.assertEqual(_estimate_token_usage([], msg), 150)

    def test_estimate_token_usage_fallback_to_chars(self) -> None:
        """验证无精确值时 _estimate_token_usage 基于字符估算。"""
        from langchain_core.messages import HumanMessage
        messages = [HumanMessage(content="hello world")]
        response = AIMessage(content="hi there")
        result = _estimate_token_usage(messages, response)
        self.assertGreater(result, 0)

    # --- verification message compression tests ---

    def test_summarize_read_result_short_content(self) -> None:
        """短内容不压缩。"""
        content = "line1\nline2\nline3"
        self.assertEqual(_summarize_read_result(content), content)

    def test_summarize_read_result_long_content(self) -> None:
        """长内容压缩为摘要。"""
        lines = [f"line {i}" for i in range(50)]
        content = "\n".join(lines)
        result = _summarize_read_result(content)
        self.assertIn("共 50 行", result)
        self.assertIn("已省略", result)
        self.assertLess(len(result), len(content))

    def test_summarize_command_result_short(self) -> None:
        """短命令输出不压缩。"""
        content = "exit_code=0"
        self.assertEqual(_summarize_command_result(content), content)

    def test_summarize_command_result_long(self) -> None:
        """长命令输出压缩为摘要。"""
        content = "exit_code=0\nstdout:\n" + "x" * 5000
        result = _summarize_command_result(content)
        self.assertIn("exit_code=0", result)
        self.assertIn("已省略", result)
        self.assertLess(len(result), len(content))

    def test_compress_verification_messages_preserves_normal(self) -> None:
        """普通 ToolMessage 不被压缩。"""
        messages = [
            HumanMessage(content="hi"),
            ToolMessage(content="result", tool_call_id="call_1", name="read_file"),
        ]
        result = _ingest_tool_messages(messages)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1].content, "result")

    def test_compress_verification_messages_compresses_verify(self) -> None:
        """验证阶段的 ToolMessage 被压缩。"""
        long_content = "\n".join(f"line {i}" for i in range(50))
        messages = [
            HumanMessage(content="hi"),
            ToolMessage(content=long_content, tool_call_id="auto_verify_read_0", name="read_file"),
            ToolMessage(content="exit_code=0\nstdout:\n" + "x" * 5000, tool_call_id="auto_verify_command", name="run_command"),
        ]
        result = _ingest_tool_messages(messages)
        self.assertEqual(len(result), 3)
        self.assertIn("共 50 行", result[1].content)
        self.assertIn("已省略", result[2].content)


class ProjectContextTest(unittest.TestCase):
    def test_scan_python_project(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "my-app"\ndependencies = ["flask", "requests"]\n',
                encoding="utf-8",
            )
            result = _scan_project_context(root)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn("Python", result)
        self.assertIn("my-app", result)
        self.assertIn("flask", result)

    def test_scan_js_project(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "package.json").write_text(
                json.dumps({"name": "web-app", "dependencies": {"react": "^18", "next": "^14"}}),
                encoding="utf-8",
            )
            result = _scan_project_context(root)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn("JavaScript/TypeScript", result)
        self.assertIn("web-app", result)
        self.assertIn("react", result)

    def test_scan_go_project(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "go.mod").write_text("module github.com/user/project\n\ngo 1.22\n", encoding="utf-8")
            result = _scan_project_context(root)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn("Go", result)
        self.assertIn("github.com/user/project", result)

    def test_scan_no_project_files(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "readme.txt").write_text("hello", encoding="utf-8")
            result = _scan_project_context(root)

        self.assertIsNone(result)

    def test_build_system_prompt_with_project_context(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "test-project"\n', encoding="utf-8"
            )
            prompt = build_system_prompt("local", workspace_root=root)

        self.assertIn("test-project", prompt)
        self.assertIn("Project context", prompt)

    def test_build_system_prompt_without_project_context(self) -> None:
        prompt = build_system_prompt("local")
        self.assertNotIn("Project context", prompt)

    def test_build_system_prompt_with_skill_and_project(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "combo"\n', encoding="utf-8"
            )
            prompt = build_system_prompt(
                "local",
                skill_prompt="Be careful with Python.",
                workspace_root=root,
            )

        self.assertIn("combo", prompt)
        self.assertIn("Be careful with Python", prompt)

    def test_build_system_prompt_lists_available_skills(self) -> None:
        prompt = build_system_prompt("local", active_skill_name=None)
        self.assertIn("Available Skills", prompt)
        self.assertIn("python-edit", prompt)
        self.assertIn("repo-review", prompt)

    def test_build_system_prompt_marks_active_skill(self) -> None:
        prompt = build_system_prompt("local", active_skill_name="repo-review")
        self.assertIn("(已激活)", prompt)

    def test_create_plan_tool_exists(self) -> None:
        """create_plan 工具应存在于 workspace tools 列表中。"""
        from code_agent.tools import create_workspace_tools
        tools = create_workspace_tools(Path("."))
        names = [t.name for t in tools]
        self.assertIn("create_plan", names)

    def test_create_plan_returns_confirmation(self) -> None:
        """create_plan 工具应返回确认消息。"""
        from code_agent.tools import create_workspace_tools
        tools = create_workspace_tools(Path("."))
        plan_tool = next(t for t in tools if t.name == "create_plan")
        result = plan_tool.invoke({"steps": ["读取文件", "修改代码", "运行测试"]})
        self.assertIn("3 步", result)
        self.assertIn("读取文件", result)

    def test_create_plan_rejects_empty(self) -> None:
        """create_plan 工具应拒绝空计划。"""
        from code_agent.tools import create_workspace_tools
        tools = create_workspace_tools(Path("."))
        plan_tool = next(t for t in tools if t.name == "create_plan")
        result = plan_tool.invoke({"steps": []})
        self.assertIn("不能为空", result)

    def test_post_tool_node_extracts_create_plan(self) -> None:
        """post_tool_node 应从 create_plan 工具调用中提取计划到状态。"""
        tool_calls = [{"name": "create_plan", "args": {"steps": ["step1", "step2", "step3"]}, "id": "tc1", "type": "tool_call"}]
        plan, current_step = _extract_plan_from_tool_calls(tool_calls, [], 0)
        self.assertEqual(plan, ["step1", "step2", "step3"])
        self.assertEqual(current_step, 0)

    def test_post_tool_node_increments_current_step(self) -> None:
        """post_tool_node 应在执行非 create_plan 工具后递增 current_step。"""
        tool_calls = [{"name": "read_file", "args": {"path": "/tmp/a.py"}, "id": "tc1", "type": "tool_call"}]
        plan, current_step = _extract_plan_from_tool_calls(tool_calls, ["step1", "step2", "step3"], 0)
        self.assertEqual(plan, ["step1", "step2", "step3"])
        self.assertEqual(current_step, 1)

    def test_post_tool_node_clears_completed_plan(self) -> None:
        """post_tool_node 应在所有步骤完成后清空计划。"""
        tool_calls = [{"name": "read_file", "args": {"path": "/tmp/a.py"}, "id": "tc1", "type": "tool_call"}]
        plan, current_step = _extract_plan_from_tool_calls(tool_calls, ["step1", "step2"], 2)
        self.assertEqual(plan, [])
        self.assertEqual(current_step, 0)

    def test_create_plan_replaces_existing_plan(self) -> None:
        """create_plan 应替换已有计划并重置 current_step。"""
        tool_calls = [{"name": "create_plan", "args": {"steps": ["new1", "new2"]}, "id": "tc1", "type": "tool_call"}]
        plan, current_step = _extract_plan_from_tool_calls(tool_calls, ["old1", "old2", "old3"], 2)
        self.assertEqual(plan, ["new1", "new2"])
        self.assertEqual(current_step, 0)

    def test_call_model_injects_plan_context(self) -> None:
        """call_model 应在消息中注入当前执行计划上下文。"""
        response = AIMessage(content="执行中")
        model = StubAsyncModel(response)
        state: AgentState = {
            "messages": [HumanMessage(content="重构模块")],
            "llm_calls": 0,
            "token_usage": 0,
            "step_count": 1,
            "pending_verification": False,
            "pending_verification_paths": [],
            "todo_list": [],
            "plan": ["读取文件", "修改代码", "运行测试"],
            "current_step": 1,
        }
        result = asyncio.run(call_model(state, model, "test prompt"))
        self.assertIn("执行计划", str(model.seen_messages))
        self.assertIn("修改代码", str(model.seen_messages))
        self.assertIn("当前", str(model.seen_messages))


if __name__ == "__main__":
    unittest.main()
