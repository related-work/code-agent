from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from code_agent.main import (
    LLMStreamPrinter,
    _handle_compact_command,
    _handle_delete_session_command,
    _handle_reset_command,
    _handle_session_command,
    _handle_skill_command,
    _message_to_events,
    _normalize_skill_name,
    _print_message_trace,
    build_runtime_graph,
    build_parser,
    run_agent_turn,
    run_chat_loop,
)
from code_agent.session_store import SessionStore


class StubGraph:
    """模拟图调用结果，验证入口层是否正确维护会话历史。"""

    async def astream(self, state, stream_mode="updates"):
        """按节点增量返回更新，模拟 LangGraph 的更新流。"""
        _ = stream_mode
        messages = state["messages"]
        yield {
            "llm_call": {
                "messages": [AIMessage(content=f"已收到: {messages[-1].content}")],
                "llm_calls": 1,
                "token_usage": 100,
            }
        }


def stub_graph_builder():
    """构造一个忽略 skill 的假图，供对话循环测试使用。"""
    return StubGraph()


class MainTest(unittest.TestCase):
    def test_run_agent_turn_keeps_history(self) -> None:
        """验证单轮执行函数会把历史消息继续传给下一轮。"""
        graph = StubGraph()
        history = [HumanMessage(content="第一轮问题"), AIMessage(content="第一轮回答")]

        next_history, final_message, llm_calls, token_usage, turn_events = run_agent_turn(graph, history, "第二轮问题")

        self.assertEqual(llm_calls, 1)
        self.assertEqual(final_message.content, "已收到: 第二轮问题")
        self.assertEqual(turn_events, [])
        self.assertEqual(len(next_history), 4)
        self.assertEqual(next_history[0].content, "第一轮问题")
        self.assertEqual(next_history[1].content, "第一轮回答")
        self.assertEqual(next_history[2].content, "第二轮问题")

    def test_print_message_trace_shows_tool_activity(self) -> None:
        """验证入口层会打印工具调用和工具结果摘要。"""
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            _print_message_trace(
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
            )
            _print_message_trace(
                ToolMessage(content="README.md\nsrc/\ntests/", tool_call_id="call_1", name="list_files")
            )

        output = stdout.getvalue()
        self.assertIn("[工具调用]", output)
        self.assertIn("name: list_files", output)
        self.assertIn("[工具结果]", output)
        self.assertIn("README.md", output)

    def test_print_message_trace_supports_non_string_tool_result(self) -> None:
        """验证工具结果即使是列表或字典也能稳定打印摘要。"""
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            _print_message_trace(
                ToolMessage(
                    content=["/home/hxq/llm/code-agent"],
                    tool_call_id="call_2",
                    name="list_allowed_directories",
                )
            )

        output = stdout.getvalue()
        self.assertIn("list_allowed_directories", output)
        self.assertIn("/home/hxq/llm/code-agent", output)

    def test_print_message_trace_marks_verification_events(self) -> None:
        """自动验证阶段的工具调用和结果应使用单独标签。"""
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            _print_message_trace(
                AIMessage(
                    content="系统正在自动验证已修改文件。",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"path": "main.py"},
                            "id": "auto_verify_read_0",
                            "type": "tool_call",
                        }
                    ],
                )
            )
            _print_message_trace(
                ToolMessage(
                    content="READ:main.py",
                    tool_call_id="auto_verify_read_0",
                    name="read_file",
                )
            )

        output = stdout.getvalue()
        self.assertIn("[自动验证]", output)
        self.assertIn("[验证结果]", output)

    def test_message_to_events_marks_verification(self) -> None:
        """事件落盘前应能区分普通工具事件和自动验证事件。"""
        call_events = _message_to_events(
            AIMessage(
                content="系统正在自动验证已修改文件。",
                tool_calls=[
                    {
                        "name": "run_command",
                        "args": {"command": "python -m py_compile main.py"},
                        "id": "auto_verify_command",
                        "type": "tool_call",
                    }
                ],
            )
        )
        result_events = _message_to_events(
            ToolMessage(
                content="exit_code=0",
                tool_call_id="auto_verify_command",
                name="run_command",
            )
        )

        self.assertTrue(call_events[0]["verification"])
        self.assertTrue(result_events[0]["verification"])

    def test_run_chat_loop_loads_and_saves_history(self) -> None:
        """验证对话入口会加载已有历史，并在新一轮结束后落盘最新历史。"""
        with TemporaryDirectory() as tmp_dir:
            from code_agent.skills import SkillManager
            session_store = SessionStore(Path(tmp_dir), "project-a")
            initial_history = [
                HumanMessage(content="第一轮问题"),
                AIMessage(content="第一轮回答"),
            ]
            session_store.save_session(initial_history, [{"kind": "tool_call", "name": "list_files"}])

            next_history = [
                *initial_history,
                HumanMessage(content="第二轮问题"),
                AIMessage(content="第二轮回答"),
            ]
            next_events = [
                {
                    "kind": "tool_result",
                    "name": "read_file",
                    "tool_call_id": "call_2",
                    "content_summary": "ok",
                    "verification": False,
                }
            ]
            skill_manager = SkillManager()
            stdout = io.StringIO()
            with (
                redirect_stdout(stdout),
                patch("code_agent.main.PromptSession", return_value=object()),
                patch("code_agent.main._read_user_input", side_effect=["第二轮问题", "/quit"]),
                patch(
                    "code_agent.main.run_agent_turn",
                    return_value=(next_history, AIMessage(content="第二轮回答"), 1, 500, next_events),
                ),
            ):
                run_chat_loop(stub_graph_builder, LLMStreamPrinter(), session_store, skill_manager)

            restored_history = session_store.load_history()
            restored_events = session_store.load_events()
            self.assertEqual(len(restored_history), 4)
            self.assertEqual(restored_history[-1].content, "第二轮回答")
            self.assertEqual(len(restored_events), 2)
            self.assertEqual(restored_events[-1]["name"], "read_file")

            output = stdout.getvalue()
            self.assertIn("已加载历史对话：2 条消息", output)
            self.assertIn("session_id=project-a", output)
            self.assertIn("session_path=", output)
            self.assertIn("active_skill=none", output)
            self.assertIn("event_count=1", output)

    def test_build_parser_accepts_session_id(self) -> None:
        """命令行参数解析应支持显式指定会话标识。"""
        parser = build_parser()
        args = parser.parse_args(["--session-id", "feature-edit", "--skill", "python-edit"])
        self.assertEqual(args.session_id, "feature-edit")
        self.assertEqual(args.skill, "python-edit")

    def test_normalize_skill_name_supports_none_and_known_skills(self) -> None:
        """skill 名称归一化应支持关闭 skill，并拦截未知 skill。"""
        self.assertIsNone(_normalize_skill_name("none"))
        self.assertEqual(_normalize_skill_name("python-edit"), "python-edit")
        with self.assertRaises(ValueError):
            _normalize_skill_name("unknown-skill")

    def test_handle_session_command_shows_current_session(self) -> None:
        """输入 /session 时，应打印会话列表并进入交互选择，回车取消则不切换。"""
        with TemporaryDirectory() as tmp_dir:
            session_store = SessionStore(Path(tmp_dir), "repo-review")
            session_store.save_history([HumanMessage(content="你好")])

            stdout = io.StringIO()
            with redirect_stdout(stdout), patch("builtins.input", return_value=""):
                next_store, history, events, next_skill, handled = _handle_session_command(
                    "/session",
                    session_store,
                    None,
                )

            self.assertTrue(handled)
            self.assertEqual(next_store.session_id, "repo-review")
            self.assertEqual(len(history), 1)
            self.assertEqual(events, [])
            self.assertIsNone(next_skill)
            output = stdout.getvalue()
            self.assertIn("session_id=repo-review", output)
            self.assertIn("repo-review", output)

    def test_handle_session_command_lists_sessions(self) -> None:
        """输入 /session --list 时，应列出已有会话但不切换当前会话。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            current_store = SessionStore(workspace, "default")
            current_store.save_history([HumanMessage(content="当前会话")])
            SessionStore(workspace, "repo-review").save_history([HumanMessage(content="另一个会话")])

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                next_store, history, events, next_skill, handled = _handle_session_command(
                    "/session --list",
                    current_store,
                    None,
                )

            self.assertTrue(handled)
            self.assertEqual(next_store.session_id, "default")
            self.assertEqual(len(history), 1)
            self.assertEqual(events, [])
            self.assertIsNone(next_skill)
            output = stdout.getvalue()
            self.assertIn("default", output)
            self.assertIn("repo-review", output)
            self.assertIn("session_id=default", output)

    def test_handle_session_command_switches_to_another_session(self) -> None:
        """输入 /session <id> 时，应切换到目标会话并加载其历史。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            current_store = SessionStore(workspace, "default")
            target_store = SessionStore(workspace, "feature-edit")
            target_store.save_session([HumanMessage(content="切换后的历史")], [], "python-edit")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                next_store, history, events, next_skill, handled = _handle_session_command(
                    "/session feature-edit",
                    current_store,
                    None,
                )

            self.assertTrue(handled)
            self.assertEqual(next_store.session_id, "feature-edit")
            self.assertEqual(len(history), 1)
            self.assertEqual(events, [])
            self.assertEqual(next_skill, "python-edit")
            self.assertEqual(history[0].content, "切换后的历史")
            output = stdout.getvalue()
            self.assertIn("已切换会话到: feature-edit", output)
            self.assertIn("已加载该会话的历史消息：1 条。", output)
            self.assertIn("active_skill=python-edit", output)

    def test_handle_session_command_switches_to_new_empty_session(self) -> None:
        """切换到尚未存在的会话时，应明确提示这是一个新会话。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            current_store = SessionStore(workspace, "default")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                next_store, history, events, next_skill, handled = _handle_session_command(
                    "/session fresh-start",
                    current_store,
                    None,
                )

            self.assertTrue(handled)
            self.assertEqual(next_store.session_id, "fresh-start")
            self.assertEqual(history, [])
            self.assertEqual(events, [])
            self.assertIsNone(next_skill)
            output = stdout.getvalue()
            self.assertIn("已切换会话到: fresh-start", output)
            self.assertIn("这是一个新会话，当前还没有历史消息。", output)

    def test_handle_session_command_switches_by_number(self) -> None:
        """输入 /session <编号> 时，应按编号切换到对应会话。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            SessionStore(workspace, "alpha").save_history([HumanMessage(content="会话A")])
            SessionStore(workspace, "beta").save_history([HumanMessage(content="会话B")])

            current_store = SessionStore(workspace, "alpha")
            sessions = current_store.list_sessions()
            target_id = sessions[0]["session_id"]

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                next_store, history, events, next_skill, handled = _handle_session_command(
                    "/session 1",
                    current_store,
                    None,
                )

            self.assertTrue(handled)
            self.assertEqual(next_store.session_id, target_id)

    def test_handle_session_command_invalid_number(self) -> None:
        """输入 /session <无效编号> 时，应提示无效且不切换。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            SessionStore(workspace, "alpha").save_history([HumanMessage(content="会话A")])

            current_store = SessionStore(workspace, "alpha")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                next_store, history, events, next_skill, handled = _handle_session_command(
                    "/session 99",
                    current_store,
                    None,
                )

            self.assertTrue(handled)
            self.assertEqual(next_store.session_id, "alpha")
            self.assertIn("无效编号", stdout.getvalue())

    def test_handle_session_command_pick_interactive(self) -> None:
        """输入 /session --pick 时，应交互式选择会话。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            SessionStore(workspace, "alpha").save_history([HumanMessage(content="会话A")])
            SessionStore(workspace, "beta").save_history([HumanMessage(content="会话B")])

            current_store = SessionStore(workspace, "alpha")
            stdout = io.StringIO()
            with redirect_stdout(stdout), patch("builtins.input", return_value="1"):
                next_store, history, events, next_skill, handled = _handle_session_command(
                    "/session --pick",
                    current_store,
                    None,
                )

            self.assertTrue(handled)
            sessions = current_store.list_sessions()
            expected_id = sessions[0]["session_id"]
            self.assertEqual(next_store.session_id, expected_id)

    def test_handle_session_command_pick_cancel(self) -> None:
        """输入 /session --pick 后直接回车，应取消选择。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            SessionStore(workspace, "alpha").save_history([HumanMessage(content="会话A")])

            current_store = SessionStore(workspace, "alpha")
            stdout = io.StringIO()
            with redirect_stdout(stdout), patch("builtins.input", return_value=""):
                next_store, history, events, next_skill, handled = _handle_session_command(
                    "/session --pick",
                    current_store,
                    None,
                )

            self.assertTrue(handled)
            self.assertEqual(next_store.session_id, "alpha")

    def test_handle_reset_command_clears_current_session(self) -> None:
        """输入 /reset 时，应清空当前会话历史并删除持久化文件。"""
        with TemporaryDirectory() as tmp_dir:
            session_store = SessionStore(Path(tmp_dir), "repo-review")
            session_store.save_history([HumanMessage(content="旧历史")])

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                history, events, handled = _handle_reset_command("/reset", session_store, "python-edit")

            self.assertTrue(handled)
            self.assertEqual(history, [])
            self.assertEqual(events, [])
            self.assertFalse(session_store.session_path.exists())
            output = stdout.getvalue()
            self.assertIn("已清空当前会话: repo-review", output)
            self.assertIn("history_messages=0", output)
            self.assertIn("active_skill=python-edit", output)

    def test_handle_skill_command_switches_active_skill(self) -> None:
        """输入 /skill <name> 时，应通过 SkillManager 切换并落盘。"""
        with TemporaryDirectory() as tmp_dir:
            from code_agent.skills import SkillManager
            session_store = SessionStore(Path(tmp_dir), "repo-review")
            skill_manager = SkillManager(initial=None)
            history = [HumanMessage(content="你好")]
            events = [{"kind": "tool_call", "name": "list_files"}]
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                handled, changed = _handle_skill_command(
                    "/skill python-edit",
                    session_store,
                    history,
                    events,
                    skill_manager,
                )

            self.assertTrue(handled)
            self.assertTrue(changed)
            self.assertEqual(skill_manager.active, "python-edit")
            self.assertEqual(session_store.load_active_skill(), "python-edit")
            self.assertIn("已激活 skill: python-edit", stdout.getvalue())

    def test_handle_skill_command_lists_skills(self) -> None:
        """输入 /skill --list 时，应输出当前 skill 和可选 skill 列表。"""
        with TemporaryDirectory() as tmp_dir:
            from code_agent.skills import SkillManager
            session_store = SessionStore(Path(tmp_dir), "repo-review")
            skill_manager = SkillManager(initial="repo-review")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                handled, changed = _handle_skill_command(
                    "/skill --list",
                    session_store,
                    [],
                    [],
                    skill_manager,
                )

            self.assertTrue(handled)
            self.assertFalse(changed)
            output = stdout.getvalue()
            self.assertIn("active_skill=repo-review", output)
            self.assertIn("python-edit", output)

    def test_build_runtime_graph_accepts_skill_manager(self) -> None:
        """运行时图构造应接受 SkillManager 并返回可用图对象。"""
        class StubModel:
            def bind_tools(self, tools):
                return self

        from code_agent.skills import SkillManager
        skill_manager = SkillManager(initial="python-edit")
        graph = build_runtime_graph(
            StubModel(),
            [],
            "local",
            LLMStreamPrinter(),
            skill_manager,
        )
        self.assertIsNotNone(graph)

    def test_run_chat_loop_rejects_invalid_session_command(self) -> None:
        """非法会话标识应被拦截，并保持原会话继续运行。"""
        with TemporaryDirectory() as tmp_dir:
            from code_agent.skills import SkillManager
            session_store = SessionStore(Path(tmp_dir), "project-a")
            skill_manager = SkillManager()
            stdout = io.StringIO()
            with (
                redirect_stdout(stdout),
                patch("code_agent.main.PromptSession", return_value=object()),
                patch("code_agent.main._read_user_input", side_effect=["/session ../escape", "/quit"]),
            ):
                run_chat_loop(stub_graph_builder, LLMStreamPrinter(), session_store, skill_manager)

            output = stdout.getvalue()
            self.assertIn("会话切换失败", output)
            self.assertIn("session_id=project-a", output)

    def test_run_chat_loop_handles_reset_command(self) -> None:
        """对话循环收到 /reset 时，应清空会话并继续等待后续输入。"""
        with TemporaryDirectory() as tmp_dir:
            from code_agent.skills import SkillManager
            session_store = SessionStore(Path(tmp_dir), "project-a")
            session_store.save_history([HumanMessage(content="旧历史")])
            skill_manager = SkillManager(initial="python-edit")
            stdout = io.StringIO()
            with (
                redirect_stdout(stdout),
                patch("code_agent.main.PromptSession", return_value=object()),
                patch("code_agent.main._read_user_input", side_effect=["/reset", "/quit"]),
            ):
                run_chat_loop(stub_graph_builder, LLMStreamPrinter(), session_store, skill_manager)

            self.assertEqual(session_store.load_history(), [])
            self.assertEqual(session_store.load_events(), [])
            output = stdout.getvalue()
            self.assertIn("已清空当前会话: project-a", output)
            self.assertIn("对话结束。", output)

    def test_compact_command_not_matched(self) -> None:
        """非 /compact 命令不触发压缩。"""
        history = [HumanMessage(content="hi"), AIMessage(content="hello")]
        result, handled = _handle_compact_command("hello", history, None, None)
        self.assertFalse(handled)
        self.assertEqual(result, history)

    def test_compact_command_compresses_history_without_model(self) -> None:
        """/compact 命令在无 model 时降级为简单截断。"""
        with TemporaryDirectory() as tmp_dir:
            session_store = SessionStore(Path(tmp_dir), "compact-test")
            long_content = "x" * 5000
            history = [HumanMessage(content=long_content), AIMessage(content=long_content)] * 20
            session_store.save_session(history, [], None)

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                result, handled = _handle_compact_command(
                    "/compact", history, session_store, None, max_context_tokens=1000,
                )

            self.assertTrue(handled)
            self.assertLess(len(result), len(history))
            output = stdout.getvalue()
            self.assertIn("上下文已压缩", output)

            restored = session_store.load_history()
            self.assertEqual(len(restored), len(result))

    def test_handle_delete_session_command_deletes_and_switches(self) -> None:
        """输入 /delete-session 并确认后，应删除当前会话并切换到新会话。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            session_store = SessionStore(workspace, "to-delete")
            session_store.save_session(
                [HumanMessage(content="旧历史")],
                [{"kind": "tool_call", "name": "list_files"}],
                "python-edit",
            )

            stdout = io.StringIO()
            with redirect_stdout(stdout), patch("builtins.input", return_value="y"):
                next_store, history, events, next_skill, handled = (
                    _handle_delete_session_command("/delete-session", session_store, "python-edit")
                )

            self.assertTrue(handled)
            self.assertNotEqual(next_store.session_id, "to-delete")
            self.assertTrue(next_store.session_id.startswith("s-"))
            self.assertEqual(history, [])
            self.assertEqual(events, [])
            self.assertIsNone(next_skill)
            self.assertFalse(session_store.session_path.exists())
            output = stdout.getvalue()
            self.assertIn("已删除会话: to-delete", output)
            self.assertIn("已切换到新会话", output)

    def test_handle_delete_session_command_cancel(self) -> None:
        """输入 /delete-session 但取消确认时，应保持原会话不变。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            session_store = SessionStore(workspace, "keep-me")
            session_store.save_session([HumanMessage(content="保留")], [])

            stdout = io.StringIO()
            with redirect_stdout(stdout), patch("builtins.input", return_value="n"):
                next_store, history, events, next_skill, handled = (
                    _handle_delete_session_command("/delete-session", session_store, None)
                )

            self.assertTrue(handled)
            self.assertEqual(next_store.session_id, "keep-me")
            self.assertTrue(session_store.session_path.exists())
            self.assertEqual(len(history), 1)
            output = stdout.getvalue()
            self.assertIn("已取消删除", output)

    def test_handle_delete_session_command_not_matched(self) -> None:
        """非 /delete-session 命令不应触发删除。"""
        with TemporaryDirectory() as tmp_dir:
            session_store = SessionStore(Path(tmp_dir), "default")
            next_store, history, events, next_skill, handled = (
                _handle_delete_session_command("/reset", session_store, None)
            )
            self.assertFalse(handled)
            self.assertEqual(next_store.session_id, "default")


if __name__ == "__main__":
    unittest.main()
