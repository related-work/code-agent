from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from langchain_core.messages import AIMessage, HumanMessage

from code_agent.session_store import SessionStore


class SessionStoreTest(unittest.TestCase):
    """验证会话存储模块可以稳定落盘和恢复历史。"""

    def test_load_history_returns_empty_when_session_file_missing(self) -> None:
        """会话文件不存在时，应返回空历史而不是报错。"""
        with TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            self.assertEqual(store.load_history(), [])

    def test_save_history_and_load_history_round_trip(self) -> None:
        """消息历史落盘后，应能完整恢复消息类型和内容。"""
        with TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            history = [
                HumanMessage(content="你好"),
                AIMessage(content="你好，我可以帮你修改代码。"),
            ]

            store.save_history(history)
            restored = store.load_history()

            self.assertEqual(store.session_path.name, "default.json")
            self.assertEqual(len(restored), 2)
            self.assertEqual(type(restored[0]).__name__, "HumanMessage")
            self.assertEqual(type(restored[1]).__name__, "AIMessage")
            self.assertEqual(restored[0].content, "你好")
            self.assertEqual(restored[1].content, "你好，我可以帮你修改代码。")

    def test_save_session_and_load_events_round_trip(self) -> None:
        """会话文件应同时保存并恢复事件日志。"""
        with TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            history = [HumanMessage(content="你好")]
            events = [
                {
                    "kind": "tool_call",
                    "name": "read_file",
                    "args": {"path": "main.py"},
                    "tool_call_id": "call_1",
                    "verification": False,
                }
            ]

            store.save_session(history, events)
            restored_events = store.load_events()

            self.assertEqual(len(restored_events), 1)
            self.assertEqual(restored_events[0]["name"], "read_file")
            self.assertFalse(restored_events[0]["verification"])

    def test_save_session_and_load_active_skill_round_trip(self) -> None:
        """会话文件应保存并恢复当前激活的 skill。"""
        with TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            store.save_session([HumanMessage(content="你好")], [], "python-edit")

            self.assertEqual(store.load_active_skill(), "python-edit")

    def test_custom_session_id_changes_session_path(self) -> None:
        """自定义会话标识时，应写入对应名称的会话文件。"""
        with TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir), "feature-edit")
            self.assertEqual(store.session_path.name, "feature-edit.json")

    def test_invalid_session_id_is_rejected(self) -> None:
        """非法会话标识不应被接受，避免生成不安全路径。"""
        with TemporaryDirectory() as tmp_dir:
            with self.assertRaises(ValueError):
                SessionStore(Path(tmp_dir), "../escape")

    def test_list_session_ids_returns_existing_sessions(self) -> None:
        """应能列出当前工作区下已经保存过的会话。"""
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            SessionStore(workspace, "default").save_history([HumanMessage(content="a")])
            SessionStore(workspace, "repo-review").save_history([HumanMessage(content="b")])

            session_ids = SessionStore(workspace, "default").list_session_ids()

            self.assertEqual(session_ids, ["default", "repo-review"])

    def test_list_sessions_returns_metadata(self) -> None:
        """list_sessions 应返回包含元数据的会话列表，按修改时间倒序。"""
        import time
        with TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            SessionStore(workspace, "alpha").save_session(
                [HumanMessage(content="帮我修复bug")], [{"kind": "tool_call", "name": "read_file"}], None,
            )
            time.sleep(0.05)
            SessionStore(workspace, "beta").save_session(
                [HumanMessage(content="写个新功能"), AIMessage(content="好的"), HumanMessage(content="加上测试")],
                [], "python-edit",
            )

            sessions = SessionStore(workspace, "default").list_sessions()

            self.assertEqual(len(sessions), 2)
            self.assertEqual(sessions[0]["session_id"], "beta")
            self.assertEqual(sessions[0]["message_count"], 3)
            self.assertEqual(sessions[0]["active_skill"], "python-edit")
            self.assertEqual(sessions[0]["first_user_msg"], "写个新功能")
            self.assertEqual(sessions[1]["session_id"], "alpha")
            self.assertEqual(sessions[1]["message_count"], 1)
            self.assertIsNone(sessions[1]["active_skill"])
            self.assertEqual(sessions[1]["first_user_msg"], "帮我修复bug")

    def test_list_sessions_empty_when_no_sessions(self) -> None:
        """没有会话文件时，list_sessions 应返回空列表。"""
        with TemporaryDirectory() as tmp_dir:
            sessions = SessionStore(Path(tmp_dir), "default").list_sessions()
            self.assertEqual(sessions, [])

    def test_extract_first_user_msg_truncates_long_messages(self) -> None:
        """_extract_first_user_msg 应截断过长的消息。"""
        long_msg = "A" * 100
        result = SessionStore._extract_first_user_msg(
            [{"type": "human", "data": {"content": long_msg}}],
            max_len=60,
        )
        self.assertTrue(result.endswith("..."))
        self.assertEqual(len(result), 63)

    def test_extract_first_user_msg_no_human_messages(self) -> None:
        """没有 HumanMessage 时，摘要应为空字符串。"""
        result = SessionStore._extract_first_user_msg(
            [{"type": "ai", "data": {"content": "回复"}}],
        )
        self.assertEqual(result, "")

    def test_reset_history_removes_session_file(self) -> None:
        """重置当前会话时，应删除对应的持久化文件。"""
        with TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir), "repo-review")
            store.save_history([HumanMessage(content="待清空历史")])

            self.assertTrue(store.session_path.exists())
            store.reset_history()

            self.assertFalse(store.session_path.exists())
            self.assertEqual(store.load_history(), [])
            self.assertEqual(store.load_events(), [])


class ArchiveTest(unittest.TestCase):
    """验证归档功能的保存、列出、加载和删除。"""

    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.workspace = Path(self.tmp.name)
        self.store = SessionStore(self.workspace, "test")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_save_and_list_archive(self) -> None:
        history = [HumanMessage(content="历史1"), AIMessage(content="回复1")]
        events = [{"kind": "tool_call", "name": "read_file"}]

        path = self.store.save_archive(history, events, reason="compact")
        self.assertTrue(path.exists())

        archives = self.store.list_archives()
        self.assertEqual(len(archives), 1)
        self.assertEqual(archives[0]["reason"], "compact")
        self.assertEqual(archives[0]["message_count"], 2)
        self.assertEqual(archives[0]["event_count"], 1)

    def test_list_archives_sorted_by_time_desc(self) -> None:
        self.store.save_archive([HumanMessage(content="1")], [], reason="compact")
        import time
        time.sleep(0.01)
        self.store.save_archive([HumanMessage(content="2")], [], reason="manual")

        archives = self.store.list_archives()
        self.assertEqual(len(archives), 2)
        self.assertGreater(archives[0]["archived_at"], archives[1]["archived_at"])

    def test_load_archive_restores_full_content(self) -> None:
        history = [
            HumanMessage(content="用户请求"),
            AIMessage(content="模型回答", tool_calls=[]),
        ]
        events = [{"kind": "verification"}]

        path = self.store.save_archive(history, events, reason="compact")
        loaded_history, loaded_events = self.store.load_archive(path.name)

        self.assertEqual(len(loaded_history), 2)
        self.assertEqual(loaded_history[0].content, "用户请求")
        self.assertEqual(loaded_history[1].content, "模型回答")
        self.assertEqual(len(loaded_events), 1)
        self.assertEqual(loaded_events[0]["kind"], "verification")

    def test_load_archive_raises_for_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.store.load_archive("nonexistent.json")

    def test_delete_archive_removes_file(self) -> None:
        path = self.store.save_archive([HumanMessage(content="待删除")], [])
        self.assertTrue(path.exists())

        self.store.delete_archive(path.name)
        self.assertFalse(path.exists())
        self.assertEqual(self.store.list_archives(), [])

    def test_list_archives_returns_empty_for_nonexistent(self) -> None:
        self.assertEqual(self.store.list_archives(), [])


if __name__ == "__main__":
    unittest.main()
