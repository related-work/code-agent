from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from code_agent.tools import MAX_COMMAND_OUTPUT_CHARS, TodoPrinter, TodoStore, create_command_tool, create_workspace_tools


class ReadonlyToolsTest(unittest.TestCase):
    def test_read_file_returns_numbered_lines(self) -> None:
        """验证读文件结果包含稳定的行号，便于后续引用。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sample = root / "notes.txt"
            sample.write_text("alpha\nbeta\n", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["read_file"].invoke({"path": "notes.txt"})

        self.assertIn("1: alpha", result)
        self.assertIn("2: beta", result)

    def test_read_file_supports_line_ranges(self) -> None:
        """验证读文件时可以按指定行范围截取内容。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sample = root / "notes.txt"
            sample.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["read_file"].invoke(
                {"path": "notes.txt", "start_line": 2, "end_line": 3}
            )

        self.assertNotIn("1: alpha", result)
        self.assertIn("2: beta", result)
        self.assertIn("3: gamma", result)

    def test_list_files_rejects_workspace_escape(self) -> None:
        """验证工具不能通过路径跳出当前工作区。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            with self.assertRaises(ValueError):
                tools["list_files"].invoke({"path": "../outside"})

    def test_list_files_respects_recursive_depth(self) -> None:
        """验证递归列目录时可以限制最大深度。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            nested_dir = root / "a" / "b"
            nested_dir.mkdir(parents=True)
            (nested_dir / "deep.txt").write_text("hello\n", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["list_files"].invoke(
                {"path": ".", "recursive": True, "max_depth": 1}
            )

        self.assertIn("a/", result)
        self.assertNotIn("a/b/", result)

    def test_write_file_creates_file(self) -> None:
        """验证写文件工具可以直接创建并写入新文件。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            result = tools["write_file"].invoke(
                {"path": "src/demo.txt", "content": "hello\nworld\n"}
            )

            written = (root / "src" / "demo.txt").read_text(encoding="utf-8")

        self.assertIn("已写入文件", result)
        self.assertEqual(written, "hello\nworld\n")

    def test_replace_in_file_updates_content(self) -> None:
        """验证替换工具可以修改文件中的目标文本（唯一匹配时直接替换）。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sample = root / "notes.txt"
            sample.write_text("alpha\nbeta\n", encoding="utf-8")
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            result = tools["replace_in_file"].invoke(
                {"path": "notes.txt", "old_text": "beta", "new_text": "gamma"}
            )

            content = sample.read_text(encoding="utf-8")

        self.assertIn("共替换 1 处", result)
        self.assertEqual(content, "alpha\ngamma\n")

    def test_replace_in_file_rejects_ambiguous_match(self) -> None:
        """验证多处匹配时默认拒绝替换，要求更精确的上下文。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sample = root / "code.py"
            sample.write_text("x = 1\nx = 1\n", encoding="utf-8")
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            result = tools["replace_in_file"].invoke(
                {"path": "code.py", "old_text": "x = 1", "new_text": "x = 2"}
            )

            content = sample.read_text(encoding="utf-8")

        self.assertIn("找到 2 处匹配", result)
        self.assertIn("replace_all=False", result)
        self.assertEqual(content, "x = 1\nx = 1\n")

    def test_replace_in_file_replace_all(self) -> None:
        """验证 replace_all=True 时替换所有匹配。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sample = root / "code.py"
            sample.write_text("x = 1\nx = 1\n", encoding="utf-8")
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            result = tools["replace_in_file"].invoke(
                {"path": "code.py", "old_text": "x = 1", "new_text": "x = 2", "replace_all": True}
            )

            content = sample.read_text(encoding="utf-8")

        self.assertIn("共替换 2 处", result)
        self.assertEqual(content, "x = 2\nx = 2\n")

    def test_replace_in_file_not_found(self) -> None:
        """验证未找到匹配文本时返回提示。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sample = root / "notes.txt"
            sample.write_text("alpha\n", encoding="utf-8")
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            result = tools["replace_in_file"].invoke(
                {"path": "notes.txt", "old_text": "missing", "new_text": "replacement"}
            )

        self.assertIn("未找到", result)

    def test_run_command_returns_output(self) -> None:
        """验证命令执行工具会返回退出码和标准输出。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            result = tools["run_command"].invoke({"command": "printf 'hello'"})

        self.assertIn("exit_code=0", result)
        self.assertIn("stdout:\nhello", result)

    def test_run_command_timeout(self) -> None:
        """验证命令超时时返回超时提示。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            result = tools["run_command"].invoke(
                {"command": "sleep 10", "timeout": 1}
            )

        self.assertIn("超时", result)

    def test_run_command_custom_timeout(self) -> None:
        """验证自定义 timeout 参数可以正常工作。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = {tool.name: tool for tool in create_workspace_tools(root)}

            result = tools["run_command"].invoke(
                {"command": "printf 'fast'", "timeout": 5}
            )

        self.assertIn("exit_code=0", result)
        self.assertIn("fast", result)


    def test_search_files_finds_by_glob(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "src").mkdir()
            (root / "src" / "main.py").write_text("pass", encoding="utf-8")
            (root / "src" / "utils.py").write_text("pass", encoding="utf-8")
            (root / "src" / "readme.md").write_text("pass", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["search_files"].invoke({"pattern": "*.py"})

        self.assertIn("src/main.py", result)
        self.assertIn("src/utils.py", result)
        self.assertNotIn("readme.md", result)

    def test_search_files_recursive_pattern(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a" / "b").mkdir(parents=True)
            (root / "a" / "test_foo.py").write_text("pass", encoding="utf-8")
            (root / "a" / "b" / "test_bar.py").write_text("pass", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["search_files"].invoke({"pattern": "**/test_*.py"})

        self.assertIn("test_foo.py", result)
        self.assertIn("test_bar.py", result)

    def test_search_files_no_match(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "hello.txt").write_text("pass", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["search_files"].invoke({"pattern": "*.rs"})

        self.assertIn("No files matching pattern", result)

    def test_search_files_respects_max_results(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for i in range(5):
                (root / f"file_{i}.py").write_text("pass", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["search_files"].invoke({"pattern": "*.py", "max_results": 2})

        self.assertIn("truncated to first 2 results", result)

    def test_batch_edit_succeeds_across_files(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_text("foo = 1\n", encoding="utf-8")
            (root / "b.py").write_text("bar = 2\n", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["batch_edit"].invoke({
                "edits": [
                    {"path": "a.py", "old_text": "foo = 1", "new_text": "foo = 10"},
                    {"path": "b.py", "old_text": "bar = 2", "new_text": "bar = 20"},
                ]
            })

            a_content = (root / "a.py").read_text(encoding="utf-8")
            b_content = (root / "b.py").read_text(encoding="utf-8")

        self.assertIn("批量替换完成", result)
        self.assertIn("2 处", result)
        self.assertEqual(a_content, "foo = 10\n")
        self.assertEqual(b_content, "bar = 20\n")

    def test_batch_edit_same_file_multiple_edits(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "code.py").write_text("x = 1\ny = 2\n", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["batch_edit"].invoke({
                "edits": [
                    {"path": "code.py", "old_text": "x = 1", "new_text": "x = 10"},
                    {"path": "code.py", "old_text": "y = 2", "new_text": "y = 20"},
                ]
            })

            content = (root / "code.py").read_text(encoding="utf-8")

        self.assertIn("批量替换完成", result)
        self.assertEqual(content, "x = 10\ny = 20\n")

    def test_batch_edit_rolls_back_on_failure(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.py").write_text("alpha\n", encoding="utf-8")
            (root / "b.py").write_text("beta\n", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["batch_edit"].invoke({
                "edits": [
                    {"path": "a.py", "old_text": "alpha", "new_text": "ALPHA"},
                    {"path": "b.py", "old_text": "nonexistent", "new_text": "BETA"},
                ]
            })

            a_content = (root / "a.py").read_text(encoding="utf-8")
            b_content = (root / "b.py").read_text(encoding="utf-8")

        self.assertIn("预校验失败", result)
        self.assertEqual(a_content, "alpha\n")
        self.assertEqual(b_content, "beta\n")

    def test_batch_edit_rejects_empty_edits(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["batch_edit"].invoke({"edits": []})

        self.assertIn("不能为空", result)

    def test_batch_edit_rejects_ambiguous_match(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "dup.py").write_text("x = 1\nx = 1\n", encoding="utf-8")

            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["batch_edit"].invoke({
                "edits": [
                    {"path": "dup.py", "old_text": "x = 1", "new_text": "x = 2"},
                ]
            })

            content = (root / "dup.py").read_text(encoding="utf-8")

        self.assertIn("预校验失败", result)
        self.assertIn("2 处匹配", result)
        self.assertEqual(content, "x = 1\nx = 1\n")

    def test_create_command_tool_returns_standalone_run_command(self) -> None:
        """验证 create_command_tool 可独立产出 run_command 工具。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            command_tool = create_command_tool(root)

            self.assertEqual(command_tool.name, "run_command")
            result = command_tool.invoke({"command": "printf 'ok'"})
            self.assertIn("exit_code=0", result)
            self.assertIn("ok", result)

    def test_create_command_tool_applies_safety_check(self) -> None:
        """验证独立 run_command 工具同样受安全策略约束。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            command_tool = create_command_tool(root)

            result = command_tool.invoke({"command": "rm -rf /tmp/test"})
            self.assertIn("命令被安全策略拦截", result)


class TodoToolsTest(unittest.TestCase):
    def test_write_todos_requires_two_items(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            store = TodoStore()
            tools = {tool.name: tool for tool in create_workspace_tools(root, todo_store=store)}
            result = tools["write_todos"].invoke({"todos": ["only one item"]})
        self.assertIn("至少需要 2 项", result)

    def test_write_todos_succeeds(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            store = TodoStore()
            tools = {tool.name: tool for tool in create_workspace_tools(root, todo_store=store)}
            result = tools["write_todos"].invoke({"todos": ["step one", "step two", "step three"]})
        self.assertIn("3 项", result)
        self.assertIn("step one", result)
        self.assertIn("pending", result)
        items = store.get()
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["id"], "1")
        self.assertEqual(items[0]["status"], "pending")

    def test_update_todo_changes_status(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            store = TodoStore()
            tools = {tool.name: tool for tool in create_workspace_tools(root, todo_store=store)}
            tools["write_todos"].invoke({"todos": ["step one", "step two"]})
            result = tools["update_todo"].invoke({"todo_id": "1", "status": "in_progress"})
        self.assertIn("in_progress", result)
        items = store.get()
        self.assertEqual(items[0]["status"], "in_progress")
        self.assertEqual(items[1]["status"], "pending")

    def test_update_todo_rejects_invalid_status(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            store = TodoStore()
            tools = {tool.name: tool for tool in create_workspace_tools(root, todo_store=store)}
            tools["write_todos"].invoke({"todos": ["step one", "step two"]})
            result = tools["update_todo"].invoke({"todo_id": "1", "status": "invalid"})
        self.assertIn("无效状态", result)

    def test_update_todo_without_list(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            store = TodoStore()
            tools = {tool.name: tool for tool in create_workspace_tools(root, todo_store=store)}
            result = tools["update_todo"].invoke({"todo_id": "1", "status": "done"})
        self.assertIn("没有待办列表", result)

    def test_update_todo_unknown_id(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            store = TodoStore()
            tools = {tool.name: tool for tool in create_workspace_tools(root, todo_store=store)}
            tools["write_todos"].invoke({"todos": ["step one", "step two"]})
            result = tools["update_todo"].invoke({"todo_id": "99", "status": "done"})
        self.assertIn("未找到待办", result)

    def test_tools_without_store(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = create_workspace_tools(root)
        tool_names = [t.name for t in tools]
        self.assertNotIn("write_todos", tool_names)
        self.assertNotIn("update_todo", tool_names)

    def test_todo_store_get_set(self) -> None:
        store = TodoStore()
        self.assertEqual(store.get(), [])
        store.set([{"id": "1", "desc": "test", "status": "pending"}])
        items = store.get()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["desc"], "test")

    def test_todo_store_on_change_callback(self) -> None:
        changes: list[list[dict]] = []
        store = TodoStore(on_change=lambda items: changes.append(items))
        store.set([{"id": "1", "desc": "a", "status": "pending"}])
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0][0]["desc"], "a")
        store.set([{"id": "1", "desc": "a", "status": "done"}])
        self.assertEqual(len(changes), 2)
        self.assertEqual(changes[1][0]["status"], "done")

    def test_todo_store_on_change_not_called_when_none(self) -> None:
        store = TodoStore(on_change=None)
        store.set([{"id": "1", "desc": "a", "status": "pending"}])
        self.assertEqual(store.get()[0]["status"], "pending")


class TodoPrinterTest(unittest.TestCase):
    def test_display_formats_all_statuses(self) -> None:
        import io
        buf = io.StringIO()
        printer = TodoPrinter(file=buf)
        printer.display([
            {"id": "1", "desc": "done task", "status": "done"},
            {"id": "2", "desc": "active task", "status": "in_progress"},
            {"id": "3", "desc": "pending task", "status": "pending"},
        ])
        output = buf.getvalue()
        self.assertIn("✓", output)
        self.assertIn("●", output)
        self.assertIn("○", output)
        self.assertIn("← 进行中", output)
        self.assertIn("1/3 已完成", output)

    def test_display_skips_empty_items(self) -> None:
        import io
        buf = io.StringIO()
        printer = TodoPrinter(file=buf)
        printer.display([])
        self.assertEqual(buf.getvalue(), "")

    def test_printer_with_store_integration(self) -> None:
        import io
        buf = io.StringIO()
        printer = TodoPrinter(file=buf)
        store = TodoStore(on_change=printer.display)
        store.set([
            {"id": "1", "desc": "step one", "status": "pending"},
            {"id": "2", "desc": "step two", "status": "pending"},
        ])
        output = buf.getvalue()
        self.assertIn("0/2 已完成", output)
        self.assertIn("step one", output)
        self.assertIn("step two", output)


if __name__ == "__main__":
    unittest.main()


class CommandOutputTruncationTest(unittest.TestCase):
    def test_large_stdout_is_truncated(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            n = MAX_COMMAND_OUTPUT_CHARS + 5000
            result = tools["run_command"].invoke({"command": f"python3 -c \"print('x' * {n})\""})

        self.assertIn("truncated", result)

    def test_small_output_not_truncated(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tools = {tool.name: tool for tool in create_workspace_tools(root)}
            result = tools["run_command"].invoke({"command": "printf 'hello'"})

        self.assertNotIn("truncated", result)
        self.assertIn("hello", result)

    def test_create_command_tool_truncates_large_output(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            command_tool = create_command_tool(root)
            n = MAX_COMMAND_OUTPUT_CHARS + 5000
            result = command_tool.invoke({"command": f"python3 -c \"print('y' * {n})\""})

        self.assertIn("truncated", result)
