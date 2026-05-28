from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from code_agent.memory import AgentMemory, DEFAULT_MEMORY_TEMPLATE, make_memory_tools


class AgentMemoryTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmpdir.name)
        self.memory = AgentMemory(self.workspace)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_read_empty_returns_empty_string(self):
        result = self.memory.read()
        self.assertEqual(result, "")

    def test_ensure_exists_creates_default_template(self):
        self.memory.ensure_exists()
        self.assertTrue(self.memory.path.exists())
        content = self.memory.read()
        self.assertIn("User Preferences", content)
        self.assertIn("Project Conventions", content)
        self.assertIn("Learned Corrections", content)
        self.assertIn("Frequently Used", content)

    def test_write_and_read(self):
        self.memory.write("test content")
        self.assertEqual(self.memory.read(), "test content")

    def test_update_section_new_section(self):
        self.memory.ensure_exists()
        self.memory.update_section("User Preferences", "- prefer pytest")
        content = self.memory.read()
        self.assertIn("- prefer pytest", content)

    def test_update_section_overwrite(self):
        self.memory.ensure_exists()
        self.memory.update_section("User Preferences", "- first pref")
        self.memory.update_section("User Preferences", "- second pref")
        content = self.memory.read()
        self.assertIn("- second pref", content)
        self.assertNotIn("- first pref", content)

    def test_update_section_no_existing_file(self):
        self.memory.update_section("User Preferences", "- prefer pytest")
        content = self.memory.read()
        self.assertIn("User Preferences", content)
        self.assertIn("- prefer pytest", content)

    def test_reset(self):
        self.memory.write("custom content")
        self.memory.reset()
        content = self.memory.read()
        self.assertIn("User Preferences", content)
        self.assertNotIn("custom content", content)

    def test_delete(self):
        self.memory.write("test")
        self.memory.delete()
        self.assertFalse(self.memory.path.exists())

    def test_path_property(self):
        expected = self.workspace / ".code-agent" / "memory.md"
        self.assertEqual(self.memory.path, expected)


class MemoryToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmpdir.name)
        self.memory = AgentMemory(self.workspace)
        self.memory.ensure_exists()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_make_memory_tools_returns_two_tools(self):
        tools = make_memory_tools(self.memory)
        self.assertEqual(len(tools), 2)
        names = {t.name for t in tools}
        self.assertEqual(names, {"update_memory", "read_memory"})

    def test_update_memory_tool_valid_section(self):
        tools = make_memory_tools(self.memory)
        update_tool = next(t for t in tools if t.name == "update_memory")
        result = update_tool.invoke({"section": "User Preferences", "content": "- use pytest"})
        self.assertIn("已更新", result)
        content = self.memory.read()
        self.assertIn("- use pytest", content)

    def test_update_memory_tool_invalid_section(self):
        tools = make_memory_tools(self.memory)
        update_tool = next(t for t in tools if t.name == "update_memory")
        result = update_tool.invoke({"section": "Invalid Section", "content": "test"})
        self.assertIn("无效的 section", result)

    def test_read_memory_tool(self):
        self.memory.update_section("User Preferences", "- use pytest")
        tools = make_memory_tools(self.memory)
        read_tool = next(t for t in tools if t.name == "read_memory")
        result = read_tool.invoke({})
        self.assertIn("- use pytest", result)

    def test_read_memory_tool_empty(self):
        self.memory.delete()
        tools = make_memory_tools(self.memory)
        read_tool = next(t for t in tools if t.name == "read_memory")
        result = read_tool.invoke({})
        self.assertIn("暂无记忆", result)


if __name__ == "__main__":
    unittest.main()