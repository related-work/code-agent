from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from code_agent.skills import (
    Skill,
    SkillMeta,
    _parse_frontmatter,
    _parse_frontmatter_only,
    get_skill,
    get_skill_meta,
    load_skill_body,
    load_skill_meta_from_markdown,
    load_skill_from_markdown,
    load_skill_metas_from_dir,
    load_skills_from_dir,
    list_skill_metas,
    list_skills,
    read_skill_resource,
)


class SkillsTest(unittest.TestCase):
    """验证内置 skill 注册表可以稳定读取。"""

    def test_list_skills_returns_builtin_skills(self) -> None:
        skill_names = [skill.name for skill in list_skills()]
        self.assertIn("python-edit", skill_names)
        self.assertIn("repo-review", skill_names)

    def test_list_skill_metas_returns_builtin_skills(self) -> None:
        meta_names = [m.name for m in list_skill_metas()]
        self.assertIn("python-edit", meta_names)
        self.assertIn("repo-review", meta_names)

    def test_get_skill_returns_expected_skill(self) -> None:
        skill = get_skill("python-edit")
        self.assertIsNotNone(skill)
        self.assertIn("Python Edit", skill.prompt_fragment)

    def test_get_skill_meta_returns_expected_meta(self) -> None:
        meta = get_skill_meta("python-edit")
        self.assertIsNotNone(meta)
        self.assertIn("python", meta.tags)

    def test_python_edit_has_verify_command(self) -> None:
        skill = get_skill("python-edit")
        self.assertIsNotNone(skill)
        self.assertIsNotNone(skill.verify_command)
        self.assertIn("{paths}", skill.verify_command)

    def test_repo_review_is_readonly(self) -> None:
        skill = get_skill("repo-review")
        self.assertIsNotNone(skill)
        self.assertTrue(skill.readonly)

    def test_get_skill_returns_none_for_unknown(self) -> None:
        self.assertIsNone(get_skill("nonexistent"))

    def test_get_skill_returns_none_for_none_input(self) -> None:
        self.assertIsNone(get_skill(None))

    def test_get_skill_meta_returns_none_for_unknown(self) -> None:
        self.assertIsNone(get_skill_meta("nonexistent"))

    def test_get_skill_meta_returns_none_for_none_input(self) -> None:
        self.assertIsNone(get_skill_meta(None))

    def test_skill_inherits_skill_meta(self) -> None:
        skill = get_skill("python-edit")
        self.assertIsInstance(skill, Skill)
        self.assertIsInstance(skill, SkillMeta)

    def test_builtin_skill_has_tags(self) -> None:
        meta = get_skill_meta("python-edit")
        self.assertIsNotNone(meta)
        self.assertIn("python", meta.tags)
        self.assertIn("edit", meta.tags)

    def test_builtin_skill_has_intent_patterns(self) -> None:
        meta = get_skill_meta("python-edit")
        self.assertIsNotNone(meta)
        self.assertTrue(len(meta.intent_patterns) > 0)

    def test_builtin_skill_has_boundaries(self) -> None:
        meta = get_skill_meta("python-edit")
        self.assertIsNotNone(meta)
        self.assertTrue(len(meta.boundaries) > 0)


class FrontmatterTest(unittest.TestCase):
    """验证 Markdown + frontmatter 解析。"""

    def test_parse_frontmatter_extracts_meta_and_body(self) -> None:
        text = """---
name: test-skill
description: A test skill
verify_command: pytest {paths}
readonly: true
---

# Test Skill

This is the body.
"""
        meta, body = _parse_frontmatter(text)
        self.assertEqual(meta["name"], "test-skill")
        self.assertEqual(meta["description"], "A test skill")
        self.assertEqual(meta["verify_command"], "pytest {paths}")
        self.assertTrue(meta["readonly"])
        self.assertIn("# Test Skill", body)

    def test_parse_frontmatter_returns_empty_meta_for_no_frontmatter(self) -> None:
        text = "# Just Markdown\n\nHello world."
        meta, body = _parse_frontmatter(text)
        self.assertEqual(meta, {})
        self.assertIn("# Just Markdown", body)

    def test_parse_frontmatter_handles_invalid_yaml(self) -> None:
        text = "---\n: invalid: yaml: [\n---\n\nBody text."
        meta, body = _parse_frontmatter(text)
        self.assertEqual(meta, {})

    def test_parse_frontmatter_handles_non_dict_yaml(self) -> None:
        text = "---\n- just\n- a\n- list\n---\n\nBody text."
        meta, body = _parse_frontmatter(text)
        self.assertEqual(meta, {})

    def test_parse_frontmatter_only_returns_offset(self) -> None:
        text = "---\nname: test\n---\n\nBody here."
        meta, offset = _parse_frontmatter_only(text)
        self.assertEqual(meta["name"], "test")
        self.assertGreater(offset, 0)
        self.assertIn("Body here.", text[offset:])

    def test_parse_frontmatter_only_no_frontmatter(self) -> None:
        text = "# No frontmatter\n\nJust text."
        meta, offset = _parse_frontmatter_only(text)
        self.assertEqual(meta, {})
        self.assertEqual(offset, 0)


class MarkdownLoadingTest(unittest.TestCase):
    """验证从 Markdown 文件加载 Skill。"""

    def test_load_skill_from_markdown(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as f:
            f.write("""---
name: rust-edit
description: Rust editing skill
verify_command: cargo check
readonly: false
---

# Rust Edit

When editing Rust files, run cargo check.
""")
            f.flush()
            skill = load_skill_from_markdown(Path(f.name))

        self.assertEqual(skill.name, "rust-edit")
        self.assertEqual(skill.description, "Rust editing skill")
        self.assertEqual(skill.verify_command, "cargo check")
        self.assertFalse(skill.readonly)
        self.assertIn("# Rust Edit", skill.prompt_fragment)

    def test_load_skill_from_markdown_uses_filename_as_name(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8",
            prefix="my-skill-",
        ) as f:
            f.write("---\ndescription: No name field\n---\n\nBody.")
            f.flush()
            skill = load_skill_from_markdown(Path(f.name))

        self.assertTrue(skill.name.startswith("my-skill-"))

    def test_load_skill_from_markdown_no_frontmatter(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8",
            prefix="plain-",
        ) as f:
            f.write("# Plain Skill\n\nJust a body.")
            f.flush()
            skill = load_skill_from_markdown(Path(f.name))

        self.assertTrue(skill.name.startswith("plain-"))
        self.assertEqual(skill.description, "")
        self.assertIsNone(skill.verify_command)
        self.assertFalse(skill.readonly)

    def test_load_skill_meta_from_markdown(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as f:
            f.write("""---
name: test-meta
description: Meta only
tags: [test, meta]
intent_patterns: ["test.*pattern"]
boundaries: Only for testing
readonly: true
---

# Body that should not be loaded yet.
""")
            f.flush()
            meta = load_skill_meta_from_markdown(Path(f.name))

        self.assertEqual(meta.name, "test-meta")
        self.assertEqual(meta.description, "Meta only")
        self.assertIn("test", meta.tags)
        self.assertIn("meta", meta.tags)
        self.assertTrue(len(meta.intent_patterns) > 0)
        self.assertEqual(meta.boundaries, "Only for testing")
        self.assertTrue(meta.readonly)
        self.assertFalse(hasattr(meta, "prompt_fragment") or isinstance(meta, Skill))

    def test_load_skill_body_from_meta(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as f:
            f.write("""---
name: lazy-skill
description: Lazy load test
---

# Lazy Body

This is the body.
""")
            f.flush()
            meta = load_skill_meta_from_markdown(Path(f.name))
            skill = load_skill_body(meta)

        self.assertEqual(skill.name, "lazy-skill")
        self.assertIn("# Lazy Body", skill.prompt_fragment)
        self.assertIsInstance(skill, Skill)

    def test_load_skill_body_builtin(self) -> None:
        meta = get_skill_meta("python-edit")
        self.assertIsNotNone(meta)
        skill = load_skill_body(meta)
        self.assertIn("Python Edit", skill.prompt_fragment)

    def test_load_skills_from_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)

            (skill_dir / "skill-a.md").write_text(
                "---\nname: skill-a\ndescription: A\n---\n\nBody A.", encoding="utf-8"
            )
            (skill_dir / "skill-b.md").write_text(
                "---\nname: skill-b\ndescription: B\nreadonly: true\n---\n\nBody B.", encoding="utf-8"
            )
            (skill_dir / "not-a-skill.txt").write_text("ignored", encoding="utf-8")

            loaded = load_skills_from_dir(skill_dir)

        self.assertEqual(len(loaded), 2)
        self.assertIn("skill-a", loaded)
        self.assertIn("skill-b", loaded)
        self.assertTrue(loaded["skill-b"].readonly)

    def test_load_skills_from_dir_with_directory_skill(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            sk_dir = skill_dir / "my-skill"
            sk_dir.mkdir()
            (sk_dir / "SKILL.md").write_text(
                "---\nname: my-skill\ndescription: Directory skill\n---\n\nBody.", encoding="utf-8"
            )
            res_dir = sk_dir / "resources"
            res_dir.mkdir()
            (res_dir / "helper.py").write_text("print('hello')", encoding="utf-8")

            loaded = load_skills_from_dir(skill_dir)

        self.assertIn("my-skill", loaded)
        self.assertEqual(loaded["my-skill"].description, "Directory skill")
        self.assertIsNotNone(loaded["my-skill"].resource_dir)

    def test_load_skill_metas_from_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)

            (skill_dir / "skill-a.md").write_text(
                "---\nname: skill-a\ndescription: A\ntags: [x]\n---\n\nBody A.", encoding="utf-8"
            )

            sk_dir = skill_dir / "skill-b"
            sk_dir.mkdir()
            (sk_dir / "SKILL.md").write_text(
                "---\nname: skill-b\ndescription: B\nreadonly: true\n---\n\nBody B.", encoding="utf-8"
            )

            loaded = load_skill_metas_from_dir(skill_dir)

        self.assertEqual(len(loaded), 2)
        self.assertIn("skill-a", loaded)
        self.assertIn("skill-b", loaded)
        self.assertTrue(loaded["skill-b"].readonly)
        self.assertIn("x", loaded["skill-a"].tags)

    def test_load_skills_from_dir_nonexistent(self) -> None:
        loaded = load_skills_from_dir(Path("/nonexistent/path"))
        self.assertEqual(loaded, {})

    def test_directory_skill_takes_precedence_over_flat(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)

            sk_dir = skill_dir / "dup-skill"
            sk_dir.mkdir()
            (sk_dir / "SKILL.md").write_text(
                "---\nname: dup-skill\ndescription: From directory\n---\n\nDir body.", encoding="utf-8"
            )

            (skill_dir / "dup-skill.md").write_text(
                "---\nname: dup-skill\ndescription: From flat file\n---\n\nFlat body.", encoding="utf-8"
            )

            loaded = load_skills_from_dir(skill_dir)

        self.assertEqual(loaded["dup-skill"].description, "From directory")

    def test_external_skill_overrides_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            (skill_dir / "python-edit.md").write_text(
                "---\nname: python-edit\ndescription: Overridden\n---\n\nCustom prompt.", encoding="utf-8"
            )

            original = get_skill("python-edit")
            self.assertEqual(original.description, "适合 Python 文件修改，强调先读上下文、最小改动、再验证。")

            import code_agent.skills as skills_mod

            saved = skills_mod._all_skill_dirs

            def mock_dirs():
                return [skill_dir]

            skills_mod._all_skill_dirs = mock_dirs
            try:
                overridden = get_skill("python-edit")
                self.assertEqual(overridden.description, "Overridden")
            finally:
                skills_mod._all_skill_dirs = saved


class ResourceLayerTest(unittest.TestCase):
    """验证第三层：扩展资源按需加载。"""

    def test_read_skill_resource(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            sk_dir = skill_dir / "res-skill"
            sk_dir.mkdir()
            (sk_dir / "SKILL.md").write_text(
                "---\nname: res-skill\ndescription: Has resources\n---\n\nBody.", encoding="utf-8"
            )
            res_dir = sk_dir / "resources"
            res_dir.mkdir()
            (res_dir / "helper.py").write_text("print('hello')", encoding="utf-8")
            (res_dir / "guide.md").write_text("# Guide\n\nSome text.", encoding="utf-8")

            skill = load_skill_from_markdown(sk_dir / "SKILL.md")

            content = read_skill_resource(skill, "helper.py")
            self.assertIsNotNone(content)
            self.assertIn("print('hello')", content)

            guide = read_skill_resource(skill, "guide.md")
            self.assertIsNotNone(guide)
            self.assertIn("# Guide", guide)

    def test_read_skill_resource_nonexistent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            sk_dir = skill_dir / "no-res"
            sk_dir.mkdir()
            (sk_dir / "SKILL.md").write_text(
                "---\nname: no-res\ndescription: No resources\n---\n\nBody.", encoding="utf-8"
            )

            skill = load_skill_from_markdown(sk_dir / "SKILL.md")

        result = read_skill_resource(skill, "nonexistent.py")
        self.assertIsNone(result)

    def test_read_skill_resource_no_resource_dir(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as f:
            f.write("---\nname: flat\ndescription: Flat skill\n---\n\nBody.")
            f.flush()
            skill = load_skill_from_markdown(Path(f.name))

        result = read_skill_resource(skill, "anything.txt")
        self.assertIsNone(result)

    def test_read_skill_resource_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            sk_dir = skill_dir / "safe-skill"
            sk_dir.mkdir()
            (sk_dir / "SKILL.md").write_text(
                "---\nname: safe-skill\ndescription: Safe\n---\n\nBody.", encoding="utf-8"
            )
            res_dir = sk_dir / "resources"
            res_dir.mkdir()
            (res_dir / "safe.txt").write_text("safe content", encoding="utf-8")

            skill = load_skill_from_markdown(sk_dir / "SKILL.md")

        result = read_skill_resource(skill, "../../etc/passwd")
        self.assertIsNone(result)


class SkillManagerTest(unittest.TestCase):
    """验证 SkillManager 可变容器——工具写，主循环读。"""

    def setUp(self):
        from code_agent.skills import SkillManager
        self.manager = SkillManager()

    def test_initial_state(self) -> None:
        self.assertIsNone(self.manager.active)
        self.assertFalse(self.manager.changed)
        self.assertIsNone(self.manager.get_active())

    def test_activate_sets_active_and_changed(self) -> None:
        result = self.manager.activate("python-edit")
        self.assertEqual(self.manager.active, "python-edit")
        self.assertTrue(self.manager.changed)
        self.assertIn("已激活", result)

    def test_activate_unknown_skill_returns_error(self) -> None:
        result = self.manager.activate("nonexistent")
        self.assertIsNone(self.manager.active)
        self.assertFalse(self.manager.changed)
        self.assertIn("不存在", result)

    def test_deactivate_clears_active(self) -> None:
        self.manager.activate("python-edit")
        self.manager.consume_changed()
        result = self.manager.deactivate()
        self.assertIsNone(self.manager.active)
        self.assertTrue(self.manager.changed)
        self.assertIn("已停用", result)

    def test_deactivate_when_idle(self) -> None:
        result = self.manager.deactivate()
        self.assertIn("没有激活", result)
        self.assertFalse(self.manager.changed)

    def test_consume_changed_reads_and_resets(self) -> None:
        self.assertFalse(self.manager.consume_changed())
        self.manager.activate("python-edit")
        self.assertTrue(self.manager.consume_changed())
        self.assertFalse(self.manager.changed)
        self.assertFalse(self.manager.consume_changed())

    def test_list_available_shows_all_skills(self) -> None:
        result = self.manager.list_available()
        self.assertIn("python-edit", result)
        self.assertIn("repo-review", result)
        self.assertIn("可用 skill", result)

    def test_list_available_shows_active_tag(self) -> None:
        self.manager.activate("repo-review")
        self.manager.consume_changed()
        result = self.manager.list_available()
        self.assertIn("repo-review (active)", result)

    def test_get_active_returns_skill(self) -> None:
        self.manager.activate("python-edit")
        skill = self.manager.get_active()
        self.assertIsNotNone(skill)
        self.assertIsInstance(skill, Skill)
        self.assertIn("Python Edit", skill.prompt_fragment)

    def test_get_active_meta_returns_meta(self) -> None:
        self.manager.activate("python-edit")
        meta = self.manager.get_active_meta()
        self.assertIsNotNone(meta)
        self.assertIsInstance(meta, SkillMeta)
        self.assertIn("python", meta.tags)

    # --- tool function tests ---

    def test_activate_skill_tool_calls_manager(self) -> None:
        from code_agent.skills import _make_activate_skill_tool
        tool = _make_activate_skill_tool(self.manager)
        result = tool.invoke({"name": "repo-review"})
        self.assertEqual(self.manager.active, "repo-review")
        self.assertIn("已激活", result)

    def test_activate_skill_tool_rejects_bad_name(self) -> None:
        from code_agent.skills import _make_activate_skill_tool
        tool = _make_activate_skill_tool(self.manager)
        result = tool.invoke({"name": "nope"})
        self.assertIn("不存在", result)

    def test_deactivate_skill_tool_calls_manager(self) -> None:
        from code_agent.skills import _make_deactivate_skill_tool
        self.manager.activate("python-edit")
        self.manager.consume_changed()
        tool = _make_deactivate_skill_tool(self.manager)
        result = tool.invoke({})
        self.assertIsNone(self.manager.active)
        self.assertIn("已停用", result)

    def test_list_skills_tool_calls_manager(self) -> None:
        from code_agent.skills import _make_list_skills_tool
        tool = _make_list_skills_tool(self.manager)
        result = tool.invoke({})
        self.assertIn("python-edit", result)
        self.assertIn("repo-review", result)

    def test_make_skill_tools_returns_three_tools(self) -> None:
        from code_agent.skills import make_skill_tools
        tools = make_skill_tools(self.manager)
        self.assertEqual(len(tools), 3)


if __name__ == "__main__":
    unittest.main()
