from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from code_agent.context import (
    COMPACT_KEEP_RECENT,
    COMPACT_MAX_TOOL_MSG_CHARS,
    COMPACT_META_SUMMARY_RATIO,
    COMPACT_SYSTEM_PROMPT,
    MICROCOMPACT_KEEP_RECENT,
    MICROCOMPACT_TOOL_RESULT_THRESHOLD,
    RoughTokenEstimator,
    _build_rehydration_messages,
    _extract_recent_edited_paths,
    _format_messages_for_compact,
    _is_summary_message,
    _merge_batch_summaries,
    _message_token_cost,
    _next_summary_number,
    _parse_summary_range,
    _separate_summaries_and_new,
    _split_into_batches,
    _summarize_batch,
    compact_messages,
    microcompact_messages,
    trim_messages,
)


class RoughTokenEstimatorTest(unittest.TestCase):
    def test_estimate_returns_positive(self) -> None:
        est = RoughTokenEstimator()
        self.assertGreater(est.estimate("hello world"), 0)

    def test_estimate_empty_string(self) -> None:
        est = RoughTokenEstimator()
        self.assertEqual(est.estimate(""), 1)

    def test_estimate_chinese_text(self) -> None:
        est = RoughTokenEstimator()
        result = est.estimate("你好世界")
        self.assertGreater(result, 0)

    def test_estimate_chinese_higher_than_english(self) -> None:
        est = RoughTokenEstimator()
        chinese = est.estimate("你好你好你好你好你好你好你好你好")
        english = est.estimate("hello hello hello hello")
        self.assertGreater(chinese, english)

    def test_estimate_mixed_text(self) -> None:
        est = RoughTokenEstimator()
        result = est.estimate("Hello 你好 World 世界")
        self.assertGreater(result, 0)

    def test_is_cjk_recognizes_chinese(self) -> None:
        self.assertTrue(RoughTokenEstimator._is_cjk("你"))
        self.assertTrue(RoughTokenEstimator._is_cjk("。"))

    def test_is_cjk_rejects_english(self) -> None:
        self.assertFalse(RoughTokenEstimator._is_cjk("a"))
        self.assertFalse(RoughTokenEstimator._is_cjk(" "))


class MessageTokenCostTest(unittest.TestCase):
    def test_plain_message_cost(self) -> None:
        est = RoughTokenEstimator()
        msg = HumanMessage(content="hello")
        cost = _message_token_cost(msg, est)
        self.assertGreater(cost, 0)

    def test_tool_call_message_cost(self) -> None:
        est = RoughTokenEstimator()
        msg = AIMessage(
            content="",
            tool_calls=[{"name": "read_file", "args": {"path": "src/main.py"}, "id": "1"}],
        )
        cost = _message_token_cost(msg, est)
        self.assertGreater(cost, 0)


class TrimMessagesTest(unittest.TestCase):
    def test_no_trimming_when_within_budget(self) -> None:
        messages = [
            SystemMessage(content="system"),
            HumanMessage(content="hi"),
            AIMessage(content="hello"),
        ]
        result = trim_messages(messages, max_tokens=100_000)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], SystemMessage)

    def test_trimming_removes_early_messages(self) -> None:
        messages = [
            SystemMessage(content="system"),
        ]
        for i in range(20):
            messages.append(HumanMessage(content=f"message {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        result = trim_messages(messages, max_tokens=500)
        self.assertLess(len(result), len(messages))
        self.assertIsInstance(result[0], SystemMessage)
        self.assertIn("上下文裁剪", result[0].content)

    def test_preserves_system_message(self) -> None:
        messages = [
            SystemMessage(content="system prompt"),
            HumanMessage(content="x" * 10000),
            AIMessage(content="y" * 10000),
        ]
        result = trim_messages(messages, max_tokens=100)
        self.assertIsInstance(result[0], SystemMessage)
        self.assertIn("system prompt", result[0].content)
        self.assertIn("上下文裁剪", result[0].content)

    def test_empty_messages_returns_empty(self) -> None:
        result = trim_messages([], max_tokens=100)
        self.assertEqual(result, [])

    def test_only_system_message_within_budget(self) -> None:
        messages = [SystemMessage(content="system")]
        result = trim_messages(messages, max_tokens=100_000)
        self.assertEqual(len(result), 1)

    def test_recent_messages_preserved(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(10):
            messages.append(HumanMessage(content=f"msg {i} " + "z" * 1000))

        result = trim_messages(messages, max_tokens=500)
        last_human = [m for m in result if isinstance(m, HumanMessage)]
        if last_human:
            self.assertIn("9", last_human[-1].content)

    def test_safety_ratio_reduces_budget(self) -> None:
        messages = [
            SystemMessage(content="system"),
            HumanMessage(content="x" * 2000),
            AIMessage(content="y" * 2000),
        ]
        result_low = trim_messages(messages, max_tokens=1000, safety_ratio=0.1)
        result_high = trim_messages(messages, max_tokens=1000, safety_ratio=0.9)
        self.assertLessEqual(len(result_high), len(result_low))

    def test_force_trims_even_within_budget(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        result_no_force = trim_messages(messages, max_tokens=100_000)
        self.assertEqual(len(result_no_force), len(messages))

        result_force = trim_messages(messages, max_tokens=5000, force=True)
        self.assertLess(len(result_force), len(messages))
        placeholder_found = "上下文裁剪" in result_force[0].content
        self.assertTrue(placeholder_found)


class FormatMessagesForCompactTest(unittest.TestCase):
    def test_skips_system_messages(self) -> None:
        messages = [
            SystemMessage(content="system prompt"),
            HumanMessage(content="hello"),
        ]
        result = _format_messages_for_compact(messages)
        self.assertNotIn("system prompt", result)
        self.assertIn("hello", result)

    def test_formats_tool_calls(self) -> None:
        messages = [
            AIMessage(
                content="reading file",
                tool_calls=[{"name": "read_file", "args": {"path": "main.py"}, "id": "1"}],
            ),
        ]
        result = _format_messages_for_compact(messages)
        self.assertIn("read_file", result)
        self.assertIn("main.py", result)

    def test_truncates_long_tool_results(self) -> None:
        long_content = "x" * 2000
        messages = [
            ToolMessage(content=long_content, tool_call_id="1", name="read_file"),
        ]
        result = _format_messages_for_compact(messages)
        self.assertIn("truncated", result)
        self.assertNotIn("x" * 2000, result)


class ExtractRecentEditedPathsTest(unittest.TestCase):
    def test_extracts_write_file_paths(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "write_file", "args": {"path": "src/a.py", "content": "..."}, "id": "1"},
                    {"name": "write_file", "args": {"path": "src/b.py", "content": "..."}, "id": "2"},
                ],
            ),
        ]
        paths = _extract_recent_edited_paths(messages)
        self.assertEqual(set(paths), {"src/a.py", "src/b.py"})

    def test_extracts_replace_in_file_paths(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "replace_in_file", "args": {"path": "src/c.py"}, "id": "1"},
                ],
            ),
        ]
        paths = _extract_recent_edited_paths(messages)
        self.assertEqual(paths, ["src/c.py"])

    def test_deduplicates_paths(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "write_file", "args": {"path": "src/a.py"}, "id": "1"},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "write_file", "args": {"path": "src/a.py"}, "id": "2"},
                ],
            ),
        ]
        paths = _extract_recent_edited_paths(messages)
        self.assertEqual(paths, ["src/a.py"])

    def test_respects_max_paths(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "write_file", "args": {"path": f"src/{i}.py"}, "id": str(i)}
                    for i in range(10)
                ],
            ),
        ]
        paths = _extract_recent_edited_paths(messages, max_paths=3)
        self.assertEqual(len(paths), 3)

    def test_ignores_non_edit_tools(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_file", "args": {"path": "src/a.py"}, "id": "1"},
                    {"name": "list_files", "args": {"path": "."}, "id": "2"},
                ],
            ),
        ]
        paths = _extract_recent_edited_paths(messages)
        self.assertEqual(paths, [])


class BuildRehydrationMessagesTest(unittest.TestCase):
    def test_returns_rehydration_when_no_paths(self) -> None:
        result = _build_rehydration_messages([])
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], SystemMessage)
        self.assertIn("再水化", result[0].content)
        self.assertIsInstance(result[1], HumanMessage)
        self.assertIn("续接", result[1].content)

    def test_returns_rehydration_and_continuation(self) -> None:
        result = _build_rehydration_messages(["src/a.py", "src/b.py"])
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], SystemMessage)
        self.assertIn("再水化", result[0].content)
        self.assertIn("src/a.py", result[0].content)
        self.assertIsInstance(result[1], HumanMessage)
        self.assertIn("续接", result[1].content)


class CompactMessagesTest(unittest.TestCase):
    def _make_stub_model(self, summary_text: str = "## Technical Context\nTest project."):
        model = AsyncMock()
        model.ainvoke = AsyncMock(
            return_value=MagicMock(content=summary_text)
        )
        return model

    def test_no_compact_when_within_budget(self) -> None:
        messages = [
            SystemMessage(content="system"),
            HumanMessage(content="hi"),
            AIMessage(content="hello"),
        ]
        model = self._make_stub_model()
        result = asyncio.run(compact_messages(messages, model, max_tokens=100_000))
        self.assertEqual(len(result), 3)
        model.ainvoke.assert_not_called()

    def test_force_compact_even_within_budget(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(10):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model("## Technical Context\nTest.\n## Next Step\nContinue.")
        result_no_force = asyncio.run(compact_messages(messages, model, max_tokens=100_000))
        self.assertEqual(len(result_no_force), len(messages))

        result_force = asyncio.run(compact_messages(messages, model, max_tokens=100_000, force=True))
        self.assertLess(len(result_force), len(messages))
        model.ainvoke.assert_called_once()

    def test_compact_produces_summary(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model("## Technical Context\nTest.\n## Next Step\nContinue.")
        result = asyncio.run(compact_messages(messages, model, max_tokens=5000))

        self.assertLess(len(result), len(messages))
        self.assertIsInstance(result[0], SystemMessage)
        self.assertIn("system", result[0].content)
        self.assertIn("上下文压缩摘要", result[0].content)
        self.assertIn("Technical Context", result[0].content)
        self.assertIn("#1", result[0].content)

        self.assertGreaterEqual(model.ainvoke.call_count, 1)

    def test_compact_preserves_recent_messages(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model("## Technical Context\nTest.")
        result = asyncio.run(compact_messages(messages, model, max_tokens=5000))

        recent_msgs = [m for m in result if isinstance(m, HumanMessage)]
        if recent_msgs:
            last_content = recent_msgs[-1].content
            self.assertIn("19", last_content)

    def test_compact_adds_rehydration_when_edits_exist(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(10):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))
        messages.append(
            AIMessage(
                content="",
                tool_calls=[{"name": "write_file", "args": {"path": "src/main.py", "content": "code"}, "id": "1"}],
            )
        )
        messages.append(ToolMessage(content="ok", tool_call_id="1", name="write_file"))

        model = self._make_stub_model("## Technical Context\nTest.")
        result = asyncio.run(compact_messages(messages, model, max_tokens=2000))

        rehydration_msgs = [m for m in result if isinstance(m, SystemMessage) and "再水化" in m.content]
        self.assertEqual(len(rehydration_msgs), 1)
        self.assertIn("src/main.py", rehydration_msgs[0].content)

        continuation_msgs = [m for m in result if isinstance(m, HumanMessage) and "续接" in m.content]
        self.assertEqual(len(continuation_msgs), 1)

    def test_compact_falls_back_to_trim_on_llm_failure(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = AsyncMock()
        model.ainvoke = AsyncMock(side_effect=RuntimeError("API error"))

        result = asyncio.run(compact_messages(messages, model, max_tokens=500))

        self.assertLess(len(result), len(messages))
        self.assertIn("上下文裁剪", result[0].content)

    def test_compact_falls_back_to_trim_on_empty_summary(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model("")
        result = asyncio.run(compact_messages(messages, model, max_tokens=500))

        self.assertIn("上下文裁剪", result[0].content)

    def test_compact_falls_back_to_trim_when_still_over_budget(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        huge_summary = "x" * 10000
        model = self._make_stub_model(huge_summary)
        result = asyncio.run(compact_messages(messages, model, max_tokens=500))

        self.assertIn("上下文裁剪", result[0].content)

    def test_empty_messages_returns_empty(self) -> None:
        model = self._make_stub_model()
        result = asyncio.run(compact_messages([], model, max_tokens=100))
        self.assertEqual(result, [])

    def test_only_system_message_within_budget(self) -> None:
        messages = [SystemMessage(content="system")]
        model = self._make_stub_model()
        result = asyncio.run(compact_messages(messages, model, max_tokens=100_000))
        self.assertEqual(len(result), 1)

    def test_compact_system_prompt_contains_all_sections(self) -> None:
        sections = [
            "Technical Context",
            "Project Overview",
            "Files Examined",
            "Code Changes",
            "Debugging & Issues",
            "Current Status",
            "Pending Tasks",
            "User Preferences",
            "Key Decisions",
            "Next Step",
        ]
        for section in sections:
            self.assertIn(section, COMPACT_SYSTEM_PROMPT)

    def test_incremental_compact_preserves_old_summary(self) -> None:
        old_summary = SystemMessage(content="[上下文压缩摘要 #1]\n\n## Technical Context\nOld project.")
        messages = [SystemMessage(content="system"), old_summary]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model("## Technical Context\nNew work.\n## Next Step\nContinue.")
        result = asyncio.run(compact_messages(messages, model, max_tokens=5000))

        self.assertIn("上下文压缩摘要", result[0].content)
        self.assertIn("#1", result[0].content)
        self.assertIn("Old project", result[0].content)
        self.assertIn("#2", result[0].content)
        self.assertIn("New work", result[0].content)

    def test_incremental_compact_numbering_increments(self) -> None:
        s1 = SystemMessage(content="[上下文压缩摘要 #1]\n\n## Technical Context\nFirst.")
        s2 = SystemMessage(content="[上下文压缩摘要 #2]\n\n## Technical Context\nSecond.")
        messages = [SystemMessage(content="system"), s1, s2]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model("## Technical Context\nThird.\n## Next Step\nContinue.")
        result = asyncio.run(compact_messages(messages, model, max_tokens=5000))

        self.assertIn("上下文压缩摘要", result[0].content)
        self.assertIn("#3", result[0].content)

    def test_incremental_compact_no_new_messages_keeps_old_summaries(self) -> None:
        s1 = SystemMessage(content="[上下文压缩摘要 #1]\n\n## Technical Context\nOld.")
        messages = [SystemMessage(content="system"), s1]
        for i in range(COMPACT_KEEP_RECENT + 2):
            messages.append(HumanMessage(content=f"recent {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model("## Technical Context\nNew.\n## Next Step\nContinue.")
        result = asyncio.run(compact_messages(messages, model, max_tokens=100_000, force=True))

        self.assertIn("上下文压缩摘要", result[0].content)
        self.assertIn("#1", result[0].content)

    def test_meta_summary_merges_old_summaries(self) -> None:
        s1 = SystemMessage(content="[上下文压缩摘要 #1]\n\n" + "x" * 2000)
        s2 = SystemMessage(content="[上下文压缩摘要 #2]\n\n" + "y" * 2000)
        messages = [SystemMessage(content="system"), s1, s2]
        for i in range(20):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        call_count = 0

        async def mock_ainvoke(msgs):
            nonlocal call_count
            call_count += 1
            last = msgs[-1]
            if "SUMMARIES TO MERGE" in str(last.content):
                return MagicMock(content="## Technical Context\nMerged.\n## Next Step\nContinue.")
            return MagicMock(content="## Technical Context\nNew.\n## Next Step\nContinue.")

        model = AsyncMock()
        model.ainvoke = mock_ainvoke

        result = asyncio.run(compact_messages(messages, model, max_tokens=3000))

        self.assertIn("上下文压缩摘要", result[0].content)
        self.assertIn("合并", result[0].content)
        self.assertIn("#1-2", result[0].content)


class SeparateSummariesAndNewTest(unittest.TestCase):
    def test_separates_summaries_from_new(self) -> None:
        s1 = SystemMessage(content="[上下文压缩摘要 #1]\n\nSummary 1")
        s2 = SystemMessage(content="[上下文压缩摘要 #2]\n\nSummary 2")
        h1 = HumanMessage(content="hello")
        a1 = AIMessage(content="hi")

        summaries, new = _separate_summaries_and_new([s1, h1, s2, a1])
        self.assertEqual(len(summaries), 2)
        self.assertEqual(len(new), 2)
        self.assertIn(s1, summaries)
        self.assertIn(s2, summaries)
        self.assertIn(h1, new)
        self.assertIn(a1, new)

    def test_no_summaries(self) -> None:
        h1 = HumanMessage(content="hello")
        summaries, new = _separate_summaries_and_new([h1])
        self.assertEqual(len(summaries), 0)
        self.assertEqual(len(new), 1)

    def test_only_summaries(self) -> None:
        s1 = SystemMessage(content="[上下文压缩摘要 #1]\n\nSummary")
        summaries, new = _separate_summaries_and_new([s1])
        self.assertEqual(len(summaries), 1)
        self.assertEqual(len(new), 0)


class IsSummaryMessageTest(unittest.TestCase):
    def test_recognizes_summary(self) -> None:
        msg = SystemMessage(content="[上下文压缩摘要 #1]\n\nSummary")
        self.assertTrue(_is_summary_message(msg))

    def test_recognizes_merged_summary(self) -> None:
        msg = SystemMessage(content="[上下文压缩摘要 #1-3 合并]\n\nMerged")
        self.assertTrue(_is_summary_message(msg))

    def test_rejects_regular_system(self) -> None:
        msg = SystemMessage(content="system prompt")
        self.assertFalse(_is_summary_message(msg))

    def test_rejects_non_system(self) -> None:
        msg = HumanMessage(content="[上下文压缩摘要 #1]\n\nSummary")
        self.assertFalse(_is_summary_message(msg))


class NextSummaryNumberTest(unittest.TestCase):
    def test_no_summaries(self) -> None:
        self.assertEqual(_next_summary_number([]), 1)

    def test_single_summary(self) -> None:
        s1 = SystemMessage(content="[上下文压缩摘要 #1]\n\nSummary")
        self.assertEqual(_next_summary_number([s1]), 2)

    def test_multiple_summaries(self) -> None:
        s1 = SystemMessage(content="[上下文压缩摘要 #1]\n\nSummary")
        s2 = SystemMessage(content="[上下文压缩摘要 #2]\n\nSummary")
        self.assertEqual(_next_summary_number([s1, s2]), 3)

    def test_merged_summary(self) -> None:
        s1 = SystemMessage(content="[上下文压缩摘要 #1-3 合并]\n\nMerged")
        self.assertEqual(_next_summary_number([s1]), 4)


class ParseSummaryRangeTest(unittest.TestCase):
    def test_single_number(self) -> None:
        self.assertEqual(_parse_summary_range("[上下文压缩摘要 #1]\n\nSummary"), (1, 1))

    def test_range(self) -> None:
        self.assertEqual(_parse_summary_range("[上下文压缩摘要 #1-3 合并]\n\nMerged"), (1, 3))

    def test_no_prefix(self) -> None:
        self.assertIsNone(_parse_summary_range("regular content"))

    def test_invalid_format(self) -> None:
        self.assertIsNone(_parse_summary_range("[上下文压缩摘要 #abc]\n\nSummary"))


class CompactMaxInputTokensTest(unittest.TestCase):
    def _make_stub_model(self, summary_text: str = "## Technical Context\nTest.\n## Next Step\nContinue."):
        model = AsyncMock()
        model.ainvoke = AsyncMock(return_value=MagicMock(content=summary_text))
        return model

    def test_truncates_early_messages_to_fit_compact_model(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(30):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model()
        result = asyncio.run(compact_messages(
            messages, model, max_tokens=100_000,
            compact_max_input_tokens=5000,
            force=True,
        ))

        summary_msgs = [m for m in result if isinstance(m, SystemMessage) and "上下文压缩摘要" in m.content]
        self.assertEqual(len(summary_msgs), 1)
        self.assertGreaterEqual(model.ainvoke.call_count, 1)

    def test_compact_model_input_limit_too_small(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(10):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        model = self._make_stub_model()
        result = asyncio.run(compact_messages(
            messages, model, max_tokens=100_000,
            compact_max_input_tokens=10,
            force=True,
        ))

        self.assertIn("上下文裁剪", result[0].content)


class MicrocompactTest(unittest.TestCase):
    def _make_tool_messages(self, count: int, content_size: int = 10000) -> list[ToolMessage]:
        messages = []
        for i in range(count):
            line_count = content_size // 80
            lines = [f"line {j}: " + "x" * 70 for j in range(line_count)]
            content = "\n".join(lines)
            messages.append(ToolMessage(
                content=content,
                tool_call_id=f"tc_{i}",
                name="read_file" if i % 2 == 0 else "run_command",
            ))
        return messages

    def test_no_compact_when_few_tool_messages(self) -> None:
        messages = [HumanMessage(content="hi")]
        messages.extend(self._make_tool_messages(3))
        result = microcompact_messages(messages)
        self.assertEqual(len(result), len(messages))
        for i, msg in enumerate(result):
            if isinstance(msg, ToolMessage):
                self.assertFalse(str(msg.content).startswith("[工具结果已缓存]"))

    def test_compact_old_tool_results(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            messages = [HumanMessage(content="hi")]
            messages.extend(self._make_tool_messages(MICROCOMPACT_KEEP_RECENT + 4))
            result = microcompact_messages(messages, workspace_root=root)

        recent_tool_msgs = [m for m in result[-MICROCOMPACT_KEEP_RECENT:] if isinstance(m, ToolMessage)]
        self.assertEqual(len(recent_tool_msgs), MICROCOMPACT_KEEP_RECENT)

        old_tool_msgs = [m for m in result[:-MICROCOMPACT_KEEP_RECENT] if isinstance(m, ToolMessage)]
        cached_count = sum(1 for m in old_tool_msgs if str(m.content).startswith("[工具结果已缓存]"))
        self.assertGreater(cached_count, 0)

    def test_small_tool_results_not_compacted(self) -> None:
        messages = [HumanMessage(content="hi")]
        small_content = "x" * (MICROCOMPACT_TOOL_RESULT_THRESHOLD - 1)
        for i in range(MICROCOMPACT_KEEP_RECENT + 4):
            messages.append(ToolMessage(
                content=small_content,
                tool_call_id=f"tc_{i}",
                name="read_file",
            ))

        result = microcompact_messages(messages)
        for msg in result:
            if isinstance(msg, ToolMessage):
                self.assertFalse(str(msg.content).startswith("[工具结果已缓存]"))

    def test_persisted_file_exists(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            messages = [HumanMessage(content="hi")]
            messages.extend(self._make_tool_messages(MICROCOMPACT_KEEP_RECENT + 2))
            result = microcompact_messages(messages, workspace_root=root)

            cache_dir = root / ".code-agent" / "cache" / "tool-results"
            self.assertTrue(cache_dir.exists())
            cache_files = list(cache_dir.glob("*.txt"))
            self.assertGreater(len(cache_files), 0)

    def test_no_workspace_root_skips_persist(self) -> None:
        messages = [HumanMessage(content="hi")]
        messages.extend(self._make_tool_messages(MICROCOMPACT_KEEP_RECENT + 4))
        result = microcompact_messages(messages, workspace_root=None)

        for msg in result:
            if isinstance(msg, ToolMessage):
                self.assertFalse(str(msg.content).startswith("[工具结果已缓存]"))

    def test_compact_messages_uses_microcompact(self) -> None:
        """microcompact_messages 独立工作时正确持久化工具结果到磁盘。"""
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            messages = [SystemMessage(content="system")]
            for i in range(20):
                messages.append(HumanMessage(content=f"msg {i}"))
                messages.append(AIMessage(content=f"reply {i}"))
                messages.append(ToolMessage(
                    content="result " + "y" * 3000,
                    tool_call_id=f"tc_{i}",
                    name="read_file",
                ))

            # microcompact_messages 现在在 call_model 中独立运行，
            # 不再嵌入 compact_messages 内部
            result_with_root = microcompact_messages(messages, workspace_root=root)
            result_no_root = microcompact_messages(messages, workspace_root=None)

            # 有 workspace_root 时应该持久化到磁盘
            cache_dir = root / ".code-agent" / "cache" / "tool-results"
            self.assertTrue(cache_dir.exists())

            # 两种情况下消息数应该不变（microcompact 替换而不删除）
            self.assertEqual(len(result_with_root), len(messages))
            self.assertEqual(len(result_no_root), len(messages))


if __name__ == "__main__":
    unittest.main()


class SplitIntoBatchesTest(unittest.TestCase):
    def test_empty_messages_returns_empty(self) -> None:
        est = RoughTokenEstimator()
        result = _split_into_batches([], 1000, est)
        self.assertEqual(result, [])

    def test_single_message_fits_one_batch(self) -> None:
        est = RoughTokenEstimator()
        msgs = [HumanMessage(content="hello")]
        result = _split_into_batches(msgs, 1000, est)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), 1)

    def test_messages_split_into_multiple_batches(self) -> None:
        est = RoughTokenEstimator()
        msgs = [HumanMessage(content="x" * 1000) for _ in range(10)]
        result = _split_into_batches(msgs, 500, est)
        self.assertGreater(len(result), 1)

    def test_oversized_message_gets_own_batch(self) -> None:
        est = RoughTokenEstimator()
        msgs = [
            HumanMessage(content="short"),
            HumanMessage(content="y" * 5000),
            HumanMessage(content="also short"),
        ]
        result = _split_into_batches(msgs, 500, est)
        self.assertGreaterEqual(len(result), 2)

    def test_all_messages_preserved(self) -> None:
        est = RoughTokenEstimator()
        msgs = [HumanMessage(content=f"msg {i}") for i in range(5)]
        result = _split_into_batches(msgs, 1000, est)
        total = sum(len(batch) for batch in result)
        self.assertEqual(total, 5)


class SummarizeBatchTest(unittest.TestCase):
    def test_summarize_returns_text(self) -> None:
        model = AsyncMock()
        model.ainvoke = AsyncMock(return_value=MagicMock(content="## Technical Context\nTest."))
        est = RoughTokenEstimator()
        batch = [HumanMessage(content="hello"), AIMessage(content="world")]
        result = asyncio.run(_summarize_batch(batch, model, 0, 1, 100_000, est))
        self.assertIsNotNone(result)
        self.assertIn("Technical Context", result)

    def test_summarize_returns_none_on_failure(self) -> None:
        model = AsyncMock()
        model.ainvoke = AsyncMock(side_effect=RuntimeError("fail"))
        est = RoughTokenEstimator()
        batch = [HumanMessage(content="hello")]
        result = asyncio.run(_summarize_batch(batch, model, 0, 1, 100_000, est))
        self.assertIsNone(result)

    def test_summarize_truncates_large_tool_message(self) -> None:
        model = AsyncMock()
        model.ainvoke = AsyncMock(return_value=MagicMock(content="## Technical Context\nOk."))
        est = RoughTokenEstimator()
        big_content = "x" * (COMPACT_MAX_TOOL_MSG_CHARS + 1000)
        batch = [ToolMessage(content=big_content, tool_call_id="1", name="run_command")]
        result = asyncio.run(_summarize_batch(batch, model, 0, 1, 100_000, est))
        self.assertIsNotNone(result)
        call_args = model.ainvoke.call_args[0][0]
        last_msg = call_args[-1]
        self.assertNotIn(big_content, str(last_msg.content))


class MergeBatchSummariesTest(unittest.TestCase):
    def test_single_summary_returned_directly(self) -> None:
        model = AsyncMock()
        result = asyncio.run(_merge_batch_summaries(["## Technical Context\nOnly one."], model))
        self.assertEqual(result, "## Technical Context\nOnly one.")
        model.ainvoke.assert_not_called()

    def test_multiple_summaries_are_merged(self) -> None:
        model = AsyncMock()
        model.ainvoke = AsyncMock(return_value=MagicMock(content="## Technical Context\nMerged."))
        result = asyncio.run(_merge_batch_summaries(["Summary A", "Summary B"], model))
        self.assertIsNotNone(result)
        self.assertIn("Merged", result)
        model.ainvoke.assert_called_once()

    def test_merge_falls_back_to_concatenation(self) -> None:
        model = AsyncMock()
        model.ainvoke = AsyncMock(side_effect=RuntimeError("fail"))
        result = asyncio.run(_merge_batch_summaries(["Summary A", "Summary B"], model))
        self.assertIn("Summary A", result)
        self.assertIn("Summary B", result)


class BatchCompactIntegrationTest(unittest.TestCase):
    def test_batch_compact_with_many_messages(self) -> None:
        messages = [SystemMessage(content="system")]
        for i in range(40):
            messages.append(HumanMessage(content=f"msg {i} " + "x" * 500))
            messages.append(AIMessage(content=f"reply {i} " + "y" * 500))

        call_count = 0

        async def mock_ainvoke(msgs):
            nonlocal call_count
            call_count += 1
            last = msgs[-1]
            if "BATCH SUMMARIES" in str(last.content):
                return MagicMock(content="## Technical Context\nMerged batch.\n## Next Step\nContinue.")
            return MagicMock(content="## Technical Context\nBatch summary.\n## Next Step\nContinue.")

        model = AsyncMock()
        model.ainvoke = mock_ainvoke

        result = asyncio.run(compact_messages(messages, model, max_tokens=3000))
        self.assertLess(len(result), len(messages))
        self.assertIn("上下文压缩摘要", result[0].content)
        self.assertGreater(call_count, 1)
