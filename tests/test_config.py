from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from code_agent.config import AgentConfig


class AgentConfigTest(unittest.TestCase):
    def test_from_env_loads_expected_values(self) -> None:
        """验证 .env 中的值会被加载并转换成带类型的配置字段。"""
        with TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "LLM_API_KEY=test-key",
                        "LLM_MODEL_ID=test-model",
                        "LLM_TIMEOUT=12.5",
                        "LOG_TO_FILE=true",
                        "LOG_VERBOSE=false",
                    ]
                ),
                encoding="utf-8",
            )

            old_env = os.environ.copy()
            try:
                for key in [
                    "LLM_API_KEY",
                    "LLM_MODEL_ID",
                    "LLM_TIMEOUT",
                    "LOG_TO_FILE",
                    "LOG_VERBOSE",
                ]:
                    os.environ.pop(key, None)

                config = AgentConfig.from_env(env_path)
            finally:
                os.environ.clear()
                os.environ.update(old_env)

        self.assertEqual(config.llm_api_key, "test-key")
        self.assertEqual(config.llm_model_id, "test-model")
        self.assertEqual(config.llm_timeout, 12.5)
        self.assertTrue(config.log_to_file)
        self.assertFalse(config.log_verbose)
        self.assertEqual(config.tool_backend, "local")
        self.assertEqual(config.approval_mode, "task")


class ParseApprovalModeTest(unittest.TestCase):
    def test_defaults_to_task(self) -> None:
        from code_agent.config import _parse_approval_mode
        self.assertEqual(_parse_approval_mode(None), "task")
        self.assertEqual(_parse_approval_mode(""), "task")

    def test_accepts_valid_values(self) -> None:
        from code_agent.config import _parse_approval_mode
        self.assertEqual(_parse_approval_mode("never"), "never")
        self.assertEqual(_parse_approval_mode("auto"), "auto")
        self.assertEqual(_parse_approval_mode("FILE"), "file")
        self.assertEqual(_parse_approval_mode(" task "), "task")

    def test_rejects_invalid(self) -> None:
        from code_agent.config import _parse_approval_mode
        with self.assertRaises(ValueError):
            _parse_approval_mode("always")


if __name__ == "__main__":
    unittest.main()
