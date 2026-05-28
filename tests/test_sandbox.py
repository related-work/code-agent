from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from code_agent.sandbox import (
    SandboxConfig,
    _is_containerized,
    _parse_extra_binds,
    _probe_bwrap,
    build_bwrap_args,
    format_sandbox_status,
    get_sandbox_status,
    is_bwrap_available,
    reset_bwrap_probe,
)


class BwrapAvailabilityTest(unittest.TestCase):
    def test_is_bwrap_available_returns_bool(self) -> None:
        result = is_bwrap_available()
        self.assertIsInstance(result, bool)

    def test_probe_bwrap_returns_bool(self) -> None:
        reset_bwrap_probe()
        result = _probe_bwrap()
        self.assertIsInstance(result, bool)

    def test_probe_bwrap_is_cached(self) -> None:
        reset_bwrap_probe()
        result1 = _probe_bwrap()
        result2 = _probe_bwrap()
        self.assertEqual(result1, result2)

    def test_reset_probe_clears_cache(self) -> None:
        _probe_bwrap()
        reset_bwrap_probe()
        from code_agent.sandbox import _BWRAP_PROBED
        self.assertIsNone(_BWRAP_PROBED)


class ContainerDetectionTest(unittest.TestCase):
    def test_is_containerized_returns_bool(self) -> None:
        result = _is_containerized()
        self.assertIsInstance(result, bool)


class ParseExtraBindsTest(unittest.TestCase):
    def test_empty_string_returns_empty(self) -> None:
        self.assertEqual(_parse_extra_binds(""), [])

    def test_parses_ro_bind(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            result = _parse_extra_binds(f"{tmp_dir}:ro")
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0][0], Path(tmp_dir))
            self.assertEqual(result[0][1], "ro")

    def test_parses_rw_bind(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            result = _parse_extra_binds(f"{tmp_dir}:rw")
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0][1], "rw")

    def test_defaults_to_ro_when_no_mode(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            result = _parse_extra_binds(tmp_dir)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0][1], "ro")

    def test_skips_nonexistent_paths(self) -> None:
        result = _parse_extra_binds("/nonexistent_xyz:ro")
        self.assertEqual(len(result), 0)

    def test_parses_multiple_entries(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            subdir = Path(tmp_dir) / "sub"
            subdir.mkdir()
            result = _parse_extra_binds(f"{tmp_dir}:rw,{subdir}:ro")
            self.assertEqual(len(result), 2)


class BuildBwrapArgsTest(unittest.TestCase):
    def test_includes_ro_bind_root(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertIn("--ro-bind", args)
        idx = args.index("--ro-bind")
        self.assertEqual(args[idx + 1], "/")
        self.assertEqual(args[idx + 2], "/")

    def test_includes_workspace_bind(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            resolved = str(Path(tmp_dir).resolve())
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertIn("--bind", args)
        idx = args.index("--bind")
        self.assertEqual(args[idx + 1], resolved)
        self.assertEqual(args[idx + 2], resolved)

    def test_network_none_adds_unshare_net(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="none")
        self.assertIn("--unshare-net", args)

    def test_network_restricted_omits_unshare_net(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertNotIn("--unshare-net", args)

    def test_network_full_omits_unshare_net(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="full")
        self.assertNotIn("--unshare-net", args)

    def test_includes_cap_drop_all(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertIn("--cap-drop", args)
        idx = args.index("--cap-drop")
        self.assertEqual(args[idx + 1], "ALL")

    def test_includes_die_with_parent(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertIn("--die-with-parent", args)

    def test_includes_new_session(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertIn("--new-session", args)

    def test_includes_extra_binds(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            extra = Path(tmp_dir) / "extra"
            extra.mkdir()
            args = build_bwrap_args(Path(tmp_dir), network="restricted", extra_binds=f"{extra}:rw")
        args_str = " ".join(args)
        self.assertIn(str(extra), args_str)

    def test_ends_with_bash_c(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertIn("bash", args)
        self.assertIn("-c", args)
        cd_prefix = f"cd {Path(tmp_dir).resolve()} && $0"
        self.assertIn(cd_prefix, args)

    def test_no_unshare_pid(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertNotIn("--unshare-pid", args)

    def test_no_unshare_ipc(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertNotIn("--unshare-ipc", args)

    def test_no_unshare_user(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            args = build_bwrap_args(Path(tmp_dir), network="restricted")
        self.assertNotIn("--unshare-user", args)


class SandboxConfigTest(unittest.TestCase):
    def test_default_config(self) -> None:
        config = SandboxConfig(
            enabled=True,
            network="restricted",
            memory="1G",
            cpu_quota="50%",
            max_procs=100,
            extra_binds="",
        )
        self.assertTrue(config.enabled)
        self.assertEqual(config.network, "restricted")


class GetSandboxStatusTest(unittest.TestCase):
    def test_disabled_config_shows_disabled(self) -> None:
        config = SandboxConfig(
            enabled=False,
            network="restricted",
            memory="1G",
            cpu_quota="50%",
            max_procs=100,
            extra_binds="",
        )
        status = get_sandbox_status(config)
        self.assertFalse(status["sandbox_active"])

    def test_enabled_config_with_bwrap(self) -> None:
        config = SandboxConfig(
            enabled=True,
            network="restricted",
            memory="1G",
            cpu_quota="50%",
            max_procs=100,
            extra_binds="",
        )
        status = get_sandbox_status(config)
        if _probe_bwrap():
            self.assertTrue(status["sandbox_active"])
            self.assertEqual(status["network"], "restricted")


class FormatSandboxStatusTest(unittest.TestCase):
    def test_disabled_shows_disabled(self) -> None:
        config = SandboxConfig(
            enabled=False,
            network="restricted",
            memory="1G",
            cpu_quota="50%",
            max_procs=100,
            extra_binds="",
        )
        text = format_sandbox_status(config)
        self.assertIn("disabled", text)

    def test_enabled_shows_active(self) -> None:
        config = SandboxConfig(
            enabled=True,
            network="restricted",
            memory="1G",
            cpu_quota="50%",
            max_procs=100,
            extra_binds="",
        )
        text = format_sandbox_status(config)
        if _probe_bwrap():
            self.assertIn("active", text)
            self.assertIn("restricted", text)


class ConfigSandboxFieldsTest(unittest.TestCase):
    def test_sandbox_defaults_from_env(self) -> None:
        old_env = os.environ.copy()
        try:
            for key in [
                "LLM_API_KEY", "LLM_MODEL_ID", "LLM_BASE_URL",
                "SANDBOX_ENABLED", "SANDBOX_NETWORK", "SANDBOX_MEMORY",
                "SANDBOX_CPU_QUOTA", "SANDBOX_MAX_PROCS", "SANDBOX_EXTRA_BINDS",
            ]:
                os.environ.pop(key, None)

            os.environ["LLM_API_KEY"] = "test-key"
            os.environ["LLM_MODEL_ID"] = "test-model"

            from code_agent.config import AgentConfig
            config = AgentConfig.from_env()
        finally:
            os.environ.clear()
            os.environ.update(old_env)

        self.assertTrue(config.sandbox_enabled)
        self.assertEqual(config.sandbox_network, "restricted")
        self.assertEqual(config.sandbox_memory, "1G")
        self.assertEqual(config.sandbox_cpu_quota, "50%")
        self.assertEqual(config.sandbox_max_procs, 100)
        self.assertEqual(config.sandbox_extra_binds, "")

    def test_sandbox_network_validation(self) -> None:
        old_env = os.environ.copy()
        try:
            for key in [
                "LLM_API_KEY", "LLM_MODEL_ID", "LLM_BASE_URL",
                "SANDBOX_ENABLED", "SANDBOX_NETWORK", "SANDBOX_MEMORY",
                "SANDBOX_CPU_QUOTA", "SANDBOX_MAX_PROCS", "SANDBOX_EXTRA_BINDS",
            ]:
                os.environ.pop(key, None)

            os.environ["LLM_API_KEY"] = "test-key"
            os.environ["LLM_MODEL_ID"] = "test-model"
            os.environ["SANDBOX_NETWORK"] = "invalid"

            from code_agent.config import AgentConfig
            with self.assertRaises(ValueError):
                AgentConfig.from_env()
        finally:
            os.environ.clear()
            os.environ.update(old_env)


if __name__ == "__main__":
    unittest.main()
