from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value)


VALID_APPROVAL_MODES = {"never", "auto", "file", "task"}


def _parse_approval_mode(value: str | None) -> str:
    if value is None or not value.strip():
        return "task"
    mode = value.strip().lower()
    if mode in VALID_APPROVAL_MODES:
        return mode
    raise ValueError(f"APPROVAL_MODE must be one of {', '.join(sorted(VALID_APPROVAL_MODES))}, got: {mode}")


GLOBAL_CONFIG_DIR = Path.home() / ".config" / "code-agent"


def _resolve_env_paths(env_path: str | Path | None) -> list[Path]:
    """按优先级返回 .env 候选路径列表。"""
    if env_path is not None:
        return [Path(env_path)]
    return [Path(".env"), GLOBAL_CONFIG_DIR / ".env"]


def load_env_file(env_path: Path) -> bool:
    """把本地 .env 文件中的键值对加载到进程环境变量中，返回是否成功加载。"""
    if not env_path.exists():
        return False

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
    return True


@dataclass(frozen=True, slots=True)
class AgentConfig:
    llm_api_key: str
    llm_model_id: str
    llm_base_url: str | None
    llm_timeout: float
    llm_max_context_tokens: int
    log_to_file: bool
    log_verbose: bool
    tool_backend: str
    mcp_server_name: str
    mcp_filesystem_command: str
    mcp_filesystem_package: str
    sandbox_enabled: bool
    sandbox_network: str
    sandbox_memory: str
    sandbox_cpu_quota: str
    sandbox_max_procs: int
    sandbox_extra_binds: str
    approval_mode: str
    loaded_from: Path | None = None

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "AgentConfig":
        """从环境变量和 .env 文件构建并校验配置对象。

        .env 查找顺序：
        1. env_path 显式指定时，只使用该路径
        2. 当前目录下的 .env
        3. ~/.config/code-agent/.env
        """
        loaded_from: Path | None = None
        for candidate in _resolve_env_paths(env_path):
            if load_env_file(candidate):
                loaded_from = candidate
                break

        llm_api_key = os.environ.get("LLM_API_KEY", "").strip()
        llm_model_id = os.environ.get("LLM_MODEL_ID", "").strip()

        missing = [
            name
            for name, value in {
                "LLM_API_KEY": llm_api_key,
                "LLM_MODEL_ID": llm_model_id,
            }.items()
            if not value
        ]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"Missing required environment variables: {joined}")

        llm_base_url = os.environ.get("LLM_BASE_URL", "").strip() or None
        tool_backend = os.environ.get("TOOL_BACKEND", "local").strip().lower() or "local"
        if tool_backend not in {"local", "mcp"}:
            raise ValueError("TOOL_BACKEND 只允许 local 或 mcp")

        sandbox_network = os.environ.get("SANDBOX_NETWORK", "restricted").strip().lower()
        if sandbox_network not in {"none", "restricted", "full"}:
            raise ValueError("SANDBOX_NETWORK 只允许 none、restricted 或 full")

        return cls(
            llm_api_key=llm_api_key,
            llm_model_id=llm_model_id,
            llm_base_url=llm_base_url,
            llm_timeout=_parse_float(os.environ.get("LLM_TIMEOUT"), default=60.0),
            llm_max_context_tokens=int(
                os.environ.get("LLM_MAX_CONTEXT_TOKENS", "97280").strip()
            ),
            log_to_file=_parse_bool(os.environ.get("LOG_TO_FILE"), default=False),
            log_verbose=_parse_bool(os.environ.get("LOG_VERBOSE"), default=False),
            tool_backend=tool_backend,
            mcp_server_name=os.environ.get("MCP_SERVER_NAME", "filesystem").strip() or "filesystem",
            mcp_filesystem_command=os.environ.get("MCP_FILESYSTEM_COMMAND", "npx").strip() or "npx",
            mcp_filesystem_package=(
                os.environ.get(
                    "MCP_FILESYSTEM_PACKAGE",
                    "@modelcontextprotocol/server-filesystem@2025.8.21",
                ).strip()
                or "@modelcontextprotocol/server-filesystem@2025.8.21"
            ),
            sandbox_enabled=_parse_bool(os.environ.get("SANDBOX_ENABLED"), default=True),
            sandbox_network=sandbox_network,
            sandbox_memory=os.environ.get("SANDBOX_MEMORY", "8G").strip(),
            sandbox_cpu_quota=os.environ.get("SANDBOX_CPU_QUOTA", "50%").strip(),
            sandbox_max_procs=_parse_int(os.environ.get("SANDBOX_MAX_PROCS"), default=100),
            sandbox_extra_binds=os.environ.get("SANDBOX_EXTRA_BINDS", "").strip(),
            approval_mode=_parse_approval_mode(os.environ.get("APPROVAL_MODE")),
            loaded_from=loaded_from,
        )
