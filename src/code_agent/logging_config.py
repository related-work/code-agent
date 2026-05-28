from __future__ import annotations

import logging
from pathlib import Path

from code_agent.config import GLOBAL_CONFIG_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_initialized = False


def setup_logging(
    *,
    log_to_file: bool = False,
    log_verbose: bool = False,
    workspace_root: Path | None = None,
) -> None:
    """根据配置初始化全局日志系统。

    Parameters
    ----------
    log_to_file : bool
        为 True 时额外写入日志文件。
    log_verbose : bool
        为 True 时控制台输出 DEBUG 级别；否则控制台只输出 WARNING 及以上。
    workspace_root : Path | None
        工作区根目录，日志文件优先写入 ``.code-agent/logs/``，
        回退到 ``~/.config/code-agent/logs/``。
    """
    global _initialized
    if _initialized:
        return
    _initialized = True

    root_logger = logging.getLogger("code_agent")
    root_logger.setLevel(logging.DEBUG)

    console_level = logging.DEBUG if log_verbose else logging.WARNING
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root_logger.addHandler(console_handler)

    if log_to_file:
        log_dir = _resolve_log_dir(workspace_root)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "code-agent.log"

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        root_logger.addHandler(file_handler)

        root_logger.info("日志文件: %s", log_file)


def _resolve_log_dir(workspace_root: Path | None) -> Path:
    """按优先级确定日志目录。"""
    if workspace_root is not None:
        candidate = workspace_root / ".code-agent" / "logs"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            pass

    return GLOBAL_CONFIG_DIR / "logs"


def get_logger(name: str) -> logging.Logger:
    """获取 code_agent 命名空间下的子 logger。"""
    if not name.startswith("code_agent."):
        name = f"code_agent.{name}"
    return logging.getLogger(name)
