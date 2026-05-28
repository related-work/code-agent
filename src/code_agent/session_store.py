from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from langchain_core.messages import AnyMessage, messages_from_dict, messages_to_dict

logger = logging.getLogger("code_agent.session_store")

TOOL_RESULT_CACHE_DIR = Path(".code-agent") / "cache" / "tool-results"


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_json_dumps(obj: Any, **kwargs: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2, **kwargs)
    except (TypeError, ValueError, OverflowError):
        return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    tmp_path = path.with_suffix(".tmp")
    try:
        tmp_path.write_text(text, encoding=encoding)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass(frozen=True, slots=True)
class SessionStore:
    """负责把多轮对话历史落盘到工作区，并在启动时恢复。"""

    workspace_root: Path
    session_id: str = "default"

    def __post_init__(self) -> None:
        """校验会话标识，避免生成含路径语义的文件名。"""
        if not self.session_id.strip():
            raise ValueError("session_id 不能为空")
        if not SESSION_ID_PATTERN.fullmatch(self.session_id):
            raise ValueError("session_id 只允许字母、数字、点、下划线和短横线")

    @property
    def session_dir(self) -> Path:
        """返回会话文件所在目录。"""
        return self.workspace_root / ".code-agent" / "sessions"

    @property
    def session_path(self) -> Path:
        """返回当前会话的持久化文件路径。"""
        return self.session_dir / f"{self.session_id}.json"

    def _load_payload(self) -> dict[str, Any] | None:
        if not self.session_path.exists():
            return None
        try:
            raw = self.session_path.read_text(encoding="utf-8")
            return json.loads(raw)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            logger.warning("会话文件损坏，将使用空历史: %s: %s", self.session_path, exc)
            return None

    def list_session_ids(self) -> list[str]:
        """列出当前工作区下已存在的会话标识。"""
        if not self.session_dir.exists():
            return []

        session_ids: list[str] = []
        for path in sorted(self.session_dir.glob("*.json")):
            session_ids.append(path.stem)
        return session_ids

    def list_sessions(self) -> list[dict[str, Any]]:
        """列出当前工作区下所有会话的元信息，按修改时间倒序。

        返回每条记录包含:
          - session_id: 会话标识
          - message_count: 消息数量
          - event_count: 事件数量
          - active_skill: 激活的 skill
          - mtime: 文件修改时间戳
          - first_user_msg: 首条用户消息摘要
        """
        if not self.session_dir.exists():
            return []

        result: list[dict[str, Any]] = []
        for path in self.session_dir.glob("*.json"):
            try:
                raw = path.read_text(encoding="utf-8")
                payload = json.loads(raw)
                first_msg = self._extract_first_user_msg(payload.get("messages", []))
                result.append({
                    "session_id": path.stem,
                    "message_count": payload.get("message_count", 0),
                    "event_count": payload.get("event_count", 0),
                    "active_skill": payload.get("active_skill"),
                    "mtime": path.stat().st_mtime,
                    "first_user_msg": first_msg,
                })
            except Exception as exc:
                logger.warning("list_sessions: 跳过损坏的会话 %s: %s", path, exc)
                result.append({
                    "session_id": path.stem,
                    "message_count": 0,
                    "event_count": 0,
                    "active_skill": None,
                    "mtime": path.stat().st_mtime,
                    "first_user_msg": "",
                })
        result.sort(key=lambda s: s["mtime"], reverse=True)
        return result

    @staticmethod
    def _extract_first_user_msg(serialized_messages: list[dict], max_len: int = 60) -> str:
        """从序列化消息中提取首条 HumanMessage 的内容摘要。"""
        for msg in serialized_messages:
            if isinstance(msg, dict) and msg.get("type") == "human":
                content = msg.get("data", {}).get("content", "")
                if isinstance(content, str) and content.strip():
                    text = content.strip()
                    return text[:max_len] + ("..." if len(text) > max_len else "")
        return ""

    def load_history(self) -> list[AnyMessage]:
        """从磁盘加载历史消息，不存在或损坏时返回空历史。"""
        payload = self._load_payload()
        if payload is None:
            return []
        try:
            serialized_messages = payload.get("messages", [])
            return list(messages_from_dict(serialized_messages))
        except Exception as exc:
            logger.warning("load_history: 消息反序列化失败: %s", exc)
            return []

    def load_events(self) -> list[dict[str, Any]]:
        """从磁盘加载工具调用和验证事件，不存在或损坏时返回空列表。"""
        payload = self._load_payload()
        if payload is None:
            return []
        events = payload.get("events", [])
        if isinstance(events, list):
            return events
        return []

    def load_active_skill(self) -> str | None:
        """从磁盘加载当前会话启用的 skill。"""
        payload = self._load_payload()
        if payload is None:
            return None
        active_skill = payload.get("active_skill")
        if isinstance(active_skill, str) and active_skill.strip():
            return active_skill.strip()
        return None

    def save_session(
        self,
        history: list[AnyMessage],
        events: list[dict[str, Any]],
        active_skill: str | None = None,
        todo_items: list[dict] | None = None,
    ) -> None:
        """把历史消息和事件日志一起写入磁盘（原子写入 + 异常保护）。"""
        try:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "session_id": self.session_id,
                "active_skill": active_skill,
                "message_count": len(history),
                "event_count": len(events),
                "messages": messages_to_dict(history),
                "events": events,
            }
            if todo_items is not None:
                payload["todo_items"] = todo_items
            _atomic_write_text(
                self.session_path,
                _safe_json_dumps(payload),
            )
            logger.debug("save_session: %s, %d messages, %d events", self.session_id, len(history), len(events))
        except Exception as exc:
            logger.error("save_session: 落盘失败: %s", exc)

    def save_history(self, history: list[AnyMessage]) -> None:
        """兼容旧调用，仅写入历史消息，不附带事件日志。"""
        self.save_session(history, self.load_events(), self.load_active_skill())

    def load_todo_items(self) -> list[dict]:
        """从磁盘加载持久化的 todo 列表。"""
        payload = self._load_payload()
        if payload is None:
            return []
        items = payload.get("todo_items", [])
        return items if isinstance(items, list) else []

    def reset_history(self) -> None:
        """删除当前会话的持久化文件及所有关联数据（缓存、归档），彻底清空该会话。"""
        import shutil

        if self.session_path.exists():
            self.session_path.unlink()
            logger.info("reset_history: 已删除 %s", self.session_path)

        if self.archive_dir.exists():
            shutil.rmtree(self.archive_dir, ignore_errors=True)
            logger.info("reset_history: 已删除归档 %s", self.archive_dir)

        cache_dir = self.workspace_root / TOOL_RESULT_CACHE_DIR
        if cache_dir.exists():
            for item in cache_dir.iterdir():
                try:
                    if item.is_file():
                        item.unlink()
                except OSError:
                    pass
            logger.info("reset_history: 已清理工具缓存 %s", cache_dir)

    # --- archive -----------------------------------------------------------

    @property
    def archive_dir(self) -> Path:
        return self.session_dir / f"{self.session_id}.archives"

    def save_archive(
        self,
        history: list[AnyMessage],
        events: list[dict[str, Any]],
        reason: str = "manual",
    ) -> Path | None:
        """将完整历史归档到独立文件，返回归档路径。失败时返回 None。"""
        try:
            self.archive_dir.mkdir(parents=True, exist_ok=True)

            ts = int(time.time() * 1000)
            filename = f"{ts}.json"
            archive_path = self.archive_dir / filename

            payload = {
                "session_id": self.session_id,
                "archived_at": ts,
                "reason": reason,
                "message_count": len(history),
                "event_count": len(events),
                "messages": messages_to_dict(history),
                "events": events,
            }
            _atomic_write_text(
                archive_path,
                _safe_json_dumps(payload),
            )
            logger.info(
                "save_archive: %s, %d messages, reason=%s",
                archive_path, len(history), reason,
            )
            return archive_path
        except Exception as exc:
            logger.error("save_archive: 归档失败: %s", exc)
            return None

    def list_archives(self) -> list[dict[str, Any]]:
        """列出所有归档文件的元信息，按时间倒序。"""
        if not self.archive_dir.exists():
            return []

        result: list[dict[str, Any]] = []
        for path in sorted(self.archive_dir.glob("*.json"), reverse=True):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                result.append({
                    "filename": path.name,
                    "archived_at": payload.get("archived_at", 0),
                    "reason": payload.get("reason", ""),
                    "message_count": payload.get("message_count", 0),
                    "event_count": payload.get("event_count", 0),
                })
            except Exception as exc:
                logger.warning("list_archives: 跳过损坏的归档 %s: %s", path, exc)
        return result

    def load_archive(self, filename: str) -> tuple[list[AnyMessage], list[dict[str, Any]]]:
        """加载指定归档文件，返回 (history, events)。"""
        archive_path = self.archive_dir / filename
        if not archive_path.exists():
            raise FileNotFoundError(f"归档文件不存在: {archive_path}")

        payload = json.loads(archive_path.read_text(encoding="utf-8"))
        messages = list(messages_from_dict(payload.get("messages", [])))
        events = payload.get("events", [])
        return messages, events

    def delete_archive(self, filename: str) -> None:
        """删除指定归档文件。"""
        archive_path = self.archive_dir / filename
        if archive_path.exists():
            archive_path.unlink()
            logger.info("delete_archive: 已删除 %s", archive_path)
