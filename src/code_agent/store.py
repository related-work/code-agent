"""存储抽象层：统一 FileStore (JSON) 和 SqlStore (SQLite) 接口。

CLI 和 API 通过同一套接口操作会话/消息/事件，互不耦合。
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    messages_from_dict,
    messages_to_dict,
    ToolMessage,
)

logger = logging.getLogger("code_agent.store")


# ---------------------------------------------------------------------------
# 协议
# ---------------------------------------------------------------------------


class AbstractStore(ABC):
    """会话持久化存储的抽象接口。"""

    @abstractmethod
    def list_sessions(self) -> list[dict[str, Any]]:
        """列出所有会话元信息。"""
        ...

    @abstractmethod
    def create_session(self, session_id: str) -> None:
        """创建新会话。"""
        ...

    @abstractmethod
    def delete_session(self, session_id: str) -> None:
        """删除会话及所有关联数据。"""
        ...

    @abstractmethod
    def session_exists(self, session_id: str) -> bool:
        """检查会话是否存在。"""
        ...

    @abstractmethod
    def load_history(self, session_id: str) -> list[AnyMessage]:
        """加载会话历史消息。"""
        ...

    @abstractmethod
    def save_session(
        self,
        session_id: str,
        history: list[AnyMessage],
        events: list[dict[str, Any]],
        active_skill: str | None = None,
        todo_items: list[dict] | None = None,
    ) -> None:
        """持久化会话的完整状态。"""
        ...

    @abstractmethod
    def load_events(self, session_id: str) -> list[dict[str, Any]]:
        """加载会话事件。"""
        ...

    @abstractmethod
    def load_active_skill(self, session_id: str) -> str | None:
        """加载会话的当前 skill。"""
        ...

    @abstractmethod
    def load_todo_items(self, session_id: str) -> list[dict]:
        """加载会话的 todo 列表。"""
        ...

    # ---- 以下为 SQL Web 模式的异步方法 (FileStore 同步实现，SqlStore 异步实现) ----

    async def alist_sessions(self) -> list[dict[str, Any]]:
        return self.list_sessions()

    async def acreate_session(self, session_id: str) -> None:
        self.create_session(session_id)

    async def adelete_session(self, session_id: str) -> None:
        self.delete_session(session_id)

    async def asession_exists(self, session_id: str) -> bool:
        return self.session_exists(session_id)

    async def aload_history(self, session_id: str) -> list[AnyMessage]:
        return self.load_history(session_id)

    async def asave_session(
        self,
        session_id: str,
        history: list[AnyMessage],
        events: list[dict[str, Any]],
        active_skill: str | None = None,
        todo_items: list[dict] | None = None,
    ) -> None:
        self.save_session(session_id, history, events, active_skill, todo_items)

    async def aload_events(self, session_id: str) -> list[dict[str, Any]]:
        return self.load_events(session_id)

    async def aload_active_skill(self, session_id: str) -> str | None:
        return self.load_active_skill(session_id)

    async def aload_todo_items(self, session_id: str) -> list[dict]:
        return self.load_todo_items(session_id)


# ---------------------------------------------------------------------------
# FileStore — 基于现有 SessionStore，CLI 不受影响
# ---------------------------------------------------------------------------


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


class FileStore(AbstractStore):
    """JSON 文件存储实现，与现有 CLI SessionStore 行为一致。

    文件结构: .code-agent/sessions/{session_id}.json
    """

    def __init__(self, workspace_root: Path) -> None:
        self._workspace_root = workspace_root
        self._sessions_dir = workspace_root / ".code-agent" / "sessions"

    def _session_path(self, session_id: str) -> Path:
        return self._sessions_dir / f"{session_id}.json"

    def _load_payload(self, session_id: str) -> dict[str, Any] | None:
        path = self._session_path(session_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            logger.warning("会话文件损坏: %s: %s", path, exc)
            return None

    # ---- 会话 ----

    def list_sessions(self) -> list[dict[str, Any]]:
        if not self._sessions_dir.exists():
            return []

        result: list[dict[str, Any]] = []
        for path in sorted(self._sessions_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                first_msg = ""
                for m in payload.get("messages", []):
                    if isinstance(m, dict) and m.get("type") == "human":
                        c = m.get("data", {}).get("content", "")
                        if isinstance(c, str) and c.strip():
                            first_msg = c.strip()[:60] + ("..." if len(c.strip()) > 60 else "")
                        break

                mtime = path.stat().st_mtime
                result.append({
                    "session_id": path.stem,
                    "message_count": payload.get("message_count", 0),
                    "event_count": payload.get("event_count", 0),
                    "active_skill": payload.get("active_skill"),
                    "first_user_msg": first_msg,
                    "mtime": mtime,
                    "mtime_str": datetime.datetime.fromtimestamp(mtime).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ) if mtime else "",
                })
            except Exception as exc:
                logger.warning("list_sessions: 跳过损坏的会话 %s: %s", path, exc)
        result.sort(key=lambda s: s["mtime"], reverse=True)
        return result

    def create_session(self, session_id: str) -> None:
        path = self._session_path(session_id)
        if not path.exists():
            self._sessions_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "session_id": session_id,
                "active_skill": None,
                "message_count": 0,
                "event_count": 0,
                "messages": [],
                "events": [],
            }
            _atomic_write_text(path, _safe_json_dumps(payload))

    def delete_session(self, session_id: str) -> None:
        import shutil
        path = self._session_path(session_id)
        if path.exists():
            path.unlink()
        archive_dir = self._sessions_dir / f"{session_id}.archives"
        if archive_dir.exists():
            shutil.rmtree(archive_dir, ignore_errors=True)

    def session_exists(self, session_id: str) -> bool:
        return self._session_path(session_id).exists()

    # ---- 消息 ----

    def load_history(self, session_id: str) -> list[AnyMessage]:
        payload = self._load_payload(session_id)
        if payload is None:
            return []
        try:
            return list(messages_from_dict(payload.get("messages", [])))
        except Exception as exc:
            logger.warning("load_history: 反序列化失败: %s", exc)
            return []

    def save_session(
        self,
        session_id: str,
        history: list[AnyMessage],
        events: list[dict[str, Any]],
        active_skill: str | None = None,
        todo_items: list[dict] | None = None,
    ) -> None:
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "session_id": session_id,
            "active_skill": active_skill,
            "message_count": len(history),
            "event_count": len(events),
            "messages": messages_to_dict(history),
            "events": events,
        }
        if todo_items is not None:
            payload["todo_items"] = todo_items
        _atomic_write_text(self._session_path(session_id), _safe_json_dumps(payload))

    def load_events(self, session_id: str) -> list[dict[str, Any]]:
        payload = self._load_payload(session_id)
        if payload is None:
            return []
        events = payload.get("events", [])
        return events if isinstance(events, list) else []

    def load_active_skill(self, session_id: str) -> str | None:
        payload = self._load_payload(session_id)
        if payload is None:
            return None
        skill = payload.get("active_skill")
        return skill if isinstance(skill, str) and skill.strip() else None

    def load_todo_items(self, session_id: str) -> list[dict]:
        payload = self._load_payload(session_id)
        if payload is None:
            return []
        items = payload.get("todo_items", [])
        return items if isinstance(items, list) else []


# ---------------------------------------------------------------------------
# SqlStore — SQLite 存储，为 Web API 优化
# ---------------------------------------------------------------------------


try:
    import aiosqlite
    _HAS_AIOSQLITE = True
except ImportError:
    aiosqlite = None  # type: ignore
    _HAS_AIOSQLITE = False


_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS sessions (
    id            TEXT PRIMARY KEY,
    workspace     TEXT NOT NULL DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    active_skill  TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK(role IN ('human','ai','tool','system')),
    content         TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT,
    tool_call_id    TEXT,
    tool_name       TEXT,
    msg_id          TEXT,
    seq             INTEGER NOT NULL DEFAULT 0,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, seq);

CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    kind            TEXT NOT NULL CHECK(kind IN ('tool_call','tool_result')),
    name            TEXT NOT NULL DEFAULT '',
    args_json       TEXT,
    tool_call_id    TEXT,
    content_summary TEXT,
    seq             INTEGER NOT NULL DEFAULT 0,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, seq);

CREATE TABLE IF NOT EXISTS todo_items (
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    todo_id     TEXT NOT NULL,
    "desc"      TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','in_progress','done')),
    sort_order  INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL,
    PRIMARY KEY (session_id, todo_id)
);
"""


def _role_for_msg(msg: AnyMessage) -> str:
    """LangChain message → SQL role string."""
    cls_name = msg.__class__.__name__
    if cls_name == "HumanMessage":
        return "human"
    if cls_name == "AIMessage":
        return "ai"
    if cls_name == "ToolMessage":
        return "tool"
    if cls_name == "SystemMessage":
        return "system"
    return "human"


class SqlStore(AbstractStore):
    """SQLite 异步存储实现。所有公开 sync 方法内部用 asyncio.run() 适配。

    数据文件: .code-agent/agent.db
    """

    def __init__(self, workspace_root: Path) -> None:
        if not _HAS_AIOSQLITE:
            raise ImportError("SqlStore requires aiosqlite. pip install aiosqlite")
        self._workspace_root = workspace_root
        self._db_path = workspace_root / ".code-agent" / "agent.db"
        self._conn: Any = None

    # ---- 连接管理 ----

    async def open(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self._db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.execute("PRAGMA foreign_keys=ON")
        await self._conn.executescript(_SQLITE_DDL)
        await self._conn.commit()

        # 首次启动时自动迁移已有 JSON 会话
        await self._migrate_json_sessions()
        logger.info("SqlStore 已打开: %s", self._db_path)

    async def _migrate_json_sessions(self) -> None:
        """将 .code-agent/sessions/*.json 中的旧会话导入 SQLite，已存在则跳过。"""
        sessions_dir = self._workspace_root / ".code-agent" / "sessions"
        if not sessions_dir.exists():
            return

        from langchain_core.messages import messages_from_dict

        migrated = 0
        for path in sorted(sessions_dir.glob("*.json")):
            sid = path.stem
            # 跳过已迁移的会话
            async with self._conn.execute(
                "SELECT 1 FROM sessions WHERE id=?", (sid,),
            ) as cursor:
                if await cursor.fetchone():
                    continue

            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("迁移: 跳过损坏的会话 %s: %s", path, exc)
                continue

            mtime = path.stat().st_mtime
            active_skill = payload.get("active_skill")
            messages_data = payload.get("messages", [])
            events_data = payload.get("events", [])
            todo_items = payload.get("todo_items", [])

            # 写入 session 记录
            await self._conn.execute(
                "INSERT OR IGNORE INTO sessions (id, workspace, created_at, updated_at, active_skill) "
                "VALUES (?,?,?,?,?)",
                (sid, str(self._workspace_root), mtime, mtime, active_skill),
            )

            # 写入消息 — 复用 asave_session 的序列化路径
            serialized = messages_from_dict(messages_data)
            now = time.time()
            for i, msg_obj in enumerate(serialized):
                role = _role_for_msg(msg_obj)
                content = str(getattr(msg_obj, "content", "") or "")
                msg_id = getattr(msg_obj, "id", None)

                tool_calls_json = None
                tc = getattr(msg_obj, "tool_calls", None)
                if tc:
                    tool_calls_json = json.dumps(tc, ensure_ascii=False)

                tool_call_id = getattr(msg_obj, "tool_call_id", None)
                tool_name = getattr(msg_obj, "name", None)

                await self._conn.execute(
                    """INSERT INTO messages (session_id, role, content, tool_calls_json,
                       tool_call_id, tool_name, msg_id, seq, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (sid, role, content, tool_calls_json,
                     tool_call_id, tool_name, msg_id, i, now),
                )
            # 写入事件
            for i, evt in enumerate(events_data):
                await self._conn.execute(
                    """INSERT INTO events (session_id, kind, name, args_json, tool_call_id,
                       content_summary, seq, created_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (sid, evt.get("kind", ""), evt.get("name", ""),
                     json.dumps(evt.get("args", {})) if "args" in evt else None,
                     evt.get("tool_call_id", ""), evt.get("content_summary", ""),
                     i, now),
                )

            # 写入 todo
            for i, item in enumerate(todo_items):
                await self._conn.execute(
                    "INSERT INTO todo_items (session_id, todo_id, \"desc\", status, sort_order, created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (sid, item.get("id", str(i + 1)), item.get("desc", ""),
                     item.get("status", "pending"), i, now),
                )

            await self._conn.commit()
            migrated += 1
            logger.info("迁移完成: %s (%d 条消息)", sid, len(serialized))

        if migrated:
            logger.info("JSON → SQLite 迁移总计: %d 个会话", migrated)

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _conn_sync(self):
        """获取连接（同步上下文用，需每次 run）。"""
        return self._conn

    # ---- 会话 ----

    def list_sessions(self) -> list[dict[str, Any]]:
        return asyncio.run(self.alist_sessions())

    async def alist_sessions(self) -> list[dict[str, Any]]:
        async with self._conn.execute("""
            SELECT s.*, COUNT(m.id) AS message_count
            FROM sessions s LEFT JOIN messages m ON m.session_id = s.id
            GROUP BY s.id ORDER BY s.updated_at DESC
        """) as cursor:
            rows = await cursor.fetchall()

        result: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            async with self._conn.execute(
                "SELECT content FROM messages WHERE session_id=? AND role='human' ORDER BY seq LIMIT 1",
                (d["id"],),
            ) as c:
                first = await c.fetchone()
            first_user_msg = (first["content"] or "")[:60] if first else ""
            mtime = d["updated_at"]
            result.append({
                "session_id": d["id"],
                "message_count": d["message_count"] or 0,
                "event_count": 0,
                "active_skill": d["active_skill"],
                "first_user_msg": first_user_msg,
                "mtime": mtime,
                "mtime_str": datetime.datetime.fromtimestamp(mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ) if mtime else "",
            })
        return result

    def create_session(self, session_id: str) -> None:
        asyncio.run(self.acreate_session(session_id))

    async def acreate_session(self, session_id: str) -> None:
        now = time.time()
        await self._conn.execute(
            "INSERT OR IGNORE INTO sessions (id, workspace, created_at, updated_at) VALUES (?,?,?,?)",
            (session_id, str(self._workspace_root), now, now),
        )
        await self._conn.commit()

    def delete_session(self, session_id: str) -> None:
        asyncio.run(self.adelete_session(session_id))

    async def adelete_session(self, session_id: str) -> None:
        await self._conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        await self._conn.commit()

    def session_exists(self, session_id: str) -> bool:
        return asyncio.run(self.asession_exists(session_id))

    async def asession_exists(self, session_id: str) -> bool:
        async with self._conn.execute(
            "SELECT 1 FROM sessions WHERE id=?", (session_id,),
        ) as cursor:
            return await cursor.fetchone() is not None

    # ---- 消息 ----

    def load_history(self, session_id: str) -> list[AnyMessage]:
        return asyncio.run(self.aload_history(session_id))

    async def aload_history(self, session_id: str) -> list[AnyMessage]:
        async with self._conn.execute(
            "SELECT * FROM messages WHERE session_id=? ORDER BY seq",
            (session_id,),
        ) as cursor:
            rows = await cursor.fetchall()

        serialized: list[dict] = []
        for row in rows:
            r = dict(row)
            role = r["role"]
            data: dict[str, Any] = {"content": r["content"], "id": r["msg_id"]}

            if role == "tool":
                data["tool_call_id"] = r["tool_call_id"]
                data["name"] = r["tool_name"]
            elif role == "ai" and r["tool_calls_json"]:
                try:
                    data["additional_kwargs"] = {
                        "tool_calls": json.loads(r["tool_calls_json"]),
                    }
                except json.JSONDecodeError:
                    pass

            serialized.append({"type": role, "data": data})

        return list(messages_from_dict(serialized))

    def save_session(
        self,
        session_id: str,
        history: list[AnyMessage],
        events: list[dict[str, Any]],
        active_skill: str | None = None,
        todo_items: list[dict] | None = None,
    ) -> None:
        asyncio.run(
            self.asave_session(session_id, history, events, active_skill, todo_items)
        )

    async def asave_session(
        self,
        session_id: str,
        history: list[AnyMessage],
        events: list[dict[str, Any]],
        active_skill: str | None = None,
        todo_items: list[dict] | None = None,
    ) -> None:
        # 确保会话存在
        await self._conn.execute(
            "INSERT OR IGNORE INTO sessions (id, workspace, created_at, updated_at, active_skill) "
            "VALUES (?,?,?,?,?)",
            (session_id, str(self._workspace_root), time.time(), time.time(), active_skill),
        )

        # 清空再写入消息
        await self._conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        now = time.time()
        serialized = messages_to_dict(history)
        for i, msg_dict in enumerate(serialized):
            role = msg_dict.get("type", "human")
            data = msg_dict.get("data", {})
            content = str(data.get("content", ""))
            tool_calls_json = None
            tool_call_id = data.get("tool_call_id")
            tool_name = data.get("name")
            msg_id = data.get("id")

            tc = data.get("additional_kwargs", {}).get("tool_calls")
            if tc:
                tool_calls_json = json.dumps(tc, ensure_ascii=False)

            await self._conn.execute(
                """INSERT INTO messages (session_id, role, content, tool_calls_json,
                   tool_call_id, tool_name, msg_id, seq, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (session_id, role, content, tool_calls_json,
                 tool_call_id, tool_name, msg_id, i, now),
            )

        # 事件
        await self._conn.execute("DELETE FROM events WHERE session_id=?", (session_id,))
        for i, evt in enumerate(events):
            await self._conn.execute(
                """INSERT INTO events (session_id, kind, name, args_json, tool_call_id,
                   content_summary, seq, created_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    session_id,
                    evt.get("kind", ""),
                    evt.get("name", ""),
                    json.dumps(evt.get("args", {}), ensure_ascii=False)
                    if "args" in evt else None,
                    evt.get("tool_call_id", ""),
                    evt.get("content_summary", ""),
                    i,
                    now,
                ),
            )

        # 待办
        if todo_items is not None:
            await self._conn.execute(
                "DELETE FROM todo_items WHERE session_id=?", (session_id,),
            )
            for i, item in enumerate(todo_items):
                await self._conn.execute(
                    """INSERT INTO todo_items (session_id, todo_id, "desc", status, sort_order, created_at)
                       VALUES (?,?,?,?,?,?)""",
                    (
                        session_id,
                        item.get("id", str(i + 1)),
                        item.get("desc", ""),
                        item.get("status", "pending"),
                        i,
                        now,
                    ),
                )

        # 更新会话时间戳和 skill
        await self._conn.execute(
            "UPDATE sessions SET updated_at=?, active_skill=? WHERE id=?",
            (now, active_skill, session_id),
        )
        await self._conn.commit()

    def load_events(self, session_id: str) -> list[dict[str, Any]]:
        return asyncio.run(self.aload_events(session_id))

    async def aload_events(self, session_id: str) -> list[dict[str, Any]]:
        async with self._conn.execute(
            "SELECT kind, name, args_json, tool_call_id, content_summary "
            "FROM events WHERE session_id=? ORDER BY seq",
            (session_id,),
        ) as cursor:
            rows = await cursor.fetchall()

        result: list[dict[str, Any]] = []
        for row in rows:
            r = dict(row)
            evt = {
                "kind": r["kind"],
                "name": r["name"],
                "tool_call_id": r["tool_call_id"],
                "content_summary": r["content_summary"],
            }
            if r["args_json"]:
                try:
                    evt["args"] = json.loads(r["args_json"])
                except json.JSONDecodeError:
                    pass
            result.append(evt)
        return result

    def load_active_skill(self, session_id: str) -> str | None:
        return asyncio.run(self.aload_active_skill(session_id))

    async def aload_active_skill(self, session_id: str) -> str | None:
        async with self._conn.execute(
            "SELECT active_skill FROM sessions WHERE id=?", (session_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return row["active_skill"] if row else None

    def load_todo_items(self, session_id: str) -> list[dict]:
        return asyncio.run(self.aload_todo_items(session_id))

    async def aload_todo_items(self, session_id: str) -> list[dict]:
        async with self._conn.execute(
            "SELECT todo_id, \"desc\", status FROM todo_items "
            "WHERE session_id=? ORDER BY sort_order",
            (session_id,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            {"id": r["todo_id"], "desc": r["desc"], "status": r["status"]}
            for r in rows
        ]
