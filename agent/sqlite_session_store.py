"""Persistent, thread-safe SQLite-backed short-term conversation storage.

This module is intentionally independent of :class:`agent.session_store.InMemorySessionStore`
so that the in-memory implementation keeps its strict, side-effect-free contract
(no files, no save/load methods) while a caller that explicitly opts into
persistence can use this class instead. Both expose the same surface used by the
orchestrator: ``append_message`` / ``get_messages`` / ``clear_session`` /
``clear_user`` / ``clear_all`` / ``session_exists`` / ``message_count``.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .schemas import ChatMessage, MessageRole


class SQLiteSessionStore:
    """A bounded, persistent message history per ``(user_id, session_id)``.

    Messages are written through to a SQLite table on every append, so history
    survives a process restart. A retention window and an expiry sweep are
    optional; when configured, ``cleanup_expired`` drops old messages and may
    remove empty sessions.
    """

    def __init__(
        self,
        path: str,
        *,
        max_messages: int = 20,
        retention_days: int | None = None,
        project_root: str | Path | None = None,
    ) -> None:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("path must be a non-empty string")
        if path == ":memory:":
            self._path = path
        else:
            candidate = Path(path)
            if ".." in candidate.parts:
                raise ValueError("session database path must not traverse parent directories")
            if not candidate.is_absolute() and project_root is not None:
                from project_paths import resolve_project_path
                candidate = resolve_project_path(candidate, project_root=project_root)
            candidate = candidate.resolve()
            candidate.parent.mkdir(parents=True, exist_ok=True)
            self._path = str(candidate)

        if isinstance(max_messages, bool) or not isinstance(max_messages, int):
            raise TypeError("max_messages must be a positive integer")
        if max_messages <= 0:
            raise ValueError("max_messages must be a positive integer")
        self.max_messages = max_messages
        if retention_days is not None and (
            isinstance(retention_days, bool)
            or not isinstance(retention_days, int)
            or retention_days <= 0
        ):
            raise ValueError("retention_days must be a positive integer or None")
        self.retention_days = retention_days

        self._lock = threading.RLock()
        self._db = sqlite3.connect(self._path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        with self._db:
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS session_messages(
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, session_id, seq)
                )"""
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_user_sess "
                "ON session_messages(user_id, session_id, seq)"
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _validate_id(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")

    def _next_seq(self, user_id: str, session_id: str) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq "
                "FROM session_messages WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            ).fetchone()
        return int(row["next_seq"])

    def append_message(
        self, user_id: str, session_id: str, message: ChatMessage
    ) -> int:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        if not isinstance(message, ChatMessage):
            raise TypeError("message must be ChatMessage")

        with self._lock:
            seq = self._db.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq "
                "FROM session_messages WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            ).fetchone()["next_seq"]
            with self._db:
                self._db.execute(
                    "INSERT INTO session_messages VALUES(?,?,?,?,?,?)",
                    (
                        user_id,
                        session_id,
                        seq,
                        message.role.value,
                        message.content,
                        self._now(),
                    ),
                )
                # Enforce the per-session window: keep only the newest
                # ``max_messages`` rows by seq for this (user, session).
                self._db.execute(
                    """DELETE FROM session_messages
                       WHERE user_id=? AND session_id=?
                         AND seq NOT IN (
                             SELECT seq FROM session_messages
                             WHERE user_id=? AND session_id=?
                             ORDER BY seq DESC LIMIT ?
                         )""",
                    (user_id, session_id, user_id, session_id, self.max_messages),
                )
                count = self._db.execute(
                    "SELECT COUNT(*) AS c FROM session_messages "
                    "WHERE user_id=? AND session_id=?",
                    (user_id, session_id),
                ).fetchone()["c"]
        return int(count)

    def get_messages(self, user_id: str, session_id: str) -> list[ChatMessage]:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        with self._lock:
            rows = self._db.execute(
                "SELECT role, content FROM session_messages "
                "WHERE user_id=? AND session_id=? ORDER BY seq ASC",
                (user_id, session_id),
            ).fetchall()
        return [ChatMessage(MessageRole(r["role"]), r["content"]) for r in rows]

    def clear_session(self, user_id: str, session_id: str) -> bool:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        with self._lock, self._db:
            cur = self._db.execute(
                "DELETE FROM session_messages WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            )
        return cur.rowcount > 0

    def clear_user(self, user_id: str) -> int:
        self._validate_id(user_id, "user_id")
        with self._lock, self._db:
            cur = self._db.execute(
                "DELETE FROM session_messages WHERE user_id=?", (user_id,)
            )
        return cur.rowcount

    def clear_all(self) -> int:
        with self._lock, self._db:
            cur = self._db.execute("DELETE FROM session_messages")
        return cur.rowcount

    def session_exists(self, user_id: str, session_id: str) -> bool:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM session_messages WHERE user_id=? AND session_id=? LIMIT 1",
                (user_id, session_id),
            ).fetchone()
        return row is not None

    def message_count(self, user_id: str, session_id: str) -> int:
        self._validate_id(user_id, "user_id")
        self._validate_id(session_id, "session_id")
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) AS c FROM session_messages "
                "WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            ).fetchone()
        return int(row["c"])

    def cleanup_expired(self, now: str | None = None) -> int:
        """Delete messages older than the retention window and return removed rows.

        When no ``retention_days`` is configured this is a no-op returning 0.
        """
        if self.retention_days is None:
            return 0
        cutoff = now or self._now()
        if isinstance(cutoff, str):
            cutoff_dt = datetime.fromisoformat(cutoff)
        else:
            cutoff_dt = cutoff
        threshold = (cutoff_dt - timedelta(days=self.retention_days)).isoformat()
        with self._lock, self._db:
            cur = self._db.execute(
                "DELETE FROM session_messages WHERE created_at < ?", (threshold,)
            )
        return cur.rowcount

    def close(self) -> None:
        with self._lock:
            self._db.close()
