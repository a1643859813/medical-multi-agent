"""Thread-safe, in-memory short-term conversation storage."""

from __future__ import annotations

import copy
from threading import RLock

from .schemas import ChatMessage


class InMemorySessionStore:
    """Keep a bounded message history for each user/session pair.

    ``max_messages`` is a count of individual messages, not a strict count of
    conversation turns. With ordinary user/assistant exchanges, 20 messages
    usually represent about 10 turns.
    """

    def __init__(self, max_messages: int = 20) -> None:
        if isinstance(max_messages, bool) or not isinstance(max_messages, int):
            raise TypeError("max_messages must be a positive integer")
        if max_messages <= 0:
            raise ValueError("max_messages must be a positive integer")

        self.max_messages = max_messages
        self._sessions: dict[tuple[str, str], list[ChatMessage]] = {}
        self._lock = RLock()

    @staticmethod
    def _key(user_id: str, session_id: str) -> tuple[str, str]:
        InMemorySessionStore._validate_id(user_id, "user_id")
        InMemorySessionStore._validate_id(session_id, "session_id")
        return user_id, session_id

    @staticmethod
    def _validate_id(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")

    def append_message(
        self,
        user_id: str,
        session_id: str,
        message: ChatMessage,
    ) -> int:
        """Append a copied message and return the retained message count."""

        key = self._key(user_id, session_id)
        if not isinstance(message, ChatMessage):
            raise TypeError("message must be ChatMessage")

        with self._lock:
            messages = self._sessions.setdefault(key, [])
            messages.append(copy.deepcopy(message))
            if len(messages) > self.max_messages:
                del messages[:-self.max_messages]
            return len(messages)

    def get_messages(self, user_id: str, session_id: str) -> list[ChatMessage]:
        """Return a deep copy without creating a missing session."""

        key = self._key(user_id, session_id)
        with self._lock:
            return copy.deepcopy(self._sessions.get(key, []))

    def clear_session(self, user_id: str, session_id: str) -> bool:
        """Remove one session and report whether it existed."""

        key = self._key(user_id, session_id)
        with self._lock:
            return self._sessions.pop(key, None) is not None

    def clear_user(self, user_id: str) -> int:
        """Remove every session owned by one user and return the count."""

        self._validate_id(user_id, "user_id")
        with self._lock:
            keys = [key for key in self._sessions if key[0] == user_id]
            for key in keys:
                del self._sessions[key]
            return len(keys)

    def clear_all(self) -> int:
        """Remove all in-process sessions and return the previous count."""

        with self._lock:
            count = len(self._sessions)
            self._sessions.clear()
            return count

    def session_exists(self, user_id: str, session_id: str) -> bool:
        """Return whether a session exists without creating it."""

        key = self._key(user_id, session_id)
        with self._lock:
            return key in self._sessions

    def message_count(self, user_id: str, session_id: str) -> int:
        """Return the retained message count without creating a session."""

        key = self._key(user_id, session_id)
        with self._lock:
            return len(self._sessions.get(key, []))
