"""Rolling conversation summarization with an injectable generator.

The summarizer keeps the most recent ``recent_turns`` turns as raw messages and
folds everything older into a rolling summary. It is deliberately decoupled
from any concrete LLM: the summary is produced by a pluggable ``generator``
callable so unit tests can inject a deterministic mock and never touch a real
model. A real model client is wired in only at end-to-end acceptance time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from ..schemas import ChatMessage, MessageRole


class SummaryGenerator(Protocol):
    """A callable that turns a list of older messages into a summary string."""

    def __call__(self, messages: list[ChatMessage], previous_summary: str) -> str: ...


@dataclass
class SummaryResult:
    """The output of compressing a message list for one turn."""

    recent_messages: list[ChatMessage]
    summary: str
    compressed_turn_count: int
    total_turns: int


def _estimate_tokens(messages: list[ChatMessage]) -> int:
    """Cheap token budget estimate: ~4 chars per token for CJK/ASCII mix."""
    return sum(max(1, len(m.content) // 4) for m in messages)


def count_turns(messages: list[ChatMessage]) -> int:
    """Return the number of user turns in a message list."""
    return sum(1 for m in messages if m.role is MessageRole.USER)


class ConversationSummarizer:
    """Rolling, budget-aware summarizer over a bounded message history.

    Parameters
    ----------
    generator:
        Injectable summary producer. Defaults to a deterministic extractive
        fallback (joins older user messages) so the class is safe to use
        without a model client; inject a real LLM-backed callable in
        production.
    recent_turns:
        Number of most recent user turns kept verbatim.
    max_tokens:
        Soft token budget. When exceeded, older history is compressed first and
        individual over-long messages are truncated as a last resort.
    """

    def __init__(
        self,
        generator: SummaryGenerator | None = None,
        *,
        recent_turns: int = 4,
        max_tokens: int = 2000,
    ) -> None:
        if isinstance(recent_turns, bool) or not isinstance(recent_turns, int) or recent_turns < 0:
            raise ValueError("recent_turns must be a non-negative integer")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        self.generator = generator or self._default_generator
        self.recent_turns = recent_turns
        self.max_tokens = max_tokens

    @staticmethod
    def _default_generator(messages: list[ChatMessage], previous_summary: str) -> str:
        """Extractive fallback: fold older user turns into a terse recap."""
        user_texts = [m.content.strip() for m in messages if m.role is MessageRole.USER and m.content.strip()]
        recap = "；".join(user_texts)
        if previous_summary:
            return f"{previous_summary}\n{recap}"
        return recap

    def summarize(
        self,
        messages: list[ChatMessage],
        previous_summary: str = "",
    ) -> SummaryResult:
        """Split ``messages`` into a recent verbatim window plus a rolled summary.

        The returned ``recent_messages`` are the raw tail of the conversation;
        ``summary`` folds the older portion (merged with ``previous_summary``).
        The budget check trims the *recent* window only after the older history
        is already compressed into the summary.
        """
        if not isinstance(messages, list) or any(not isinstance(m, ChatMessage) for m in messages):
            raise TypeError("messages must be a list of ChatMessage")

        user_turns = count_turns(messages)
        recent = _recent_window(messages, self.recent_turns)
        older = messages[: len(messages) - len(recent)]

        summary = previous_summary
        if older:
            summary = self.generator(older, previous_summary or "")

        recent = _enforce_budget(recent, self.max_tokens)
        compressed = count_turns(older)
        return SummaryResult(
            recent_messages=recent,
            summary=summary,
            compressed_turn_count=compressed,
            total_turns=user_turns,
        )


def _recent_window(messages: list[ChatMessage], recent_turns: int) -> list[ChatMessage]:
    """Keep the last ``recent_turns`` user turns (and interleaved replies) verbatim."""
    if recent_turns == 0:
        return []
    kept: list[ChatMessage] = []
    user_seen = 0
    for message in reversed(messages):
        kept.append(message)
        if message.role is MessageRole.USER:
            user_seen += 1
            if user_seen >= recent_turns:
                break
    kept.reverse()
    return kept


def _enforce_budget(messages: list[ChatMessage], max_tokens: int) -> list[ChatMessage]:
    """Drop the oldest messages until the estimated token count fits the budget.

    Keeps at least the single most recent message so the current turn is never
    discarded even if a single message is oversized.
    """
    if _estimate_tokens(messages) <= max_tokens:
        return list(messages)
    trimmed = list(messages)
    while len(trimmed) > 1 and _estimate_tokens(trimmed) > max_tokens:
        trimmed = trimmed[1:]
    return trimmed
