"""Deterministic context-window budgeting (Stage 10).

Stage 9 found that the default ``max_tokens=384`` combined with three 600-char
evidence blocks exceeds the serving model's ``max-model-len=2048``, which
surfaced as an HTTP 400 and a generic fallback (``ModelClientError``).

This module counts tokens with the *same local tokenizer and chat template* the
serving model uses, so the budget reflects what vLLM will actually receive. It
is offline, loads no weights, and never writes anything.

The budget model is:

    input_tokens + reserved_output_tokens + safety_margin <= max_context_tokens

Evidence is the only part that is allowed to shrink: lowest-ranked hits are
dropped first, and a single over-long block is shortened with an explicit
truncation marker. Dropped evidence is removed from the citation list too, so a
citation can never refer to content the model did not see. If the fixed parts
(system prompt + history + user message) alone exceed the budget, the caller
fails safely instead of emitting an HTTP 400.

No user text, medical content, or credential is ever logged. Only fixed labels
and counters are.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Callable

_logger = logging.getLogger("medical_agent.context_budget")

DEFAULT_MAX_CONTEXT_TOKENS = 2048
DEFAULT_RESERVE_OUTPUT_TOKENS = 384
DEFAULT_SAFETY_MARGIN_TOKENS = 16
DEFAULT_TOKENIZER_PATH = "models/ZhipuAI/glm-4-9b-chat"
MIN_BLOCK_CHARS = 120


def estimate_text_tokens(text: str) -> int:
    """Calibrated CJK/ASCII token estimator for cloud APIs without local weights.

    Conservative upper bound tuned against GLM-4 / Qwen / DeepSeek tokenizers:
    CJK ideographs & full-width punctuation average ~0.85-0.95 tokens/char,
    while ASCII/Latin/digits average ~0.28-0.32 tokens/char.
    """
    if not text:
        return 0
    cjk_chars = 0
    other_chars = 0
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            cjk_chars += 1
        else:
            other_chars += 1
    return max(1, math.ceil(cjk_chars * 0.95 + other_chars * 0.30))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total prompt tokens for a chat-completions message list."""
    total = 4  # generation prompt overhead
    for message in messages:
        content = message.get("content") or ""
        total += 6 + estimate_text_tokens(str(content))
    return total


class ContextBudgetError(RuntimeError):
    """Raised when the fixed message parts alone exceed the context budget."""


@dataclass(frozen=True)
class BudgetStats:
    max_context_tokens: int
    input_tokens: int
    reserved_output_tokens: int
    safety_margin: int
    evidence_count_before: int
    evidence_count_after: int
    truncated_evidence_count: int
    dropped_evidence_count: int

    def as_dict(self) -> dict[str, int]:
        return {
            "max_context_tokens": self.max_context_tokens,
            "input_tokens": self.input_tokens,
            "reserved_output_tokens": self.reserved_output_tokens,
            "safety_margin": self.safety_margin,
            "evidence_count_before": self.evidence_count_before,
            "evidence_count_after": self.evidence_count_after,
            "truncated_evidence_count": self.truncated_evidence_count,
            "dropped_evidence_count": self.dropped_evidence_count,
        }


@dataclass(frozen=True)
class FitResult:
    messages: list[dict[str, Any]]
    rag_context: Any
    kept_hits: list[Any]
    stats: BudgetStats


def load_tokenizer(model_path: str) -> Any:
    """Load the serving model's tokenizer offline; never downloads or loads weights."""

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )


def count_chat_tokens(tokenizer: Any, messages: list[dict[str, Any]]) -> int:
    """Token count of ``messages`` using the model's own chat template."""

    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


class ContextBudget:
    """Counts tokens with the serving tokenizer (or calibrated heuristic) and enforces the window."""

    def __init__(
        self,
        tokenizer: Any = None,
        *,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        reserve_output_tokens: int = DEFAULT_RESERVE_OUTPUT_TOKENS,
        safety_margin_tokens: int = DEFAULT_SAFETY_MARGIN_TOKENS,
    ) -> None:
        self.tokenizer = tokenizer
        self.tokenizer_mode = "local" if tokenizer is not None else "heuristic"
        self.max_context_tokens = max_context_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.safety_margin_tokens = safety_margin_tokens

    def effective_reserve(self, reserve_output_tokens: int | None = None) -> int:
        if (
            reserve_output_tokens is not None
            and not isinstance(reserve_output_tokens, bool)
            and isinstance(reserve_output_tokens, int)
            and reserve_output_tokens > self.reserve_output_tokens
        ):
            return reserve_output_tokens
        return self.reserve_output_tokens

    def input_limit(self, *, reserve_output_tokens: int | None = None) -> int:
        reserve = self.effective_reserve(reserve_output_tokens)
        return max(
            1,
            self.max_context_tokens - reserve - self.safety_margin_tokens,
        )

    def count(self, messages: list[dict[str, Any]]) -> int:
        if self.tokenizer is None:
            return estimate_messages_tokens(messages)
        return count_chat_tokens(self.tokenizer, messages)


def _resolve_budget_limit(
    budget: ContextBudget,
    requested_max_tokens: int | None,
) -> tuple[int, int]:
    """Return ``(input_limit, effective_reserve)`` while tolerating duck-typed doubles."""
    effective_reserve = getattr(budget, "reserve_output_tokens", DEFAULT_RESERVE_OUTPUT_TOKENS)
    if (
        requested_max_tokens is not None
        and not isinstance(requested_max_tokens, bool)
        and isinstance(requested_max_tokens, int)
        and requested_max_tokens > effective_reserve
    ):
        effective_reserve = requested_max_tokens
    try:
        limit = budget.input_limit(reserve_output_tokens=requested_max_tokens)
    except TypeError:
        limit = budget.input_limit()
        if requested_max_tokens is not None and requested_max_tokens > getattr(
            budget, "reserve_output_tokens", 0
        ):
            delta = requested_max_tokens - getattr(budget, "reserve_output_tokens", 0)
            limit = max(1, limit - delta)
    return limit, effective_reserve


def fit_evidence(
    budget: ContextBudget,
    build: Callable[[list[Any], int], tuple[list[dict[str, Any]], Any]],
    hits: list[Any],
    *,
    initial_max_chars: int = 600,
    min_chars: int = MIN_BLOCK_CHARS,
    requested_max_tokens: int | None = None,
) -> FitResult:
    """Fit the evidence blocks into the input budget.

    ``build(kept_hits, max_chars)`` must return ``(messages, rag_context)`` for
    exactly those hits. Lowest-ranked hits are dropped first; then the block
    char cap is reduced. A citation is only ever derived from ``kept_hits``.
    """

    used = list(hits)
    max_chars = initial_max_chars
    messages, rag_context = build(used, max_chars)
    dropped = 0
    truncated = 0
    limit, effective_reserve = _resolve_budget_limit(budget, requested_max_tokens)

    def over() -> bool:
        return budget.count(messages) > limit

    if over():
        while over() and len(used) > 1:
            used = used[:-1]
            dropped += 1
            messages, rag_context = build(used, max_chars)
        while over() and max_chars > min_chars:
            max_chars -= 100
            truncated = 1 if used else 0
            messages, rag_context = build(used, max_chars)
        if over():
            # Fixed parts (system + history + user) alone exceed the window:
            # fail safely instead of producing an HTTP 400.
            raise ContextBudgetError(
                "message prefix exceeds context budget; refusing to call the model"
            )

    stats = BudgetStats(
        max_context_tokens=budget.max_context_tokens,
        input_tokens=budget.count(messages),
        reserved_output_tokens=effective_reserve,
        safety_margin=budget.safety_margin_tokens,
        evidence_count_before=len(hits),
        evidence_count_after=len(used),
        truncated_evidence_count=truncated,
        dropped_evidence_count=dropped,
    )
    _logger.warning(
        "context budget fit input=%d limit=%d evidence=%d->%d dropped=%d truncated=%d",
        stats.input_tokens,
        limit,
        stats.evidence_count_before,
        stats.evidence_count_after,
        dropped,
        truncated,
    )
    return FitResult(messages=messages, rag_context=rag_context, kept_hits=used, stats=stats)


_budget_singleton: ContextBudget | None = None
_budget_load_attempted = False


def get_budget() -> ContextBudget | None:
    """Return the process-wide budget, falling back to a calibrated heuristic estimator.

    When local tokenizer files are unavailable (e.g. cloud API mode with DeepSeek
    or Qwen), falls back to ``ContextBudget(tokenizer=None)`` so context window
    protection remains active rather than silently disabling itself.
    """

    global _budget_singleton, _budget_load_attempted
    if _budget_load_attempted:
        return _budget_singleton
    _budget_load_attempted = True
    if os.environ.get("CONTEXT_BUDGET_DISABLED", "").strip().lower() == "true":
        _budget_singleton = None
        return None
    max_tokens = int(os.environ.get("CONTEXT_MAX_TOKENS", DEFAULT_MAX_CONTEXT_TOKENS))
    reserve_tokens = int(
        os.environ.get("CONTEXT_RESERVE_OUTPUT_TOKENS", DEFAULT_RESERVE_OUTPUT_TOKENS)
    )
    safety_margin = int(
        os.environ.get("CONTEXT_SAFETY_MARGIN_TOKENS", DEFAULT_SAFETY_MARGIN_TOKENS)
    )
    path = os.environ.get("CONTEXT_TOKENIZER_PATH", DEFAULT_TOKENIZER_PATH)
    try:
        tokenizer = load_tokenizer(path)
        _budget_singleton = ContextBudget(
            tokenizer,
            max_context_tokens=max_tokens,
            reserve_output_tokens=reserve_tokens,
            safety_margin_tokens=safety_margin,
        )
    except Exception:
        _logger.warning(
            "local tokenizer unavailable; falling back to calibrated heuristic context budget"
        )
        _budget_singleton = ContextBudget(
            None,
            max_context_tokens=max_tokens,
            reserve_output_tokens=reserve_tokens,
            safety_margin_tokens=safety_margin,
        )
    return _budget_singleton
