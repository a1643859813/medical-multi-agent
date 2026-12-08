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
import os
from dataclasses import dataclass
from typing import Any, Callable

_logger = logging.getLogger("medical_agent.context_budget")

DEFAULT_MAX_CONTEXT_TOKENS = 2048
DEFAULT_RESERVE_OUTPUT_TOKENS = 384
DEFAULT_SAFETY_MARGIN_TOKENS = 16
DEFAULT_TOKENIZER_PATH = "models/ZhipuAI/glm-4-9b-chat"
MIN_BLOCK_CHARS = 120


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
    """Counts tokens with the serving tokenizer and enforces the window."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        reserve_output_tokens: int = DEFAULT_RESERVE_OUTPUT_TOKENS,
        safety_margin_tokens: int = DEFAULT_SAFETY_MARGIN_TOKENS,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_context_tokens = max_context_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.safety_margin_tokens = safety_margin_tokens

    def input_limit(self) -> int:
        return max(
            1,
            self.max_context_tokens - self.reserve_output_tokens - self.safety_margin_tokens,
        )

    def count(self, messages: list[dict[str, Any]]) -> int:
        return count_chat_tokens(self.tokenizer, messages)


def fit_evidence(
    budget: ContextBudget,
    build: Callable[[list[Any], int], tuple[list[dict[str, Any]], Any]],
    hits: list[Any],
    *,
    initial_max_chars: int = 600,
    min_chars: int = MIN_BLOCK_CHARS,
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

    def over() -> bool:
        return budget.count(messages) > budget.input_limit()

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
        reserved_output_tokens=budget.reserve_output_tokens,
        safety_margin=budget.safety_margin_tokens,
        evidence_count_before=len(hits),
        evidence_count_after=len(used),
        truncated_evidence_count=truncated,
        dropped_evidence_count=dropped,
    )
    _logger.warning(
        "context budget fit input=%d limit=%d evidence=%d->%d dropped=%d truncated=%d",
        stats.input_tokens,
        budget.input_limit(),
        stats.evidence_count_before,
        stats.evidence_count_after,
        dropped,
        truncated,
    )
    return FitResult(messages=messages, rag_context=rag_context, kept_hits=used, stats=stats)


_budget_singleton: ContextBudget | None = None
_budget_load_attempted = False


def get_budget() -> ContextBudget | None:
    """Return the process-wide budget, or ``None`` when the tokenizer is unavailable.

    Missing optional tokenizer dependencies degrade to "no budget" (the pre
    Stage-10 behaviour), never to a crash.
    """

    global _budget_singleton, _budget_load_attempted
    if _budget_load_attempted:
        return _budget_singleton
    _budget_load_attempted = True
    path = os.environ.get("CONTEXT_TOKENIZER_PATH", DEFAULT_TOKENIZER_PATH)
    try:
        tokenizer = load_tokenizer(path)
        _budget_singleton = ContextBudget(
            tokenizer,
            max_context_tokens=int(os.environ.get("CONTEXT_MAX_TOKENS", DEFAULT_MAX_CONTEXT_TOKENS)),
            reserve_output_tokens=int(os.environ.get("CONTEXT_RESERVE_OUTPUT_TOKENS", DEFAULT_RESERVE_OUTPUT_TOKENS)),
            safety_margin_tokens=int(os.environ.get("CONTEXT_SAFETY_MARGIN_TOKENS", DEFAULT_SAFETY_MARGIN_TOKENS)),
        )
    except Exception:
        _logger.warning("context budget unavailable; tokenizer failed to load")
        _budget_singleton = None
    return _budget_singleton
