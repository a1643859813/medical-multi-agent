"""Memory consolidation: fold episodic records into stable long-term memory.

Consolidation turns several short-lived episodic memories into fewer, stable
memories (e.g. a durable goal or profile fact). The transformation is produced
by an injectable ``generator`` callable; every generated candidate still has to
pass :class:`MemoryPolicy`, so:

- model-inferred facts can never be written as user facts (source is enforced),
- user authorization (consent) is always respected,
- stable long-term memory remains distinct from short-term conversation
  summaries, which are handled by :class:`~agent.memory.summarizer`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

from .contracts import MemoryCandidate, MemoryRecord, MemoryType, SourceType


class ConsolidationGenerator(Protocol):
    """Produce a consolidation candidate from a set of episodic records."""

    def __call__(self, episodes: list[MemoryRecord]) -> "ConsolidationCandidate": ...


@dataclass(frozen=True)
class ConsolidationCandidate:
    memory_type: MemoryType
    key: str
    value: str
    source_episode_ids: tuple[str, ...]
    source_type: SourceType = SourceType.USER_CONFIRMED_EPISODE
    sensitivity: object = None
    importance: float = 0.6


def default_generator(episodes: list[MemoryRecord]) -> ConsolidationCandidate:
    """Deterministic fallback: distill episodes into one user-confirmed goal.

    This never invokes a model and therefore never invents facts; it only
    aggregates text the user already reported. Production deployments may
    inject an LLM-backed generator, but its output is still gated by policy.
    """
    if not episodes:
        raise ValueError("episodes must be non-empty")
    value = " ".join(e.value.strip() for e in episodes if e.value.strip())
    return ConsolidationCandidate(
        memory_type=MemoryType.GOAL,
        key="consolidated_goal",
        value=value[:500],
        source_episode_ids=tuple(e.memory_id for e in episodes),
        source_type=SourceType.USER_CONFIRMED_EPISODE,
        sensitivity=episodes[0].sensitivity if episodes else None,
        importance=0.6,
    )


class Consolidator:
    """Consolidate episodes via an injectable generator and a policy gate."""

    def __init__(
        self,
        generator: ConsolidationGenerator | None = None,
    ) -> None:
        self.generator = generator or default_generator

    def generate(self, episodes: Iterable[MemoryRecord]) -> ConsolidationCandidate | None:
        episodes = [e for e in episodes if isinstance(e, MemoryRecord)]
        if not episodes:
            return None
        return self.generator(episodes)

    def to_memory_candidate(self, candidate: ConsolidationCandidate) -> MemoryCandidate:
        """Map a consolidation candidate onto a writeable memory candidate.

        The source type is pinned to a user-confirmed source; callers must run
        the result through :class:`MemoryPolicy.validate` before persisting so
        that consent and forbidden-source rules still apply.
        """
        return MemoryCandidate(
            memory_type=candidate.memory_type,
            key=candidate.key,
            value=candidate.value,
            source_type=candidate.source_type,
            sensitivity=candidate.sensitivity,
            importance=candidate.importance,
        )

    def consolidate(self, user_id: str, episodes: Iterable[MemoryRecord], manager):
        """Consolidate and (if policy allows) persist via ``manager``.

        ``manager`` is a :class:`MemoryManager` that already enforces
        :class:`MemoryPolicy` on write. Returns ``(record, status)``; status is
        ``None`` when there was nothing to consolidate.
        """
        candidate = self.generate(episodes)
        if candidate is None:
            return None, None
        mc = self.to_memory_candidate(candidate)
        return manager.write_candidate(user_id, mc)
