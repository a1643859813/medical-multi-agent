"""Retrieval-relevance gate shared by the RAG skills.

A cross-encoder reranker (BGE-reranker-v2-m3) emits a sigmoid relevance score
in [0, 1]; values near 0 mean "off-topic". A vector retriever's cosine score is
a different scale that does *not* separate relevant from irrelevant content
(verified against the Stage 6 E2E traces: mqa_ie_001's off-topic vectors scored
~0.55 — indistinguishable from answerable cases — while its reranker scores
were ≤0.069). Mixing the two scales under one threshold is exactly the defect
this module prevents.

``RERANK_RELEVANCE_FLOOR`` is a *retrieval-relevance* floor, not an
evidence-sufficiency or truthfulness score. It is calibrated in
``experiments/medical_agent_stage7_reliability_20261109/calibrate_relevance_floor.py``
and is applied only when a genuine rerank actually ran (``reranker_applied``).
"""

from __future__ import annotations

from numbers import Real
from typing import Any

from rag.schemas import SearchHit

# Calibration: see experiments/medical_agent_stage7_reliability_20261109/
#   calibrate_relevance_floor.py
# Chosen T=0.15 in the safe interval (0.069, 0.297).
RERANK_RELEVANCE_FLOOR = 0.15


def validate_relevance_floor(value: Real | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("rerank_relevance_floor must be numeric or None")
    return float(value)


def retrieve_reporting_rerank(
    retriever: Any,
    query: str,
    top_k: int,
    score_threshold: float | None = None,
) -> tuple[list[SearchHit], bool]:
    """Retrieve hits and report whether a genuine rerank produced their scores.

    Uses ``retrieve_with_status`` when the retriever exposes it (the production
    ``Retriever`` does); otherwise falls back to the plain ``retrieve`` contract
    and reports ``reranker_applied=False``. The floor is skipped in the latter
    case because the scores are vector-cosine, not reranker-sigmoid.
    """

    retrieve_with_status = getattr(retriever, "retrieve_with_status", None)
    if callable(retrieve_with_status):
        result = retrieve_with_status(
            query, top_k=top_k, score_threshold=score_threshold
        )
        chunks = getattr(result, "chunks", None)
        if isinstance(chunks, list):
            return chunks, bool(getattr(result, "reranker_applied", False))
    hits = retriever.retrieve(query, top_k=top_k, score_threshold=score_threshold)
    return hits, False


def filter_below_floor(
    hits: list[SearchHit],
    floor: float | None,
) -> list[SearchHit]:
    """Drop hits whose relevance score is below the (reranker) floor."""
    if floor is None:
        return hits
    return [hit for hit in hits if hit.score >= floor]