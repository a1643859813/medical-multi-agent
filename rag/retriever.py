"""Similarity retrieval with deterministic post-filtering.

Two access levels are provided:

* ``retrieve()`` — the original, unchanged public API returning a hit list.
* ``retrieve_with_status()`` — same retrieval, plus per-call execution status
  (``reranker_applied`` / ``fallback_code``) so evaluation can prove whether a
  real rerank happened or a safe Vector fallback was served.

The status is computed inside the call and returned in an immutable result
object. It is never stored on the retriever or the reranker, so concurrent
requests cannot overwrite each other's status. Fallback codes are fixed
constants; exception messages are never copied into the result.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from numbers import Real

from .embeddings import Embedder
from .schemas import SearchHit
from .vector_store import VectorStore
from .reranker import Reranker


FALLBACK_MODEL_LOAD_FAILED = "RERANKER_MODEL_LOAD_FAILED"
FALLBACK_DEPENDENCY_MISSING = "RERANKER_DEPENDENCY_MISSING"
FALLBACK_INFERENCE_FAILED = "RERANKER_INFERENCE_FAILED"
FALLBACK_CUDA_OOM = "RERANKER_CUDA_OOM"
FALLBACK_INVALID_RESULT = "RERANKER_INVALID_RESULT"

KNOWN_FALLBACK_CODES = frozenset(
    {
        FALLBACK_MODEL_LOAD_FAILED,
        FALLBACK_DEPENDENCY_MISSING,
        FALLBACK_INFERENCE_FAILED,
        FALLBACK_CUDA_OOM,
        FALLBACK_INVALID_RESULT,
    }
)


@dataclass(frozen=True)
class RetrievalResult:
    """Chunks plus the execution status of this single retrieval call.

    ``fallback_code`` is ``None`` when no reranker is configured (plain
    Vector-only retrieval, ``reranker_applied`` is also ``False``) and when a
    rerank completed successfully. It is a fixed code whenever a configured
    reranker failed and the Vector ordering was served instead.
    """

    chunks: list[SearchHit]
    reranker_applied: bool
    fallback_code: str | None = None


def _classify_fallback(exc: BaseException) -> str:
    """Map an exception to a fixed code without reading its message."""

    declared = getattr(exc, "fallback_code", None)
    if isinstance(declared, str) and declared in KNOWN_FALLBACK_CODES:
        return declared
    # torch.cuda.OutOfMemoryError is not imported here on purpose: torch is an
    # optional dependency of the reranker extras only.
    if "OutOfMemory" in type(exc).__name__:
        return FALLBACK_CUDA_OOM
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return FALLBACK_DEPENDENCY_MISSING
    return FALLBACK_INFERENCE_FAILED


def _renumber(hits: list[SearchHit]) -> list[SearchHit]:
    return [
        SearchHit(copy.deepcopy(hit.chunk), hit.score, index + 1)
        for index, hit in enumerate(hits)
    ]


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        reranker: Reranker | None = None,
        reranker_candidate_k: int = 20,
    ) -> None:
        if (
            isinstance(reranker_candidate_k, bool)
            or not isinstance(reranker_candidate_k, int)
            or reranker_candidate_k <= 0
        ):
            raise ValueError("reranker_candidate_k must be a positive integer")
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker
        self.reranker_candidate_k = reranker_candidate_k

    # -- validation ---------------------------------------------------------

    @staticmethod
    def _validate_query_and_top_k(query: str, top_k: int) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

    @staticmethod
    def _validate_filters(
        score_threshold: float | None, max_chunks_per_document: int | None
    ) -> None:
        if score_threshold is not None and (
            isinstance(score_threshold, bool) or not isinstance(score_threshold, Real)
        ):
            raise TypeError("score_threshold must be numeric or None")
        if max_chunks_per_document is not None and (
            isinstance(max_chunks_per_document, bool)
            or not isinstance(max_chunks_per_document, int)
            or max_chunks_per_document <= 0
        ):
            raise ValueError("max_chunks_per_document must be a positive integer or None")

    # -- vector stage -------------------------------------------------------

    def _collect_candidates(
        self,
        query: str,
        limit: int,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        query_embedding = self.embedder.embed_query(query)
        # Fetching the whole index costs O(N) per query and produced exactly the
        # same top-limit prefix (the filter loop below only ever walks from rank
        # 1). Any filter can drop early hits, so those paths keep the full scan;
        # the plain path only needs limit candidates.
        if score_threshold is None and max_chunks_per_document is None:
            fetch_k = limit
        else:
            fetch_k = self.vector_store.count
        candidates = self.vector_store.search(
            query_embedding,
            max(1, min(self.vector_store.count, fetch_k)),
        )
        selected: list[SearchHit] = []
        per_document: dict[str, int] = {}
        for hit in candidates:
            if score_threshold is not None and hit.score < float(score_threshold):
                continue
            used = per_document.get(hit.chunk.doc_id, 0)
            if max_chunks_per_document is not None and used >= max_chunks_per_document:
                continue
            per_document[hit.chunk.doc_id] = used + 1
            selected.append(SearchHit(copy.deepcopy(hit.chunk), hit.score, len(selected) + 1))
            if len(selected) >= limit:
                break
        return selected

    def vector_candidates(
        self,
        query: str,
        limit: int = 20,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        """Vector-only candidate pool, with no reranking applied.

        Exposed so an A/B evaluation can build one pool and feed the exact same
        ordered list to both systems, which removes candidate-pool drift between
        the Vector and reranker groups.
        """

        self._validate_query_and_top_k(query, limit)
        self._validate_filters(score_threshold, max_chunks_per_document)
        return self._collect_candidates(
            query, limit, score_threshold, max_chunks_per_document
        )

    # -- rerank stage -------------------------------------------------------

    def rerank_candidates(
        self,
        query: str,
        candidates: list[SearchHit],
        top_k: int = 5,
    ) -> RetrievalResult:
        """Rerank an already retrieved pool, reporting whether it really ran."""

        self._validate_query_and_top_k(query, top_k)
        pool = list(candidates)
        if self.reranker is None:
            return RetrievalResult(_renumber(pool[:top_k]), False, None)
        if not pool:
            return RetrievalResult([], False, None)
        try:
            reranked = self.reranker.rerank(query, pool, top_k)
        except Exception as exc:  # fail-closed: retrieval must stay available
            return RetrievalResult(_renumber(pool[:top_k]), False, _classify_fallback(exc))
        if not isinstance(reranked, list) or any(
            not isinstance(hit, SearchHit) for hit in reranked
        ):
            return RetrievalResult(
                _renumber(pool[:top_k]), False, FALLBACK_INVALID_RESULT
            )
        return RetrievalResult(_renumber(reranked), True, None)

    # -- public API ---------------------------------------------------------

    def retrieve_with_status(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> RetrievalResult:
        self._validate_query_and_top_k(query, top_k)
        self._validate_filters(score_threshold, max_chunks_per_document)
        selection_limit = (
            max(top_k, self.reranker_candidate_k)
            if self.reranker is not None
            else top_k
        )
        selected = self._collect_candidates(
            query, selection_limit, score_threshold, max_chunks_per_document
        )
        if self.reranker is None:
            return RetrievalResult(_renumber(selected), False, None)
        if not selected:
            return RetrievalResult([], False, None)
        return self.rerank_candidates(query, selected, top_k)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        return self.retrieve_with_status(
            query,
            top_k=top_k,
            score_threshold=score_threshold,
            max_chunks_per_document=max_chunks_per_document,
        ).chunks
