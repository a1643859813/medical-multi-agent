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
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

from .bm25_store import BM25Store
from .embeddings import Embedder
from .schemas import SearchHit
from .vector_store import VectorStore
from .reranker import Reranker

VALID_RETRIEVAL_MODES = frozenset({"dense", "bm25", "hybrid"})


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
    retrieval_mode: str = "dense"
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)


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
        embedder: Embedder | None,
        vector_store: VectorStore | None,
        reranker: Reranker | None = None,
        reranker_candidate_k: int = 20,
        *,
        bm25_store: BM25Store | None = None,
        retrieval_mode: str = "dense",
        rrf_k: int = 60,
        candidate_pool_k: int = 20,
    ) -> None:
        if (
            isinstance(reranker_candidate_k, bool)
            or not isinstance(reranker_candidate_k, int)
            or reranker_candidate_k <= 0
        ):
            raise ValueError("reranker_candidate_k must be a positive integer")
        if retrieval_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"retrieval_mode must be one of {sorted(VALID_RETRIEVAL_MODES)}"
            )
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer")
        if (
            isinstance(candidate_pool_k, bool)
            or not isinstance(candidate_pool_k, int)
            or candidate_pool_k <= 0
        ):
            raise ValueError("candidate_pool_k must be a positive integer")
        if retrieval_mode in ("dense", "hybrid") and (
            embedder is None or vector_store is None
        ):
            raise ValueError("dense and hybrid modes require embedder and vector_store")
        if retrieval_mode in ("bm25", "hybrid") and bm25_store is None:
            raw_chunks = getattr(vector_store, "_chunks", None) if vector_store is not None else None
            if isinstance(raw_chunks, list) and raw_chunks:
                bm25_store = BM25Store.from_chunks(raw_chunks)
            else:
                raise ValueError(
                    "bm25 and hybrid modes require bm25_store or a populated vector_store"
                )
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker
        self.reranker_candidate_k = reranker_candidate_k
        self.bm25_store = bm25_store
        self.retrieval_mode = retrieval_mode
        self.rrf_k = rrf_k
        self.candidate_pool_k = candidate_pool_k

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

    @staticmethod
    def _filter_hits(
        candidates: list[SearchHit],
        limit: int,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        selected: list[SearchHit] = []
        seen_chunks: set[str] = set()
        per_document: dict[str, int] = {}
        for hit in candidates:
            cid = hit.chunk.chunk_id
            if cid in seen_chunks:
                continue
            if score_threshold is not None and hit.score < float(score_threshold):
                continue
            used = per_document.get(hit.chunk.doc_id, 0)
            if max_chunks_per_document is not None and used >= max_chunks_per_document:
                continue
            seen_chunks.add(cid)
            per_document[hit.chunk.doc_id] = used + 1
            selected.append(SearchHit(copy.deepcopy(hit.chunk), hit.score, len(selected) + 1))
            if len(selected) >= limit:
                break
        return selected

    def _collect_dense_raw(
        self,
        query: str,
        limit: int,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        assert self.embedder is not None and self.vector_store is not None
        query_embedding = self.embedder.embed_query(query)
        if score_threshold is None and max_chunks_per_document is None:
            fetch_k = limit
        else:
            fetch_k = self.vector_store.count
        if self.vector_store.count == 0:
            return []
        candidates = self.vector_store.search(
            query_embedding,
            max(1, min(self.vector_store.count, fetch_k)),
        )
        return self._filter_hits(
            candidates, limit, score_threshold, max_chunks_per_document
        )

    def _collect_bm25_raw(
        self,
        query: str,
        limit: int,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        assert self.bm25_store is not None
        if self.bm25_store.count == 0:
            return []
        fetch_k = (
            limit
            if (score_threshold is None and max_chunks_per_document is None)
            else self.bm25_store.count
        )
        candidates = self.bm25_store.search(
            query, max(1, min(self.bm25_store.count, fetch_k))
        )
        return self._filter_hits(
            candidates, limit, score_threshold, max_chunks_per_document
        )

    def _collect_with_provenance(
        self,
        query: str,
        limit: int,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
        mode: str | None = None,
    ) -> tuple[list[SearchHit], dict[str, dict[str, Any]]]:
        active_mode = mode or self.retrieval_mode
        if active_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"retrieval_mode must be one of {sorted(VALID_RETRIEVAL_MODES)}"
            )
        if active_mode == "dense":
            hits = self._collect_dense_raw(
                query, limit, score_threshold, max_chunks_per_document
            )
            prov = {
                h.chunk.chunk_id: {
                    "source": "dense",
                    "dense_rank": h.rank,
                    "bm25_rank": None,
                    "dense_score": h.score,
                    "bm25_score": None,
                    "rrf_score": None,
                }
                for h in hits
            }
            return hits, prov

        if active_mode == "bm25":
            hits = self._collect_bm25_raw(
                query, limit, score_threshold, max_chunks_per_document
            )
            prov = {
                h.chunk.chunk_id: {
                    "source": "bm25",
                    "dense_rank": None,
                    "bm25_rank": h.rank,
                    "dense_score": None,
                    "bm25_score": h.score,
                    "rrf_score": None,
                }
                for h in hits
            }
            return hits, prov

        # Hybrid: Dense + BM25 dual recall + Reciprocal Rank Fusion (RRF)
        pool_k = max(limit, self.candidate_pool_k)
        dense_hits = self._collect_dense_raw(
            query, pool_k, score_threshold=None, max_chunks_per_document=None
        )
        bm25_hits = self._collect_bm25_raw(
            query, pool_k, score_threshold=None, max_chunks_per_document=None
        )
        fused_scores: dict[str, float] = {}
        chunks_by_id: dict[str, Any] = {}
        prov_all: dict[str, dict[str, Any]] = {}

        for h in dense_hits:
            cid = h.chunk.chunk_id
            chunks_by_id[cid] = h.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + h.rank)
            prov_all[cid] = {
                "source": "dense",
                "dense_rank": h.rank,
                "bm25_rank": None,
                "dense_score": h.score,
                "bm25_score": None,
                "rrf_score": 0.0,
            }
        for h in bm25_hits:
            cid = h.chunk.chunk_id
            chunks_by_id.setdefault(cid, h.chunk)
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + h.rank)
            if cid in prov_all:
                prov_all[cid]["source"] = "both"
                prov_all[cid]["bm25_rank"] = h.rank
                prov_all[cid]["bm25_score"] = h.score
            else:
                prov_all[cid] = {
                    "source": "bm25",
                    "dense_rank": None,
                    "bm25_rank": h.rank,
                    "dense_score": None,
                    "bm25_score": h.score,
                    "rrf_score": 0.0,
                }

        for cid, score in fused_scores.items():
            prov_all[cid]["rrf_score"] = score

        ordered = sorted(
            fused_scores.items(),
            key=lambda kv: (
                -kv[1],
                min(
                    r
                    for r in (
                        prov_all[kv[0]]["dense_rank"],
                        prov_all[kv[0]]["bm25_rank"],
                    )
                    if r is not None
                ),
                kv[0],
            ),
        )
        fused_candidates = [
            SearchHit(copy.deepcopy(chunks_by_id[cid]), score, rank)
            for rank, (cid, score) in enumerate(ordered, 1)
        ]
        selected = self._filter_hits(
            fused_candidates, limit, score_threshold, max_chunks_per_document
        )
        selected_prov = {h.chunk.chunk_id: prov_all[h.chunk.chunk_id] for h in selected}
        return selected, selected_prov

    def _collect_candidates(
        self,
        query: str,
        limit: int,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        hits, _ = self._collect_with_provenance(
            query, limit, score_threshold, max_chunks_per_document
        )
        return hits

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
        retrieval_mode: str | None = None,
    ) -> RetrievalResult:
        self._validate_query_and_top_k(query, top_k)
        self._validate_filters(score_threshold, max_chunks_per_document)
        active_mode = retrieval_mode or self.retrieval_mode
        selection_limit = (
            max(top_k, self.reranker_candidate_k)
            if self.reranker is not None
            else top_k
        )
        selected, provenance = self._collect_with_provenance(
            query, selection_limit, score_threshold, max_chunks_per_document, mode=active_mode
        )
        if self.reranker is None:
            return RetrievalResult(
                _renumber(selected),
                False,
                None,
                retrieval_mode=active_mode,
                provenance=provenance,
            )
        if not selected:
            return RetrievalResult(
                [],
                False,
                None,
                retrieval_mode=active_mode,
                provenance={},
            )
        reranked = self.rerank_candidates(query, selected, top_k)
        kept_prov = {
            h.chunk.chunk_id: provenance[h.chunk.chunk_id]
            for h in reranked.chunks
            if h.chunk.chunk_id in provenance
        }
        return RetrievalResult(
            reranked.chunks,
            reranked.reranker_applied,
            reranked.fallback_code,
            retrieval_mode=active_mode,
            provenance=kept_prov,
        )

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
