"""Comparable chunk-level retrieval benchmark for two chunking strategies.

Hash-based runs validate engineering only.  They must not be presented as
medical retrieval quality or as evidence that one chunker is clinically better.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from rag.embeddings import DeterministicHashEmbedder, Embedder, SentenceTransformerEmbedder
from rag.retriever import Retriever
from rag.schemas import DocumentChunk, SearchHit
from rag.vector_store import InMemoryVectorStore


_CASE_FIELDS = frozenset({"case_id", "query", "expected_doc_id", "evidence_terms"})


def _non_blank(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class ChunkingBenchmarkCase:
    case_id: str
    query: str
    expected_doc_id: str
    evidence_terms: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _non_blank(self.case_id, "case_id"))
        object.__setattr__(self, "query", _non_blank(self.query, "query"))
        object.__setattr__(
            self, "expected_doc_id", _non_blank(self.expected_doc_id, "expected_doc_id")
        )
        if (
            not isinstance(self.evidence_terms, tuple)
            or not self.evidence_terms
            or any(not isinstance(term, str) or not term.strip() for term in self.evidence_terms)
        ):
            raise ValueError("evidence_terms must be a non-empty tuple of strings")
        normalized = tuple(term.strip() for term in self.evidence_terms)
        if len(set(normalized)) != len(normalized):
            raise ValueError("evidence_terms must not contain duplicates")
        object.__setattr__(self, "evidence_terms", normalized)


def load_benchmark_cases(path: str | Path) -> list[ChunkingBenchmarkCase]:
    source = Path(path)
    cases: list[ChunkingBenchmarkCase] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid benchmark JSON at line {line_number}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"benchmark line {line_number} must be an object")
        unknown = sorted(set(value) - _CASE_FIELDS)
        if unknown:
            raise ValueError(f"unknown field at line {line_number}: {unknown[0]}")
        missing = sorted(_CASE_FIELDS - set(value))
        if missing:
            raise ValueError(f"missing field at line {line_number}: {missing[0]}")
        terms = value["evidence_terms"]
        if not isinstance(terms, list):
            raise ValueError(f"evidence_terms must be a list at line {line_number}")
        case = ChunkingBenchmarkCase(
            case_id=value["case_id"],
            query=value["query"],
            expected_doc_id=value["expected_doc_id"],
            evidence_terms=tuple(terms),
        )
        if case.case_id in seen:
            raise ValueError(f"duplicate case_id: {case.case_id}")
        seen.add(case.case_id)
        cases.append(case)
    if not cases:
        raise ValueError("benchmark dataset contains no cases")
    return cases


def _chunk_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"chunk set not found: {path.name}")
    matched = {
        candidate
        for pattern in ("*.chunks.jsonl", "semantic_chunks.jsonl", "pilot_chunks.jsonl")
        for candidate in path.rglob(pattern)
    }
    return sorted(matched)


def load_chunk_set(path: str | Path) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    seen: set[str] = set()
    files = _chunk_files(Path(path))
    if not files:
        raise ValueError("chunk set contains no supported JSONL files")
    for source in files:
        for line_number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
                chunk = DocumentChunk.from_dict(value)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid chunk record in {source.name} at line {line_number}"
                ) from exc
            if chunk.chunk_id in seen:
                raise ValueError(f"duplicate chunk_id: {chunk.chunk_id}")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    if not chunks:
        raise ValueError("chunk set contains no chunks")
    return chunks


def normalize_evidence_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = value.translate(str.maketrans({"⁃": "-", "–": "-", "—": "-", "−": "-"}))
    return re.sub(r"\s+", "", value)


def _evidence_match(hit: SearchHit, case: ChunkingBenchmarkCase) -> bool:
    if hit.chunk.doc_id != case.expected_doc_id:
        return False
    text = normalize_evidence_text(hit.chunk.text)
    return all(normalize_evidence_text(term) in text for term in case.evidence_terms)


def _first_rank(hits: list[SearchHit], predicate: Any) -> int | None:
    for rank, hit in enumerate(hits, 1):
        if predicate(hit):
            return rank
    return None


def _hit_rate(ranks: list[int | None], k: int) -> float:
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def _percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def evaluate_chunk_set(
    *,
    name: str,
    chunks: list[DocumentChunk],
    cases: list[ChunkingBenchmarkCase],
    embedder: Embedder,
    top_k: int = 5,
) -> dict[str, Any]:
    _non_blank(name, "name")
    if not chunks or any(not isinstance(item, DocumentChunk) for item in chunks):
        raise ValueError("chunks must be a non-empty DocumentChunk list")
    if not cases or any(not isinstance(item, ChunkingBenchmarkCase) for item in cases):
        raise ValueError("cases must be a non-empty ChunkingBenchmarkCase list")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    known_docs = {item.doc_id for item in chunks}
    missing = sorted({case.expected_doc_id for case in cases} - known_docs)
    if missing:
        raise ValueError(f"benchmark references unknown document: {missing[0]}")

    vectors = embedder.embed_documents([item.text for item in chunks])
    if len(vectors) != len(chunks):
        raise ValueError("embedder output count does not match chunks")
    store = InMemoryVectorStore()
    store.add(chunks, vectors)
    retriever = Retriever(embedder, store)
    doc_ranks: list[int | None] = []
    evidence_ranks: list[int | None] = []
    elapsed_values: list[float] = []
    case_results: list[dict[str, Any]] = []
    retrieval_depth = max(top_k, 5)
    for case in cases:
        started = time.perf_counter()
        hits = retriever.retrieve(case.query, top_k=retrieval_depth)
        elapsed_ms = (time.perf_counter() - started) * 1000
        doc_rank = _first_rank(hits, lambda hit: hit.chunk.doc_id == case.expected_doc_id)
        evidence_rank = _first_rank(hits, lambda hit: _evidence_match(hit, case))
        doc_ranks.append(doc_rank)
        evidence_ranks.append(evidence_rank)
        elapsed_values.append(elapsed_ms)
        case_results.append({
            "case_id": case.case_id,
            "document_rank": doc_rank,
            "evidence_rank": evidence_rank,
            "retrieved_chunk_ids": [hit.chunk.chunk_id for hit in hits],
            "retrieved_doc_ids": [hit.chunk.doc_id for hit in hits],
            "elapsed_ms": round(elapsed_ms, 3),
        })

    lengths = [len(item.text) for item in chunks]
    return {
        "name": name,
        "case_count": len(cases),
        "chunk_count": len(chunks),
        "average_chunk_chars": round(mean(lengths), 3),
        "p50_chunk_chars": _percentile(lengths, 0.5),
        "p90_chunk_chars": _percentile(lengths, 0.9),
        "under_100_chunk_count": sum(value < 100 for value in lengths),
        "fragment_rate": sum(value < 100 for value in lengths) / len(lengths),
        "document_hit_at_1": _hit_rate(doc_ranks, 1),
        "document_hit_at_3": _hit_rate(doc_ranks, 3),
        "document_hit_at_5": _hit_rate(doc_ranks, 5),
        "document_mrr": mean(1.0 / rank if rank else 0.0 for rank in doc_ranks),
        "evidence_hit_at_1": _hit_rate(evidence_ranks, 1),
        "evidence_hit_at_3": _hit_rate(evidence_ranks, 3),
        "evidence_hit_at_5": _hit_rate(evidence_ranks, 5),
        "evidence_mrr": mean(1.0 / rank if rank else 0.0 for rank in evidence_ranks),
        "average_retrieval_ms": round(mean(elapsed_values), 3),
        "cases": case_results,
    }


def run_ab_benchmark(
    *,
    baseline_chunks: list[DocumentChunk],
    hybrid_chunks: list[DocumentChunk],
    cases: list[ChunkingBenchmarkCase],
    embedder: Embedder,
    top_k: int = 5,
) -> dict[str, Any]:
    baseline = evaluate_chunk_set(
        name="baseline", chunks=baseline_chunks, cases=cases, embedder=embedder, top_k=top_k
    )
    hybrid = evaluate_chunk_set(
        name="hybrid", chunks=hybrid_chunks, cases=cases, embedder=embedder, top_k=top_k
    )
    comparable = (
        "document_hit_at_1",
        "document_hit_at_3",
        "document_hit_at_5",
        "document_mrr",
        "evidence_hit_at_1",
        "evidence_hit_at_3",
        "evidence_hit_at_5",
        "evidence_mrr",
        "fragment_rate",
    )
    if isinstance(embedder, DeterministicHashEmbedder) or (
        getattr(embedder, "model_name", "") == "deterministic-hash-v1"
    ):
        label = "DETERMINISTIC TEST"
    elif isinstance(embedder, SentenceTransformerEmbedder):
        label = "REAL"
    else:
        label = "CUSTOM TEST"
    return {
        "schema_version": 1,
        "evidence_label": label,
        "embedding_model": getattr(embedder, "model_name", type(embedder).__name__),
        "top_k": top_k,
        "systems": {"baseline": baseline, "hybrid": hybrid},
        "comparison": {
            f"{name}_delta": round(float(hybrid[name]) - float(baseline[name]), 6)
            for name in comparable
        },
        "medical_quality_claim": False,
    }
