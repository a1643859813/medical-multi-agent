"""Fixed-corpus Vector versus local reranker evaluation.

The module never downloads a model or rebuilds an index. The CLI accepts an
explicit local reranker directory and compares the same persisted FAISS index,
embedding backend and benchmark cases for both systems.

Two entry points exist:

* :func:`compare_vector_and_reranker` — legacy comparison taking two retrievers.
  Kept unchanged for backward compatibility; it cannot prove whether the
  reranker really ran, so new experiments should not use it.
* :func:`run_ab_experiment` — the fair A/B used by the CLI. It builds **one**
  Vector candidate pool per query and feeds the exact same ordered list to both
  groups, then records ``reranker_applied`` / ``fallback_code`` per case.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from evaluation.chunking_benchmark import (
    ChunkingBenchmarkCase,
    load_benchmark_cases,
    normalize_evidence_text,
)
from evaluation.preflight import format_report, run_preflight
from rag.reranker import LocalCrossEncoderReranker
from rag.retriever import Retriever
from rag.runtime import create_openai_compatible_retriever
from rag.schemas import SearchHit

SCHEMA_VERSION = 2

METRIC_DEFINITIONS = {
    "evidence_hit_at_k": (
        "正确 doc_id 且规范化后的 chunk 文本包含该 case 的全部 evidence_terms，"
        "并且该 chunk 出现在前 k 名。"
    ),
    "evidence_mrr": "evidence 首次出现名次的倒数；未命中计 0。mean 后保留 6 位小数。",
    "document_hit_at_k": "正确 doc_id 出现在前 k 名，不检查证据词。",
    "candidate_pool": (
        "每组 query 只做一次 Vector 检索得到 Top N 候选池，A 组取前 final_top_k，"
        "B 组把同一份有序候选池交给 reranker，确保两组候选集合与顺序完全一致。"
    ),
    "reranker_success_rate": (
        "成功重排的 case 数 / 有效候选池数（候选池非空的 case 数）。"
        "有效候选池为 0 时为 null，不伪造成 0 或 100%。"
    ),
    "reranker_coverage": "成功重排的 case 数 / 总查询数。空候选池拉低覆盖率，但不构成失败。",
    "empty_pool_count": (
        "Vector 检索没有返回任何候选（向量池为空）的 case 数。"
        "空池无法重排，不属于模型异常：不计 fallback、不触发 degraded。"
    ),
    "fallback_count": "已配置 reranker 且候选池非空，但本次未成功重排（安全回退到 Vector）的 case 数。",
    "degraded": "仅由实际 reranker fallback 触发（fallback_count > 0）；空候选池不会导致 degraded。",
}


# ---------------------------------------------------------------------------
# Legacy helpers (unchanged behaviour)
# ---------------------------------------------------------------------------


def _first_rank(hits: Iterable[SearchHit], predicate: Any) -> int | None:
    for rank, hit in enumerate(hits, 1):
        if predicate(hit):
            return rank
    return None


def _evidence_match(hit: SearchHit, case: ChunkingBenchmarkCase) -> bool:
    if hit.chunk.doc_id != case.expected_doc_id:
        return False
    text = normalize_evidence_text(hit.chunk.text)
    return all(normalize_evidence_text(term) in text for term in case.evidence_terms)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[round((len(ordered) - 1) * fraction)], 3)


def _rate(rows: list[dict[str, Any]], field: str, top_k: int) -> float:
    return round(
        sum(row[field] is not None and row[field] <= top_k for row in rows) / len(rows),
        6,
    )


def _mrr(rows: list[dict[str, Any]], field: str) -> float:
    return round(
        mean(1.0 / row[field] if row[field] is not None else 0.0 for row in rows),
        6,
    )


def _evaluate(
    retriever: Any,
    cases: list[ChunkingBenchmarkCase],
    *,
    request_top_k: int,
    final_top_k: int,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for case in cases:
        started = time.perf_counter()
        try:
            hits = list(retriever.retrieve(case.query, top_k=request_top_k))
            final_hits = hits[:final_top_k]
            records.append({
                "case_id": case.case_id,
                "status": "completed",
                "document_rank": _first_rank(
                    final_hits, lambda hit: hit.chunk.doc_id == case.expected_doc_id,
                ),
                "evidence_rank": _first_rank(
                    final_hits, lambda hit: _evidence_match(hit, case),
                ),
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "provenance_complete": bool(final_hits) and all(
                    hit.chunk.doc_id and hit.chunk.chunk_id and hit.chunk.title
                    for hit in final_hits
                ),
                "chunk_ids": [hit.chunk.chunk_id for hit in final_hits],
                "doc_ids": [hit.chunk.doc_id for hit in final_hits],
            })
        except Exception as exc:
            records.append({
                "case_id": case.case_id,
                "status": "failed",
                "error_type": type(exc).__name__,
                "document_rank": None,
                "evidence_rank": None,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "provenance_complete": False,
                "chunk_ids": [],
                "doc_ids": [],
            })

    latencies = [row["latency_ms"] for row in records if row["status"] == "completed"]
    return {
        "case_count": len(records),
        "document_hit_at_1": _rate(records, "document_rank", 1),
        "document_hit_at_3": _rate(records, "document_rank", 3),
        "document_mrr": _mrr(records, "document_rank"),
        "evidence_hit_at_1": _rate(records, "evidence_rank", 1),
        "evidence_hit_at_3": _rate(records, "evidence_rank", 3),
        "evidence_hit_at_5": _rate(records, "evidence_rank", 5),
        "evidence_mrr": _mrr(records, "evidence_rank"),
        "average_latency_ms": round(mean(latencies), 3) if latencies else None,
        "p50_latency_ms": _percentile(latencies, 0.5),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "failure_count": sum(row["status"] != "completed" for row in records),
        "failure_rate": round(
            sum(row["status"] != "completed" for row in records) / len(records), 6,
        ),
        "provenance_complete_rate": round(
            sum(bool(row["provenance_complete"]) for row in records) / len(records), 6,
        ),
        "records": records,
    }


def _rank_movement(vector: dict[str, Any], reranked: dict[str, Any]) -> dict[str, Any]:
    right = {row["case_id"]: row for row in reranked["records"]}
    counters = {
        "eligible_count": 0,
        "promoted_to_rank1_count": 0,
        "promoted_to_rank2_3_count": 0,
        "improved_other_count": 0,
        "unchanged_count": 0,
        "decreased_count": 0,
        "dropped_out_of_top5_count": 0,
    }
    for row in vector["records"]:
        vector_rank = row["evidence_rank"]
        if vector_rank is None or not 2 <= vector_rank <= 5:
            continue
        counters["eligible_count"] += 1
        reranked_rank = right[row["case_id"]]["evidence_rank"]
        if reranked_rank is None:
            counters["dropped_out_of_top5_count"] += 1
        elif reranked_rank == vector_rank:
            counters["unchanged_count"] += 1
        elif reranked_rank > vector_rank:
            counters["decreased_count"] += 1
        elif reranked_rank == 1:
            counters["promoted_to_rank1_count"] += 1
        elif reranked_rank <= 3:
            counters["promoted_to_rank2_3_count"] += 1
        else:
            counters["improved_other_count"] += 1
    denominator = counters["eligible_count"]
    counters["eligible_rate"] = 1.0 if denominator else 0.0
    counters["promoted_to_rank1_rate"] = round(
        counters["promoted_to_rank1_count"] / denominator, 6,
    ) if denominator else 0.0
    return counters


def compare_vector_and_reranker(
    vector_retriever: Any,
    reranker_retriever: Any,
    cases: Iterable[ChunkingBenchmarkCase],
    *,
    candidate_pool_size: int = 20,
    final_top_k: int = 5,
) -> dict[str, Any]:
    """Legacy two-retriever comparison.

    Kept for backward compatibility. It issues two independent retrievals and
    cannot report whether the reranker really executed, so it must not be used
    to produce a formal A/B conclusion. Use :func:`run_ab_experiment` instead.
    """

    if candidate_pool_size <= final_top_k:
        raise ValueError("candidate_pool_size must exceed final_top_k")
    case_list = list(cases)
    if not case_list:
        raise ValueError("cases must not be empty")
    vector = _evaluate(
        vector_retriever, case_list,
        request_top_k=candidate_pool_size,
        final_top_k=final_top_k,
    )
    reranked = _evaluate(
        reranker_retriever, case_list,
        request_top_k=final_top_k,
        final_top_k=final_top_k,
    )
    comparable = (
        "document_hit_at_1", "document_hit_at_3", "document_mrr",
        "evidence_hit_at_1", "evidence_hit_at_3", "evidence_hit_at_5", "evidence_mrr",
        "average_latency_ms", "p95_latency_ms", "failure_rate",
    )
    return {
        "candidate_pool_size": candidate_pool_size,
        "final_top_k": final_top_k,
        "vector_only": vector,
        "vector_plus_reranker": reranked,
        "delta": {
            name: round(reranked[name] - vector[name], 6)
            for name in comparable
            if vector[name] is not None and reranked[name] is not None
        },
        "rank_movement": _rank_movement(vector, reranked),
    }


# ---------------------------------------------------------------------------
# Fair A/B on a single shared candidate pool
# ---------------------------------------------------------------------------


def _group_metrics(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    evidence = f"{prefix}_evidence_rank"
    document = f"{prefix}_document_rank"
    return {
        "document_hit_at_1": _rate(rows, document, 1),
        "document_hit_at_3": _rate(rows, document, 3),
        "document_mrr": _mrr(rows, document),
        "evidence_hit_at_1": _rate(rows, evidence, 1),
        "evidence_hit_at_3": _rate(rows, evidence, 3),
        "evidence_hit_at_5": _rate(rows, evidence, 5),
        "evidence_mrr": _mrr(rows, evidence),
    }


def _provenance_preserved(
    pool: Sequence[SearchHit], top: Sequence[SearchHit]
) -> bool:
    """Compare existing source fields before/after reranking.

    Only fields that exist in the retrieved chunk are compared; missing optional
    fields are not required to be filled in, and no field is ever rewritten.
    """

    before = {hit.chunk.chunk_id: hit.chunk.to_dict() for hit in pool}
    for hit in top:
        original = before.get(hit.chunk.chunk_id)
        if original is None:
            return False
        if hit.chunk.to_dict() != original:
            return False
    return True


def run_ab_experiment(
    retriever: Retriever,
    cases: Iterable[ChunkingBenchmarkCase],
    *,
    candidate_pool_size: int = 20,
    final_top_k: int = 5,
) -> dict[str, Any]:
    """Run a fair Vector-vs-reranker comparison.

    One Vector retrieval per query produces the candidate pool. Group A takes
    ``pool[:final_top_k]``; group B hands the identical ordered pool to the
    reranker. Both groups therefore share query, gold and candidate pool.
    """

    if isinstance(candidate_pool_size, bool) or not isinstance(candidate_pool_size, int):
        raise ValueError("candidate_pool_size must be an integer")
    if isinstance(final_top_k, bool) or not isinstance(final_top_k, int):
        raise ValueError("final_top_k must be an integer")
    if candidate_pool_size <= final_top_k or final_top_k <= 0:
        raise ValueError("candidate_pool_size must exceed final_top_k")
    case_list = list(cases)
    if not case_list:
        raise ValueError("cases must not be empty")

    rows: list[dict[str, Any]] = []
    for case in case_list:
        started = time.perf_counter()
        pool = retriever.vector_candidates(case.query, candidate_pool_size)
        vector_top = pool[:final_top_k]
        rerank_started = time.perf_counter()
        result = retriever.rerank_candidates(case.query, pool, final_top_k)
        rerank_latency = round((time.perf_counter() - rerank_started) * 1000, 3)
        reranker_top = list(result.chunks)

        vector_evidence = _first_rank(
            vector_top, lambda hit: _evidence_match(hit, case)
        )
        reranker_evidence = _first_rank(
            reranker_top, lambda hit: _evidence_match(hit, case)
        )
        rows.append(
            {
                "query_id": case.case_id,
                "query": case.query,
                "gold_doc_id": case.expected_doc_id,
                "gold_evidence_terms": list(case.evidence_terms),
                "vector_gold_doc_id": case.expected_doc_id,
                "vector_gold_evidence_terms": list(case.evidence_terms),
                "reranker_gold_doc_id": case.expected_doc_id,
                "reranker_gold_evidence_terms": list(case.evidence_terms),
                "vector_pool_ids": [hit.chunk.chunk_id for hit in pool],
                "vector_top5": [hit.chunk.chunk_id for hit in vector_top],
                "reranker_top5": [hit.chunk.chunk_id for hit in reranker_top],
                "vector_evidence_rank": vector_evidence,
                "reranker_evidence_rank": reranker_evidence,
                "vector_document_rank": _first_rank(
                    vector_top, lambda hit: hit.chunk.doc_id == case.expected_doc_id
                ),
                "reranker_document_rank": _first_rank(
                    reranker_top, lambda hit: hit.chunk.doc_id == case.expected_doc_id
                ),
                "reranker_applied": result.reranker_applied,
                "fallback_code": result.fallback_code,
                "provenance_preserved": _provenance_preserved(pool, reranker_top),
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "rerank_latency_ms": rerank_latency,
            }
        )

    vector_metrics = _group_metrics(rows, "vector")
    reranker_metrics = _group_metrics(rows, "reranker")
    applied_count = sum(1 for row in rows if row["reranker_applied"])
    fallback_rows = [row for row in rows if row["fallback_code"]]
    fallback_count = len(fallback_rows)
    # An empty pool means there was nothing to rerank. It is not a model
    # failure: no fallback code, no degraded flag, and it must not enter the
    # success-rate denominator (otherwise the rate silently drops for reasons
    # that have nothing to do with the reranker).
    empty_pool_count = sum(1 for row in rows if not row["vector_pool_ids"])
    valid_pool_count = len(rows) - empty_pool_count
    rerank_latencies = [row["rerank_latency_ms"] for row in rows if row["reranker_applied"]]

    movement = _rank_movement(
        {"records": [{"case_id": r["query_id"], "evidence_rank": r["vector_evidence_rank"]} for r in rows]},
        {"records": [{"case_id": r["query_id"], "evidence_rank": r["reranker_evidence_rank"]} for r in rows]},
    )

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "candidate_pool_size": candidate_pool_size,
        "final_top_k": final_top_k,
        "case_count": len(rows),
        "success_count": len(rows),
        "reranker_success_count": applied_count,
        "reranker_success_rate": (
            round(applied_count / valid_pool_count, 6) if valid_pool_count else None
        ),
        "reranker_coverage": round(applied_count / len(rows), 6),
        "empty_pool_count": empty_pool_count,
        "valid_pool_count": valid_pool_count,
        "fallback_count": fallback_count,
        "degraded": fallback_count > 0,
        "failed_case_ids": [row["query_id"] for row in fallback_rows],
        "average_rerank_latency_ms": (
            round(mean(rerank_latencies), 3) if rerank_latencies else None
        ),
        "vector": vector_metrics,
        "reranker": reranker_metrics,
        "delta": {
            key: round(reranker_metrics[key] - vector_metrics[key], 6)
            for key in vector_metrics
        },
        "rank_movement": movement,
        "cases": rows,
        "metric_definitions": dict(METRIC_DEFINITIONS),
    }
    result["manifest"] = build_manifest(
        result,
        dataset_path=None,
        index_path=None,
        reranker_model_path=None,
        reranker_model_name=None,
        embedding_model=getattr(getattr(retriever, "embedder", None), "model_name", None),
        config={
            "candidate_pool_size": candidate_pool_size,
            "final_top_k": final_top_k,
            "reranker_candidate_k": getattr(retriever, "reranker_candidate_k", None),
        },
    )
    return result


def _sha256_file(path: str | Path | None) -> str | None:
    if path is None:
        return None
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def build_manifest(
    result: Mapping[str, Any],
    *,
    dataset_path: str | Path | None,
    index_path: str | Path | None,
    reranker_model_path: str | Path | None,
    reranker_model_name: str | None,
    embedding_model: str | None,
    config: Mapping[str, Any],
    index_info: Mapping[str, Any] | None = None,
    runner_kind: str = "live",
) -> dict[str, Any]:
    """Reproducibility manifest. Contains no secrets and no exception text."""

    import datetime as _dt

    dataset = {
        "path": str(dataset_path) if dataset_path is not None else None,
        "sha256": _sha256_file(dataset_path),
        "case_count": result.get("case_count"),
        "gold": "expected_doc_id + evidence_terms（与 query 同文件，两组共用）",
    }
    index: dict[str, Any] = {
        "path": str(index_path) if index_path is not None else None,
        "manifest_sha256": None,
        "index_sha256": None,
        "chunk_count": None,
        "embedding_dimension": None,
        "index_version": None,
    }
    if index_path is not None:
        index["manifest_sha256"] = _sha256_file(Path(index_path) / "manifest.json")
        index["index_sha256"] = _sha256_file(Path(index_path) / "index.faiss")
        try:
            payload = json.loads(
                (Path(index_path) / "manifest.json").read_text(encoding="utf-8")
            )
            index["chunk_count"] = payload.get("chunk_count")
            index["embedding_dimension"] = payload.get("embedding_dimension")
            index["index_version"] = payload.get("index_version")
        except (OSError, ValueError):
            pass
    if index_info:
        for key in ("chunk_count", "embedding_dimension", "index_version"):
            if index_info.get(key) is not None:
                index[key] = index_info[key]

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "runner_kind": runner_kind,
        "dataset": dataset,
        "index": index,
        "reranker": {
            "model_path": str(reranker_model_path) if reranker_model_path else None,
            "model_name": reranker_model_name,
            "weights_downloaded_by_runner": False,
        },
        "embedding_model": embedding_model,
        "config": dict(config),
        "case_count": result.get("case_count"),
        "success_count": result.get("success_count"),
        "reranker_success_count": result.get("reranker_success_count"),
        "reranker_success_rate": result.get("reranker_success_rate"),
        "reranker_coverage": result.get("reranker_coverage"),
        "valid_pool_count": result.get("valid_pool_count"),
        "empty_pool_count": result.get("empty_pool_count"),
        "fallback_count": result.get("fallback_count"),
        "degraded": result.get("degraded"),
        "failed_case_ids": result.get("failed_case_ids", []),
        "metric_definitions": dict(METRIC_DEFINITIONS),
    }


# ---------------------------------------------------------------------------
# Standardised outputs
# ---------------------------------------------------------------------------


def _vector_case_row(case: Mapping[str, Any]) -> dict[str, Any]:
    rank = case["vector_evidence_rank"]
    return {
        "query_id": case["query_id"],
        "gold_doc_id": case["gold_doc_id"],
        "gold_evidence_terms": case["gold_evidence_terms"],
        "vector_pool_ids": case["vector_pool_ids"],
        "top5": case["vector_top5"],
        "document_rank": case["vector_document_rank"],
        "evidence_rank": rank,
        "hit_at_1": rank is not None and rank <= 1,
        "hit_at_3": rank is not None and rank <= 3,
        "hit_at_5": rank is not None and rank <= 5,
        "reciprocal_rank": round(1.0 / rank, 6) if rank else 0.0,
        "latency_ms": case["latency_ms"],
    }


def _reranker_case_row(case: Mapping[str, Any]) -> dict[str, Any]:
    rank = case["reranker_evidence_rank"]
    return {
        "query_id": case["query_id"],
        "gold_doc_id": case["gold_doc_id"],
        "gold_evidence_terms": case["gold_evidence_terms"],
        "vector_pool_ids": case["vector_pool_ids"],
        "top5": case["reranker_top5"],
        "document_rank": case["reranker_document_rank"],
        "evidence_rank": rank,
        "hit_at_1": rank is not None and rank <= 1,
        "hit_at_3": rank is not None and rank <= 3,
        "hit_at_5": rank is not None and rank <= 5,
        "reciprocal_rank": round(1.0 / rank, 6) if rank else 0.0,
        "reranker_applied": case["reranker_applied"],
        "fallback_code": case["fallback_code"],
        "provenance_preserved": case["provenance_preserved"],
        "latency_ms": case["latency_ms"],
        "rerank_latency_ms": case["rerank_latency_ms"],
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


CSV_FIELDS = (
    "row_type",
    "query_id",
    "vector_evidence_rank",
    "reranker_evidence_rank",
    "vector_hit_at_1",
    "reranker_hit_at_1",
    "vector_hit_at_3",
    "reranker_hit_at_3",
    "vector_hit_at_5",
    "reranker_hit_at_5",
    "vector_reciprocal_rank",
    "reranker_reciprocal_rank",
    "rank_delta",
    "reranker_applied",
    "fallback_code",
    "latency_ms",
)


def write_experiment_outputs(
    result: Mapping[str, Any],
    output_dir: str | Path,
    *,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Write vector_cases.jsonl / reranker_cases.jsonl / comparison.csv / manifest.json."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cases = list(result["cases"])

    vector_path = directory / "vector_cases.jsonl"
    reranker_path = directory / "reranker_cases.jsonl"
    comparison_path = directory / "comparison.csv"
    manifest_path = directory / "manifest.json"

    _write_jsonl(vector_path, (_vector_case_row(case) for case in cases))
    _write_jsonl(reranker_path, (_reranker_case_row(case) for case in cases))

    with comparison_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for case in cases:
            vector_rank = case["vector_evidence_rank"]
            reranker_rank = case["reranker_evidence_rank"]
            writer.writerow(
                {
                    "row_type": "case",
                    "query_id": case["query_id"],
                    "vector_evidence_rank": vector_rank,
                    "reranker_evidence_rank": reranker_rank,
                    "vector_hit_at_1": int(vector_rank is not None and vector_rank <= 1),
                    "reranker_hit_at_1": int(reranker_rank is not None and reranker_rank <= 1),
                    "vector_hit_at_3": int(vector_rank is not None and vector_rank <= 3),
                    "reranker_hit_at_3": int(reranker_rank is not None and reranker_rank <= 3),
                    "vector_hit_at_5": int(vector_rank is not None and vector_rank <= 5),
                    "reranker_hit_at_5": int(reranker_rank is not None and reranker_rank <= 5),
                    "vector_reciprocal_rank": round(1.0 / vector_rank, 6) if vector_rank else 0.0,
                    "reranker_reciprocal_rank": round(1.0 / reranker_rank, 6) if reranker_rank else 0.0,
                    "rank_delta": (
                        reranker_rank - vector_rank
                        if reranker_rank is not None and vector_rank is not None
                        else ""
                    ),
                    "reranker_applied": case["reranker_applied"],
                    "fallback_code": case["fallback_code"] or "",
                    "latency_ms": case["latency_ms"],
                }
            )
        summary = {
            "row_type": "summary",
            "query_id": f"total={len(cases)}",
            "vector_hit_at_1": result["vector"]["evidence_hit_at_1"],
            "reranker_hit_at_1": result["reranker"]["evidence_hit_at_1"],
            "vector_hit_at_3": result["vector"]["evidence_hit_at_3"],
            "reranker_hit_at_3": result["reranker"]["evidence_hit_at_3"],
            "vector_hit_at_5": result["vector"]["evidence_hit_at_5"],
            "reranker_hit_at_5": result["reranker"]["evidence_hit_at_5"],
            "vector_reciprocal_rank": result["vector"]["evidence_mrr"],
            "reranker_reciprocal_rank": result["reranker"]["evidence_mrr"],
            "reranker_applied": f"success={result['reranker_success_count']}",
            "fallback_code": f"fallbacks={result['fallback_count']}",
        }
        writer.writerow(summary)

    payload = dict(manifest if manifest is not None else result.get("manifest", {}))
    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload.setdefault("degraded", bool(result.get("degraded")))
    payload.setdefault("fallback_count", result.get("fallback_count"))
    payload.setdefault("empty_pool_count", result.get("empty_pool_count"))
    payload.setdefault("valid_pool_count", result.get("valid_pool_count"))
    payload.setdefault("reranker_coverage", result.get("reranker_coverage"))
    payload.setdefault("reranker_success_rate", result.get("reranker_success_rate"))
    payload.setdefault("failed_case_ids", result.get("failed_case_ids", []))
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "vector_cases": str(vector_path),
        "reranker_cases": str(reranker_path),
        "comparison": str(comparison_path),
        "manifest": str(manifest_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _gpu_peak_gib(device: str) -> float | None:
    if not device.startswith("cuda"):
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
    except Exception:
        return None


def _write_markdown(result: dict[str, Any], path: Path) -> None:
    vector, reranked, delta = (
        result["vector"], result["reranker"], result["delta"],
    )
    # A null success rate must read as "not measurable", never as 0 or 1.
    success_rate = result["reranker_success_rate"]
    success_rate_text = "null" if success_rate is None else success_rate
    rows = [
        ("Evidence Hit@1", "evidence_hit_at_1"),
        ("Evidence Hit@3", "evidence_hit_at_3"),
        ("Evidence Hit@5", "evidence_hit_at_5"),
        ("Evidence MRR", "evidence_mrr"),
        ("Document Hit@1", "document_hit_at_1"),
        ("Document Hit@3", "document_hit_at_3"),
        ("Document MRR", "document_mrr"),
    ]
    lines = [
        "# Local BGE Reranker A/B",
        "",
        f"- 候选池：Top{result['candidate_pool_size']} → 最终 Top{result['final_top_k']}（两组共用同一候选池）",
        f"- 样本：{result['case_count']}，reranker 成功：{result['reranker_success_count']}"
        f"（coverage={result['reranker_coverage']}，"
        f"success_rate={success_rate_text}，"
        f"有效候选池={result['valid_pool_count']}）",
        f"- 空候选池：{result['empty_pool_count']}，"
        f"fallback：{result['fallback_count']}，degraded：{result['degraded']}",
        "",
        "| Metric | Vector Top5 | Reranker Top5 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for label, key in rows:
        lines.append(f"| {label} | {vector[key]} | {reranked[key]} | {delta.get(key)} |")
    if result["degraded"]:
        lines.extend(
            [
                "",
                "> **DEGRADED**：本次运行存在 reranker 回退，"
                "不得作为 reranker 提升结论。失败用例："
                + ", ".join(result["failed_case_ids"]),
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _resolve_embedding_identity(
    *,
    embedder_model: str | None,
    embedder_dimension: int | None,
    cli_model: str,
    cli_dimension: int,
) -> tuple[bool, dict[str, Any]]:
    """The CLI, the preflight and the live embedder must agree on (model, dim).

    The cache key is ``sha256(model, dimension, text)``. Any disagreement turns
    every lookup into a silent miss, so it is treated as a hard failure instead
    of being "resolved" in favour of one side.
    """

    detail = {
        "cli_model": cli_model,
        "cli_dimension": cli_dimension,
        "embedder_model": embedder_model,
        "embedder_dimension": embedder_dimension,
    }
    consistent = (
        embedder_model == cli_model
        and embedder_dimension == cli_dimension
    )
    return consistent, detail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local BGE reranker A/B")
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--index-dir", "--index-path", dest="index_dir",
        default="data/rag/index/embedding_v4_core39_faiss",
    )
    parser.add_argument(
        "--dataset", "--benchmark-path", dest="dataset",
        default="evaluation/datasets/chunking_core39_cases.jsonl",
    )
    parser.add_argument("--embedding-base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--embedding-model", default="text-embedding-v4")
    parser.add_argument("--embedding-dimension", type=int, default=1024)
    parser.add_argument("--embedding-api-key-env", default="SEMANTIC_CHUNK_API_KEY")
    parser.add_argument(
        "--embedding-cache", default="evaluation/cache/text_embedding_v4_core39.sqlite3",
    )
    parser.add_argument("--chunking-config", default="config/semantic_chunking.json")
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="never create, write or extend the embedding cache and never call the API",
    )
    parser.add_argument("--reranker-model-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reranker-batch-size", type=int, default=8)
    parser.add_argument("--candidate-pool", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output-dir", default="evaluation/results/reranker_ab")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.project_root).resolve()
    index_path = root / args.index_dir
    dataset_path = root / args.dataset

    cases = load_benchmark_cases(dataset_path) if dataset_path.is_file() else []
    report = run_preflight(
        project_root=root,
        index_path=index_path,
        dataset_path=dataset_path,
        reranker_model_path=args.reranker_model_path,
        device=args.device,
        embedding_api_key_env=args.embedding_api_key_env,
        cache_only=args.cache_only,
        embedding_cache_path=args.embedding_cache,
        embedding_model=args.embedding_model,
        embedding_dimension=args.embedding_dimension,
        chunking_config_path=args.chunking_config,
        cache_check_texts=[case.query for case in cases],
        cache_scope="benchmark_queries",
    )
    print(format_report(report))

    if args.preflight_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if not report["vector_ready"]:
        print("ABORT: vector baseline is not runnable. No results written.", file=sys.stderr)
        return 2
    if not report["reranker_ready"]:
        print(
            "ABORT: reranker group is not runnable (missing asset or dependency). "
            "Nothing was downloaded; no results written.",
            file=sys.stderr,
        )
        return 2

    vector = create_openai_compatible_retriever(
        index_path,
        base_url=args.embedding_base_url,
        model=args.embedding_model,
        api_key_env=args.embedding_api_key_env,
        cache_path=root / args.embedding_cache,
        dimensions=args.embedding_dimension,
        batch_size=10,
        timeout_seconds=60,
        max_retries=1,
        cache_only=args.cache_only,
    )
    consistent, identity = _resolve_embedding_identity(
        embedder_model=getattr(vector.embedder, "model_name", None),
        embedder_dimension=getattr(vector.embedder, "dimension", None),
        cli_model=args.embedding_model,
        cli_dimension=args.embedding_dimension,
    )
    if not consistent:
        print(
            "ABORT: the live embedder does not match the CLI embedding identity "
            f"({json.dumps(identity, ensure_ascii=False)}). No results written.",
            file=sys.stderr,
        )
        return 4
    reranker = LocalCrossEncoderReranker(
        str(Path(args.reranker_model_path).resolve()),
        device=args.device,
        batch_size=args.reranker_batch_size,
    )
    retriever = Retriever(
        vector.embedder,
        vector.vector_store,
        reranker=reranker,
        reranker_candidate_k=args.candidate_pool,
    )
    if args.device.startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    # Defence in depth: the formal CLI may only ever run the real CrossEncoder.
    # Fake rerankers belong to tests, which write to tmp directories only. There
    # is deliberately no command-line switch that relaxes this.
    if not isinstance(reranker, LocalCrossEncoderReranker):
        print(
            "ABORT: the formal CLI only runs a real LocalCrossEncoderReranker; "
            "refusing to write results.",
            file=sys.stderr,
        )
        return 3

    result = run_ab_experiment(
        retriever,
        cases,
        candidate_pool_size=args.candidate_pool,
        final_top_k=args.top_k,
    )
    manifest = build_manifest(
        result,
        dataset_path=dataset_path,
        index_path=index_path,
        reranker_model_path=args.reranker_model_path,
        reranker_model_name=reranker.model_name,
        embedding_model=vector.embedder.model_name,
        config={
            "candidate_pool_size": args.candidate_pool,
            "final_top_k": args.top_k,
            "device": args.device,
            "reranker_batch_size": args.reranker_batch_size,
            "embedding_model": args.embedding_model,
            "embedding_dimension": getattr(vector.embedder, "dimension", None),
            "cache_only": args.cache_only,
            "embedding_cache": args.embedding_cache,
        },
        index_info=report.get("index"),
        runner_kind="cache-only" if args.cache_only else "live",
    )
    written = write_experiment_outputs(result, root / args.output_dir, manifest=manifest)
    markdown_path = root / args.output_dir / "comparison.md"
    _write_markdown(result, markdown_path)
    written["markdown"] = str(markdown_path)

    print(json.dumps({
        "written": written,
        "candidate_pool_size": result["candidate_pool_size"],
        "final_top_k": result["final_top_k"],
        "case_count": result["case_count"],
        "empty_pool_count": result["empty_pool_count"],
        "reranker_success_count": result["reranker_success_count"],
        "reranker_coverage": result["reranker_coverage"],
        "reranker_success_rate": result["reranker_success_rate"],
        "fallback_count": result["fallback_count"],
        "degraded": result["degraded"],
        "delta": result["delta"],
        "rank_movement": result["rank_movement"],
        "gpu_peak_allocated_gib": _gpu_peak_gib(args.device),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
