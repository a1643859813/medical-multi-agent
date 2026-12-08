"""本地 RAG 完整性验证：索引、缓存、formal88 基线、检索/重排链路。

职责（只读、零 API、零写入、零重建）：
1. 校验 FAISS 三件套（manifest / chunks / index）彼此一致，且与已知
   验收锚点（index_count=2605, dim=1024, model=text-embedding-v4）一致。
2. 校验 Embedding 缓存为 legacy-journal、只读可读，并证明 88 条 benchmark
   query 向量全部命中缓存（cache-only 严格只读，零 API 调用）。
3. 复现 formal88 历史基线：逐条重算 document/evidence rank，8 项指标
   与历史 ``chunking_core39_embedding_v4_formal88.json`` 逐项 delta 必须为 0。
4. 用项目自身的 ``Retriever`` 走一遍真实链路（Embedding(cache-only) →
   FAISS → Top-20 候选 → Reranker 重排 → Top-5 输出），并如实报告
   Reranker 是否真实执行。当 BGE 权重或 sentence-transformers 缺失时，
   只报告 vector-only 结果并明确标注 ``reranker_applied=false``，绝不
   用 Mock/占位结果冒充真实重排。

与 ``evaluation/reranker_ab.py`` 的分工：那个脚本是「正式 A/B 实验」入口，
强制要求真实 CrossEncoder 才写结果；本脚本是「本地资产与链路」只读体检，
用于在不动实验室、不跑实验的前提下证明本地可复现、链路已接通。

运行：
    python -m evaluation.local_rag_verify
    python -m evaluation.local_rag_verify --index-dir tmp/lab_index
    python -m evaluation.local_rag_verify --skip-reranker   # 仅向量链路

退出码：0=全部通过；1=索引/缓存/基线任一失败；2=reranker 缺失（向量链路
通过但真实重排不可运行，非致命但需如实上报）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from pathlib import Path

import faiss
import numpy as np

from evaluation.chunking_benchmark import (
    ChunkingBenchmarkCase,
    load_benchmark_cases,
    normalize_evidence_text,
)
from rag.api_embeddings import (
    cache_key_for,
    inspect_cache,
    verify_cache_ready,
)
from rag.schemas import DocumentChunk
from rag.vector_store import FaissVectorStore

ROOT = Path(__file__).resolve().parents[1]

# 验收锚点（来自实验室正式产物，硬编码为只读校验目标，不允许静默漂移）
EXPECTED_INDEX_COUNT = 2605
EXPECTED_DIMENSION = 1024
EXPECTED_MODEL = "text-embedding-v4"
EXPECTED_INDEX_VERSION = "rag-index-v1"
EXPECTED_BACKEND = "openai-compatible"
EXPECTED_QUERY_COVERAGE = 88

DEFAULT_INDEX_DIR = ROOT / "tmp" / "lab_index"
DEFAULT_CACHE_DB = ROOT / "evaluation" / "cache" / "text_embedding_v4_core39.sqlite3"
DEFAULT_CASES = ROOT / "evaluation" / "datasets" / "chunking_core39_cases.jsonl"
DEFAULT_HISTORY = ROOT / "evaluation" / "results" / "chunking_core39_embedding_v4_formal88.json"

TOP_K = 5
CANDIDATE_POOL = 20


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_index(index_dir: Path) -> dict:
    """校验三件套一致性 + 验收锚点，返回事实字典，失败抛 ValueError。"""
    for name in ("manifest.json", "chunks.jsonl", "index.faiss"):
        if not (index_dir / name).is_file():
            raise ValueError(f"missing index file: {name}")

    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))

    # 验收锚点
    if manifest.get("index_version") != EXPECTED_INDEX_VERSION:
        raise ValueError(f"index_version mismatch: {manifest.get('index_version')}")
    if manifest.get("embedding_backend") != EXPECTED_BACKEND:
        raise ValueError(f"embedding_backend mismatch: {manifest.get('embedding_backend')}")
    if manifest.get("embedding_model") != EXPECTED_MODEL:
        raise ValueError(f"embedding_model mismatch: {manifest.get('embedding_model')}")
    if manifest.get("embedding_dimension") != EXPECTED_DIMENSION:
        raise ValueError(f"embedding_dimension mismatch: {manifest.get('embedding_dimension')}")
    if manifest.get("chunk_count") != EXPECTED_INDEX_COUNT:
        raise ValueError(f"chunk_count mismatch: {manifest.get('chunk_count')}")

    # chunks 行数
    chunk_lines = sum(
        1 for _ in (index_dir / "chunks.jsonl").open(encoding="utf-8")
    )
    if chunk_lines != EXPECTED_INDEX_COUNT:
        raise ValueError(f"chunks.jsonl line count {chunk_lines} != {EXPECTED_INDEX_COUNT}")

    # 权威加载（项目自身代码，中文路径已由 _faiss_openable_target 兼容）
    store = FaissVectorStore.load(index_dir)
    index = store._index
    if store.count != EXPECTED_INDEX_COUNT:
        raise ValueError(f"store.count {store.count} != {EXPECTED_INDEX_COUNT}")
    if store.dimension != EXPECTED_DIMENSION:
        raise ValueError(f"store.dimension {store.dimension} != {EXPECTED_DIMENSION}")
    if int(index.ntotal) != EXPECTED_INDEX_COUNT:
        raise ValueError(f"faiss ntotal {index.ntotal} != {EXPECTED_INDEX_COUNT}")
    if int(index.d) != EXPECTED_DIMENSION:
        raise ValueError(f"faiss d {index.d} != {EXPECTED_DIMENSION}")

    return {
        "backend": store.backend_name,
        "count": store.count,
        "dimension": store.dimension,
        "index_type": type(index).__name__,
        "is_trained": bool(index.is_trained),
        "chunk_lines": chunk_lines,
        "manifest": manifest,
        "sha256": {
            "manifest.json": _sha256(index_dir / "manifest.json"),
            "chunks.jsonl": _sha256(index_dir / "chunks.jsonl"),
            "index.faiss": _sha256(index_dir / "index.faiss"),
        },
        "store": store,
    }


def check_cache(cases: list[ChunkingBenchmarkCase], cache_db: Path) -> dict:
    """校验缓存 legacy-journal + 88/88 覆盖率，零写入、零 API。"""
    info = verify_cache_ready(cache_db)
    if info.get("journal_mode") != "delete":
        raise ValueError(f"cache journal_mode {info.get('journal_mode')} != delete")

    queries = [case.query for case in cases]
    inspection = inspect_cache(
        queries,
        cache_db,
        EXPECTED_MODEL,
        EXPECTED_DIMENSION,
        scope="benchmark_queries",
    )
    if not inspection.ok:
        raise ValueError(
            f"cache coverage incomplete: missing={inspection.missing_count} "
            f"invalid={inspection.invalid_count} duplicate={inspection.duplicate_count}"
        )
    return {
        "journal_mode": info.get("journal_mode"),
        "table_present": info.get("table_present"),
        "size_bytes": info.get("size_bytes"),
        "coverage": inspection.to_dict(),
    }


def _first_rank(hits: list[DocumentChunk], pred) -> int | None:
    for rank, chunk in enumerate(hits, 1):
        if pred(chunk):
            return rank
    return None


def _evidence_match(chunk: DocumentChunk, case: ChunkingBenchmarkCase) -> bool:
    if chunk.doc_id != case.expected_doc_id:
        return False
    text = normalize_evidence_text(chunk.text)
    return all(normalize_evidence_text(term) in text for term in case.evidence_terms)


def _hit_rate(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def _mrr(ranks: list[int | None]) -> float:
    return sum(1.0 / r if r else 0.0 for r in ranks) / len(ranks)


def reproduce_formal88(store, cases: list[ChunkingBenchmarkCase], cache_db: Path) -> dict:
    """用缓存向量做 IP 检索，逐条比对历史 formal88 基线，delta 必须全 0。"""
    history = json.loads(DEFAULT_HISTORY.read_text(encoding="utf-8"))
    hist_cases = {c["case_id"]: c for c in history["systems"]["semantic"]["cases"]}
    hist_metrics = history["systems"]["semantic"]

    # 从缓存读 88 条 query 向量（零 API）
    con = sqlite3.connect(cache_db)
    cur = con.cursor()
    vectors: list[np.ndarray] = []
    for case in cases:
        key = cache_key_for(case.query, EXPECTED_MODEL, EXPECTED_DIMENSION)
        row = cur.execute(
            "SELECT vector_json FROM embeddings WHERE cache_key=?", (key,)
        ).fetchone()
        if row is None:
            con.close()
            raise ValueError(f"query vector missing from cache: {case.case_id}")
        vectors.append(np.asarray(json.loads(row[0]), dtype="float32"))
    con.close()
    matrix = np.stack(vectors)
    faiss.normalize_L2(matrix)

    index = store._index
    chunks = store._chunks
    scores, indices = index.search(matrix, TOP_K)

    doc_ranks: list[int | None] = []
    ev_ranks: list[int | None] = []
    chunk_match = 0
    mismatched: list[str] = []
    for k, case in enumerate(cases):
        top_ids = [int(i) for i in indices[k] if int(i) >= 0]
        hits = [chunks[i] for i in top_ids]
        chunk_ids = [c.chunk_id for c in hits]
        doc_ranks.append(_first_rank(hits, lambda c: c.doc_id == case.expected_doc_id))
        ev_ranks.append(_first_rank(hits, lambda c: _evidence_match(c, case)))
        hist_ids = hist_cases[case.case_id]["retrieved_chunk_ids"][:TOP_K]
        if chunk_ids == hist_ids:
            chunk_match += 1
        else:
            mismatched.append(case.case_id)

    current = {
        "document_hit_at_1": _hit_rate(doc_ranks, 1),
        "document_hit_at_3": _hit_rate(doc_ranks, 3),
        "document_hit_at_5": _hit_rate(doc_ranks, 5),
        "document_mrr": _mrr(doc_ranks),
        "evidence_hit_at_1": _hit_rate(ev_ranks, 1),
        "evidence_hit_at_3": _hit_rate(ev_ranks, 3),
        "evidence_hit_at_5": _hit_rate(ev_ranks, 5),
        "evidence_mrr": _mrr(ev_ranks),
    }
    deltas = {
        key: round(float(current[key]) - float(hist_metrics[key]), 9)
        for key in current
    }
    return {
        "chunk_list_match": f"{chunk_match}/{len(cases)}",
        "mismatched_cases": mismatched,
        "current": current,
        "historical": {k: hist_metrics[k] for k in current},
        "delta": deltas,
        "all_delta_zero": all(d == 0 for d in deltas.values()),
    }


def check_reranker_available() -> tuple[bool, str]:
    """判断真实 BGE Reranker 是否可本地运行，返回 (可用, 原因)。"""
    import importlib.util
    if importlib.util.find_spec("sentence_transformers") is None:
        return False, "sentence_transformers not installed"
    return True, "ok"


def verify_retrieval_chain(index_dir, cases, cache_db, *, reranker_model_path=None):
    """用 Retriever 走真实链路，验证 Top-20→重排→Top-5，如实标注 reranker。"""
    from rag.runtime import create_openai_compatible_retriever
    from rag.reranker import LocalCrossEncoderReranker

    reranker = None
    if reranker_model_path is not None:
        try:
            reranker = LocalCrossEncoderReranker(str(Path(reranker_model_path).resolve()))
        except Exception as exc:  # noqa: BLE001 - 如实报告，不冒充
            reranker = None

    retriever = create_openai_compatible_retriever(
        index_dir,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model=EXPECTED_MODEL,
        api_key_env="SEMANTIC_CHUNK_API_KEY",
        cache_path=cache_db,
        dimensions=EXPECTED_DIMENSION,
        batch_size=10,
        timeout_seconds=60,
        max_retries=1,
        cache_only=True,
        reranker=reranker,
        reranker_candidate_k=CANDIDATE_POOL,
    )

    # 抽样验证 3 条 query 的链路：候选池大小、重排前后 top-k、reranker 状态
    sample = [cases[0], cases[len(cases) // 2], cases[-1]]
    chain_results = []
    for case in sample:
        result = retriever.retrieve_with_status(case.query, top_k=TOP_K)
        chain_results.append({
            "case_id": case.case_id,
            "top_k_hits": len(result.chunks),
            "reranker_applied": result.reranker_applied,
            "fallback_code": result.fallback_code,
        })
    return {
        "sample_chain": chain_results,
        "reranker_configured": reranker is not None,
        "embedder_api_calls": retriever.embedder.api_calls,
        "embedder_cache_hits": retriever.embedder.cache_hits,
        "embedder_cache_writes": retriever.embedder.cache_writes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地 RAG 完整性只读验证")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--cache-db", default=str(DEFAULT_CACHE_DB))
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--reranker-model-path", default=None)
    parser.add_argument("--skip-reranker", action="store_true")
    args = parser.parse_args(argv)

    index_dir = Path(args.index_dir)
    cache_db = Path(args.cache_db)
    cases_path = Path(args.cases)

    report: dict = {"ok": False, "checks": {}}
    exit_code = 0

    # 1) 索引
    try:
        index_info = check_index(index_dir)
        report["checks"]["index"] = {"status": "OK", **{
            k: v for k, v in index_info.items() if k != "store"
        }}
    except Exception as exc:  # noqa: BLE001
        report["checks"]["index"] = {"status": "FAIL", "error": type(exc).__name__}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1

    cases = load_benchmark_cases(cases_path)
    if len(cases) != EXPECTED_QUERY_COVERAGE:
        report["checks"]["cases"] = {"status": "FAIL", "error": f"{len(cases)} cases"}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1

    # 2) 缓存
    try:
        cache_info = check_cache(cases, cache_db)
        report["checks"]["cache"] = {"status": "OK", **cache_info}
    except Exception as exc:  # noqa: BLE001
        report["checks"]["cache"] = {"status": "FAIL", "error": type(exc).__name__}
        exit_code = 1

    # 3) formal88 基线复现
    try:
        formal = reproduce_formal88(index_info["store"], cases, cache_db)
        report["checks"]["formal88"] = {"status": "OK", **formal}
        if not formal["all_delta_zero"]:
            exit_code = 1
    except Exception as exc:  # noqa: BLE001
        report["checks"]["formal88"] = {"status": "FAIL", "error": type(exc).__name__}
        exit_code = 1

    # 4) 检索/重排链路
    if not args.skip_reranker:
        try:
            chain = verify_retrieval_chain(
                index_dir, cases, cache_db,
                reranker_model_path=args.reranker_model_path,
            )
            chain["status"] = "OK"
            report["checks"]["retrieval_chain"] = chain
            if not chain["reranker_configured"]:
                # vector 链路通过但真实 reranker 不可运行：非致命，单独退出码 2
                if exit_code == 0:
                    exit_code = 2
        except Exception as exc:  # noqa: BLE001
            report["checks"]["retrieval_chain"] = {
                "status": "FAIL", "error": type(exc).__name__
            }
            exit_code = 1

    report["ok"] = exit_code == 0
    report["exit_code"] = exit_code
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
