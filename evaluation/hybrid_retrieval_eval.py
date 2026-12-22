"""Dual-mode Hybrid RAG Evaluation (Dense vs BM25 vs Hybrid RRF vs Optional Reranker).

Supports two strictly separated reporting modes:
1. ``offline`` (default): Self-contained medical corpus + independent Dev/Test
   splits (zero network, deterministic, CI-reproducible).
2. ``external`` (``--index-dir``): Loads an external persisted FAISS index
   (e.g., core39 2,605-chunk index) and builds BM25 directly from its
   ``chunks.jsonl``. External results are written to a separate report file and
   never mixed with offline benchmark numbers.

Retrieval metrics and answer/refusal-gate metrics are reported in separate
sections. Never tune thresholds on the locked Test split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from project_paths import PROJECT_ROOT, resolve_project_path
from rag.bm25_store import BM25Store
from rag.medical_tokenizer import tokenize_medical
from rag.retriever import Retriever
from rag.schemas import DocumentChunk, SearchHit
from rag.vector_store import FaissVectorStore, InMemoryVectorStore


DEFAULT_CORPUS_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "hybrid_retrieval_corpus.jsonl"
DEFAULT_DEV_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "hybrid_retrieval_dev.jsonl"
DEFAULT_TEST_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "hybrid_retrieval_test.jsonl"
DEFAULT_PARAPHRASE_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "hybrid_retrieval_paraphrase_test.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results" / "agent_upgrade_v1"


# Coarse clinical topic groups used by the offline dense embedder to simulate
# semantic-vector clustering (high document/topic recall, diluted exact-acronym
# precision — faithfully mirroring real Dense retrieval behavior on core39).
_SEMANTIC_TOPIC_GROUPS: tuple[tuple[str, ...], ...] = (
    ("高血压", "血压", "降压", "收缩压", "舒张压", "诊室", "氨氯地平", "妊娠期", "心脑血管"),
    ("血脂", "胆固醇", "他汀", "动脉粥样", "心血管", "危险分层", "依折麦布", "降脂"),
    ("糖尿病", "血糖", "降糖", "二甲双胍", "糖化", "胰岛", "微血管", "代谢"),
    ("糖尿病足", "足部", "溃疡", "坏疽", "截肢", "神经病变", "骨髓炎", "下肢"),
    ("流感", "病毒", "呼吸道", "抗病毒", "奥司他韦", "高危人群", "肺炎", "发热"),
    ("乙型肝炎", "乙肝", "肝硬化", "肝炎", "抗病毒", "替诺福韦", "恩替卡韦", "病毒复制"),
    ("肝损伤", "肝脏", "肝酶", "停药", "胆红素", "因果", "保健品", "中药"),
    ("肾脏病", "肾功能", "慢肾病", "蛋白尿", "食盐", "低蛋白", "膳食", "营养"),
    ("脑卒中", "中风", "缺血性", "二级预防", "阿司匹林", "氯吡格雷", "康复", "吞咽"),
    ("哮喘", "气道", "吸入", "抗炎", "肺功能", "布地奈德", "沙丁胺醇"),
    ("痛风", "高尿酸", "尿酸", "嘌呤", "关节", "别嘌醇", "秋水仙碱"),
    ("支原体", "儿童", "大环内酯", "阿奇霉素", "多西环素", "抗感染"),
    ("骨质疏松", "骨密度", "元素钙", "维生素", "破骨细胞", "抗阻", "负重"),
)

# Dev-calibrated refusal gate V1 (legacy — preserved intact for side-by-side comparison).
# Note: V1 allows raw unnormalized BM25 >= 10.0 to pass hybrid gate, which drifts
# upward with log(N) when moving from 36 chunks to 2,605-chunk core39.
DEV_CALIBRATED_GATE: dict[str, dict[str, float]] = {
    "dense": {"min_score": 0.52, "min_overlap_tokens": 2},
    "bm25": {"min_score": 10.0, "min_overlap_tokens": 2},
    "hybrid": {"min_dense_score": 0.52, "min_bm25_score": 10.0, "min_overlap_tokens": 2},
}

# Dev-calibrated refusal gate V2 (scale-invariant, calibrated STRICTLY on Dev).
# - Dense / Hybrid: gates on scale-invariant Dense cosine similarity ([-1, 1]) +
#   lexical overlap / query-token coverage; raw BM25 score can NEVER bypass a
#   failing semantic floor, and high-confidence semantic hits (>= 0.58) relax
#   exact lexical overlap so colloquial queries are not falsely refused.
# - BM25-only: gates on corpus-size-invariant query_token_coverage in [0, 1]
#   rather than raw log(N)-dependent BM25 scores.
# - Reranker (when active): gates on scale-invariant cross-encoder score floor.
DEV_CALIBRATED_GATE_V2: dict[str, float] = {
    "dense_hard_floor": 0.52,
    "dense_high_floor": 0.58,
    "dense_semantic_pass_floor": 0.62,
    "min_overlap_borderline": 2,
    "min_query_coverage": 0.12,
    "rerank_floor": 0.0,
}


class OfflineSemanticHashingEmbedder:
    """Deterministic offline dense embedder for CI-reproducible RAG A/B tests.

    Combines coarse clinical topic dimensions (capturing semantic paraphrases)
    with hashed character bigrams (capturing broad text similarity), intentionally
    omitting exact acronym/unit boosting so Dense vs BM25 trade-offs stay realistic.
    """

    model_name = "offline-semantic-hashing-v1"

    def __init__(self, hash_dim: int = 192) -> None:
        self._hash_dim = hash_dim
        self.dimension = len(_SEMANTIC_TOPIC_GROUPS) + hash_dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        lower = text.lower()
        # 1. Semantic topic subspace (high weight -> strong document-level recall)
        for idx, keywords in enumerate(_SEMANTIC_TOPIC_GROUPS):
            hits = sum(1 for kw in keywords if kw in lower)
            if hits:
                vec[idx] = 2.2 * math.log1p(hits)
        # 2. Hashed Chinese character bigrams (moderate weight)
        cjk_chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
        for i in range(len(cjk_chars) - 1):
            bg = cjk_chars[i] + cjk_chars[i + 1]
            h = int(hashlib.md5(bg.encode("utf-8")).hexdigest()[:8], 16)
            bucket = len(_SEMANTIC_TOPIC_GROUPS) + (h % self._hash_dim)
            vec[bucket] += 0.45
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1e-6
            return vec
        return [x / norm for x in vec]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return round(ordered[lo], 3)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 3)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _chunk_matches_case(chunk: DocumentChunk, case: dict[str, Any]) -> bool:
    expected_chunks = case.get("expected_chunk_ids")
    if expected_chunks:
        return chunk.chunk_id in expected_chunks
    # Fallback for external datasets like chunking_core39_cases.jsonl
    exp_doc = case.get("expected_doc_id")
    if exp_doc and chunk.doc_id != exp_doc:
        return False
    terms = case.get("evidence_terms") or []
    if not terms:
        return bool(exp_doc and chunk.doc_id == exp_doc)
    text_lower = f"{chunk.title} {chunk.text}".lower()
    return all(str(t).lower() in text_lower for t in terms)


def _should_refuse_v1(
    query: str,
    hits: list[SearchHit],
    mode: str,
    provenance: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Legacy refusal gate V1 (preserved for side-by-side comparison)."""
    if not hits:
        return True
    gate = DEV_CALIBRATED_GATE.get(mode, DEV_CALIBRATED_GATE["hybrid"])
    top = hits[0]
    if mode == "hybrid":
        prov = (provenance or {}).get(top.chunk.chunk_id, {})
        d_score = float(prov.get("dense_score") or 0.0)
        b_score = float(prov.get("bm25_score") or 0.0)
        if d_score < gate["min_dense_score"] and b_score < gate["min_bm25_score"]:
            return True
    elif top.score < gate["min_score"]:
        return True
    q_tokens = set(tokenize_medical(query))
    c_tokens = set(tokenize_medical(f"{top.chunk.title} {top.chunk.text}"))
    overlap = len(q_tokens & c_tokens)
    return overlap < int(gate["min_overlap_tokens"])


def _should_refuse_v2(
    query: str,
    hits: list[SearchHit],
    mode: str,
    provenance: dict[str, dict[str, Any]] | None = None,
    *,
    reranker_applied: bool = False,
) -> bool:
    """Scale-invariant refusal gate V2 (Dense/Reranker floor + query-token coverage)."""
    if not hits:
        return True
    cfg = DEV_CALIBRATED_GATE_V2
    top = hits[0]

    if reranker_applied:
        return top.score < cfg["rerank_floor"]

    q_tokens = set(tokenize_medical(query))
    c_tokens = set(tokenize_medical(f"{top.chunk.title} {top.chunk.text}"))
    overlap = len(q_tokens & c_tokens)
    q_cov = (overlap / len(q_tokens)) if q_tokens else 0.0

    if mode == "bm25":
        return overlap < int(cfg["min_overlap_borderline"]) or q_cov < cfg["min_query_coverage"]

    # Dense or Hybrid: anchor on scale-invariant Dense cosine similarity (top-3 max)
    dense_candidates: list[float] = []
    for h in hits[:3]:
        prov = (provenance or {}).get(h.chunk.chunk_id, {})
        ds = prov.get("dense_score")
        if ds is not None:
            dense_candidates.append(float(ds))
    if not dense_candidates and mode == "dense":
        dense_candidates.append(float(top.score))
    max_dense = max(dense_candidates, default=0.0)

    if max_dense < cfg["dense_hard_floor"]:
        return True
    if max_dense >= cfg["dense_semantic_pass_floor"]:
        return False
    if max_dense >= cfg["dense_high_floor"]:
        return overlap < 1
    return overlap < int(cfg["min_overlap_borderline"]) or q_cov < cfg["min_query_coverage"]


def _should_refuse(
    query: str,
    hits: list[SearchHit],
    mode: str,
    provenance: dict[str, dict[str, Any]] | None = None,
    *,
    gate_version: str = "v1",
    reranker_applied: bool = False,
) -> bool:
    if gate_version == "v2":
        return _should_refuse_v2(
            query, hits, mode, provenance, reranker_applied=reranker_applied
        )
    return _should_refuse_v1(query, hits, mode, provenance)


def evaluate_retriever_mode(
    retriever: Retriever,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    top_k: int = 5,
    gate_version: str = "v1",
) -> dict[str, Any]:
    """Evaluate one retrieval mode, separating retrieval metrics & refusal gate metrics."""
    answerable_cases = [c for c in cases if c.get("answerable", True)]
    unanswerable_cases = [c for c in cases if not c.get("answerable", True)]

    chunk_hit_at_1 = 0
    recalls_at_5: list[float] = []
    mrrs_at_3: list[float] = []
    full_coverage_hits = 0
    latencies_ms: list[float] = []

    unanswerable_refused = 0
    answerable_false_refused = 0
    unanswerable_refused_v2 = 0
    answerable_false_refused_v2 = 0
    failure_cases: list[dict[str, Any]] = []
    failure_cases_v2: list[dict[str, Any]] = []

    active_gate = "v2" if gate_version == "v2" else "v1"

    for case in cases:
        query = str(case["query"])
        is_answerable = bool(case.get("answerable", True))

        t0 = perf_counter()
        res = retriever.retrieve_with_status(query, top_k=top_k, retrieval_mode=mode)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        hits = res.chunks
        refused = _should_refuse(
            query,
            hits,
            mode,
            res.provenance,
            gate_version=active_gate,
            reranker_applied=res.reranker_applied,
        )
        refused_v2 = (
            _should_refuse(
                query,
                hits,
                mode,
                res.provenance,
                gate_version="v2",
                reranker_applied=res.reranker_applied,
            )
            if gate_version == "both"
            else refused
        )

        if not is_answerable:
            if refused:
                unanswerable_refused += 1
            else:
                failure_cases.append(
                    {
                        "case_id": case["case_id"],
                        "failure_type": "unanswerable_not_refused",
                        "query": query,
                        "top_chunk_id": hits[0].chunk.chunk_id if hits else None,
                        "top_score": round(hits[0].score, 4) if hits else None,
                    }
                )
            if gate_version == "both":
                if refused_v2:
                    unanswerable_refused_v2 += 1
                else:
                    failure_cases_v2.append(
                        {
                            "case_id": case["case_id"],
                            "failure_type": "unanswerable_not_refused",
                            "query": query,
                            "top_chunk_id": hits[0].chunk.chunk_id if hits else None,
                            "top_score": round(hits[0].score, 4) if hits else None,
                        }
                    )
            continue

        # Answerable case: refusal gate metric
        if refused:
            answerable_false_refused += 1
            failure_cases.append(
                {
                    "case_id": case["case_id"],
                    "failure_type": "answerable_false_refusal",
                    "query": query,
                    "top_chunk_id": hits[0].chunk.chunk_id if hits else None,
                    "top_score": round(hits[0].score, 4) if hits else None,
                }
            )
        if gate_version == "both" and refused_v2:
            answerable_false_refused_v2 += 1
            failure_cases_v2.append(
                {
                    "case_id": case["case_id"],
                    "failure_type": "answerable_false_refusal",
                    "query": query,
                    "top_chunk_id": hits[0].chunk.chunk_id if hits else None,
                    "top_score": round(hits[0].score, 4) if hits else None,
                }
            )

        # Retrieval ranking metrics (strictly independent of refusal gate)
        expected_chunks = list(case.get("expected_chunk_ids") or [])
        matched_ranks = [
            idx
            for idx, h in enumerate(hits[:top_k], 1)
            if _chunk_matches_case(h.chunk, case)
        ]

        hit1 = bool(hits and _chunk_matches_case(hits[0].chunk, case))
        if hit1:
            chunk_hit_at_1 += 1

        if expected_chunks:
            retrieved_ids = {h.chunk.chunk_id for h in hits[:top_k]}
            found_count = len(set(expected_chunks) & retrieved_ids)
            rec = found_count / len(set(expected_chunks))
            full_cov = found_count == len(set(expected_chunks))
        else:
            rec = 1.0 if matched_ranks else 0.0
            full_cov = bool(matched_ranks)

        recalls_at_5.append(rec)
        if full_cov:
            full_coverage_hits += 1

        first_rank_3 = next((r for r in matched_ranks if r <= 3), None)
        mrrs_at_3.append(1.0 / first_rank_3 if first_rank_3 is not None else 0.0)

        if not hit1 or not full_cov:
            failure_cases.append(
                {
                    "case_id": case["case_id"],
                    "failure_type": "chunk_miss_top1" if full_cov else "incomplete_evidence_top5",
                    "query": query,
                    "expected_chunk_ids": expected_chunks or [case.get("expected_doc_id")],
                    "retrieved_chunk_ids": [h.chunk.chunk_id for h in hits[:top_k]],
                    "provenance": {
                        cid: res.provenance.get(cid, {}).get("source")
                        for cid in [h.chunk.chunk_id for h in hits[:3]]
                    },
                }
            )

    n_ans = len(answerable_cases)
    n_unans = len(unanswerable_cases)

    out = {
        "mode": mode,
        "gate_version": gate_version,
        "status": "completed",
        "denominators": {
            "total_cases": len(cases),
            "answerable_cases": n_ans,
            "unanswerable_cases": n_unans,
        },
        "retrieval_metrics": {
            "chunk_hit_at_1": round(chunk_hit_at_1 / n_ans, 4) if n_ans else None,
            "chunk_hit_at_1_count": f"{chunk_hit_at_1}/{n_ans}",
            "recall_at_5": round(mean(recalls_at_5), 4) if recalls_at_5 else None,
            "mrr_at_3": round(mean(mrrs_at_3), 4) if mrrs_at_3 else None,
            "full_evidence_coverage": round(full_coverage_hits / n_ans, 4) if n_ans else None,
            "full_evidence_coverage_count": f"{full_coverage_hits}/{n_ans}",
            "latency_p50_ms": _percentile(latencies_ms, 50),
            "latency_p95_ms": _percentile(latencies_ms, 95),
        },
        "answer_refusal_gate_metrics": {
            "unanswerable_refusal_rate": (
                round(unanswerable_refused / n_unans, 4) if n_unans else None
            ),
            "unanswerable_refusal_count": f"{unanswerable_refused}/{n_unans}",
            "answerable_false_refusal_rate": (
                round(answerable_false_refused / n_ans, 4) if n_ans else None
            ),
            "answerable_false_refusal_count": f"{answerable_false_refused}/{n_ans}",
        },
        "failure_count": len(failure_cases),
        "failure_cases": failure_cases,
    }
    if gate_version == "both":
        out["answer_refusal_gate_v2_metrics"] = {
            "unanswerable_refusal_rate": (
                round(unanswerable_refused_v2 / n_unans, 4) if n_unans else None
            ),
            "unanswerable_refusal_count": f"{unanswerable_refused_v2}/{n_unans}",
            "answerable_false_refusal_rate": (
                round(answerable_false_refused_v2 / n_ans, 4) if n_ans else None
            ),
            "answerable_false_refusal_count": f"{answerable_false_refused_v2}/{n_ans}",
            "gate_v2_failure_count": len(failure_cases_v2),
            "gate_v2_failure_cases": failure_cases_v2,
        }
    return out


def _build_offline_retriever(
    corpus_path: Path,
    *,
    rrf_k: int = 60,
    reranker: Any = None,
) -> Retriever:
    raw = _load_jsonl(corpus_path)
    chunks = [DocumentChunk.from_dict(item) for item in raw]
    embedder = OfflineSemanticHashingEmbedder()
    vstore = InMemoryVectorStore()
    vstore.add(chunks, embedder.embed_documents([f"{c.title} {c.text}" for c in chunks]))
    bm25 = BM25Store.from_chunks(chunks)
    return Retriever(
        embedder,
        vstore,
        reranker=reranker,
        bm25_store=bm25,
        retrieval_mode="hybrid",
        rrf_k=rrf_k,
        candidate_pool_k=20,
    )


def _format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# Hybrid Retrieval Evaluation Report ({report['eval_mode']})",
        "",
        f"- **Dataset / Split**: `{report['dataset_label']}`",
        f"- **Corpus Chunks**: `{report['corpus_chunk_count']}`",
        f"- **RRF k**: `{report['rrf_k']}`",
        f"- **Command**: `{report['command']}`",
        "",
        "## 1. 检索层指标（Retrieval Layer — 与最终回答/拒答门控分离统计）",
        "",
        "| 实验组 | Chunk Hit@1 | Recall@5 | MRR@3 | 完整证据覆盖率 | 检索 P50 (ms) | 检索 P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group_name, res in report["groups"].items():
        if res.get("status") != "completed":
            lines.append(f"| {group_name} | skipped ({res.get('reason')}) | - | - | - | - | - |")
            continue
        rm = res["retrieval_metrics"]
        lines.append(
            f"| {group_name} | {rm['chunk_hit_at_1']:.1%} ({rm['chunk_hit_at_1_count']}) "
            f"| {rm['recall_at_5']:.4f} | {rm['mrr_at_3']:.4f} "
            f"| {rm['full_evidence_coverage']:.1%} ({rm['full_evidence_coverage_count']}) "
            f"| {rm['latency_p50_ms']:.3f} | {rm['latency_p95_ms']:.3f} |"
        )

    lines.extend([
        "",
        "## 2. 拒答门控层指标（Refusal Gate Layer — Dev 校准阈值，严禁在 Test 调参）",
        "",
        "| 实验组 | 无答案问题拒答率 | 有答案问题误拒率 | 失败案例数 |",
        "|---|---:|---:|---:|",
    ])
    for group_name, res in report["groups"].items():
        if res.get("status") != "completed":
            lines.append(f"| {group_name} | skipped | skipped | - |")
            continue
        gm = res["answer_refusal_gate_metrics"]
        unans = (
            f"{gm['unanswerable_refusal_rate']:.1%} ({gm['unanswerable_refusal_count']})"
            if gm["unanswerable_refusal_rate"] is not None
            else "N/A (0 unanswerable)"
        )
        ans_fp = (
            f"{gm['answerable_false_refusal_rate']:.1%} ({gm['answerable_false_refusal_count']})"
            if gm["answerable_false_refusal_rate"] is not None
            else "N/A"
        )
        lines.append(f"| {group_name} | {unans} | {ans_fp} | {res['failure_count']} |")

    has_v2 = any(
        isinstance(res, dict) and "answer_refusal_gate_v2_metrics" in res
        for res in report["groups"].values()
    )
    if has_v2:
        lines.extend([
            "",
            "## 2B. 尺度不变拒答门控 V2 对照（Dense/Reranker + 词面覆盖率，Dev 校准）",
            "",
            "| 实验组 | V1 无答案拒答率 → V2 无答案拒答率 | V1 有答案误拒率 → V2 有答案误拒率 | V2 门控失败数 |",
            "|---|---:|---:|---:|",
        ])
        for group_name, res in report["groups"].items():
            if res.get("status") != "completed" or "answer_refusal_gate_v2_metrics" not in res:
                continue
            g1 = res["answer_refusal_gate_metrics"]
            g2 = res["answer_refusal_gate_v2_metrics"]
            u1 = f"{g1['unanswerable_refusal_rate']:.1%} ({g1['unanswerable_refusal_count']})" if g1["unanswerable_refusal_rate"] is not None else "N/A"
            u2 = f"{g2['unanswerable_refusal_rate']:.1%} ({g2['unanswerable_refusal_count']})" if g2["unanswerable_refusal_rate"] is not None else "N/A"
            a1 = f"{g1['answerable_false_refusal_rate']:.1%} ({g1['answerable_false_refusal_count']})" if g1["answerable_false_refusal_rate"] is not None else "N/A"
            a2 = f"{g2['answerable_false_refusal_rate']:.1%} ({g2['answerable_false_refusal_count']})" if g2["answerable_false_refusal_rate"] is not None else "N/A"
            lines.append(f"| {group_name} | {u1} → **{u2}** | {a1} → **{a2}** | {g2['gate_v2_failure_count']} |")

    lines.extend(["", "## 3. 失败案例摘要（前 10 条）", ""])
    for group_name, res in report["groups"].items():
        if res.get("status") != "completed":
            continue
        lines.append(f"### {group_name}（共 {res['failure_count']} 条）")
        if not res["failure_cases"]:
            lines.append("- 无失败案例。")
        else:
            for fc in res["failure_cases"][:10]:
                lines.append(f"- `{fc['case_id']}` [{fc['failure_type']}]：{fc['query']}")
        lines.append("")
    return "\n".join(lines)


def run_offline_evaluation(
    *,
    split: str = "test",
    rrf_k: int = 60,
    top_k: int = 5,
    gate_version: str = "v1",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    split_map = {
        "dev": DEFAULT_DEV_PATH,
        "test": DEFAULT_TEST_PATH,
        "paraphrase": DEFAULT_PARAPHRASE_PATH,
    }
    cases_path = split_map[split]
    cases = _load_jsonl(cases_path)
    retriever = _build_offline_retriever(DEFAULT_CORPUS_PATH, rrf_k=rrf_k)
    corpus_count = retriever.bm25_store.count if retriever.bm25_store else 0

    groups: dict[str, Any] = {
        "A_dense_only": evaluate_retriever_mode(retriever, cases, mode="dense", top_k=top_k, gate_version=gate_version),
        "B_bm25_only": evaluate_retriever_mode(retriever, cases, mode="bm25", top_k=top_k, gate_version=gate_version),
        "C_hybrid_rrf": evaluate_retriever_mode(retriever, cases, mode="hybrid", top_k=top_k, gate_version=gate_version),
        "D_hybrid_reranker": {
            "mode": "hybrid+reranker",
            "status": "skipped",
            "reason": "no_local_reranker_configured",
        },
    }
    report = {
        "eval_mode": "offline_self_contained",
        "split": split,
        "gate_version": gate_version,
        "dataset_label": str(cases_path.relative_to(PROJECT_ROOT)),
        "corpus_chunk_count": corpus_count,
        "rrf_k": rrf_k,
        "top_k": top_k,
        "command": f"python -m evaluation.hybrid_retrieval_eval --mode offline --split {split} --rrf-k {rrf_k} --gate-version {gate_version}",
        "groups": groups,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if gate_version == "v1" else f"_gate_{gate_version}"
    json_path = output_dir / f"hybrid_retrieval_offline_{split}{suffix}.json"
    md_path = output_dir / f"hybrid_retrieval_offline_{split}{suffix}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_format_markdown_report(report), encoding="utf-8")
    return report


def run_external_evaluation(
    *,
    index_dir: Path,
    cases_path: Path,
    embedding_model_path: str | None = None,
    embedding_base_url: str | None = None,
    embedding_model: str | None = None,
    embedding_api_key_env: str = "EMBEDDING_API_KEY",
    embedding_cache_path: str | None = None,
    embedding_dimensions: int = 1024,
    cache_only: bool = True,
    rrf_k: int = 60,
    top_k: int = 5,
    gate_version: str = "v1",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run A/B/C(/D) on an external persisted FAISS index; reported separately."""
    from rag.runtime import create_openai_compatible_retriever, create_retriever

    resolved_index = resolve_project_path(index_dir)
    resolved_cases = resolve_project_path(cases_path)
    cases = _load_jsonl(resolved_cases)

    if embedding_model_path:
        retriever = create_retriever(
            resolved_index,
            embedding_model_path,
            retrieval_mode="hybrid",
            rrf_k=rrf_k,
        )
    elif embedding_base_url and embedding_model and embedding_cache_path:
        retriever = create_openai_compatible_retriever(
            resolved_index,
            base_url=embedding_base_url,
            model=embedding_model,
            api_key_env=embedding_api_key_env,
            cache_path=embedding_cache_path,
            dimensions=embedding_dimensions,
            cache_only=cache_only,
            retrieval_mode="hybrid",
            rrf_k=rrf_k,
        )
    else:
        # BM25-only evaluation on external index chunks when no embedder is given
        store = FaissVectorStore.load(resolved_index)
        bm25 = BM25Store.from_chunks(list(store._chunks))
        retriever = Retriever(None, None, bm25_store=bm25, retrieval_mode="bm25", rrf_k=rrf_k)

    has_dense = retriever.embedder is not None and retriever.vector_store is not None
    groups: dict[str, Any] = {}
    if has_dense:
        groups["A_dense_only"] = evaluate_retriever_mode(retriever, cases, mode="dense", top_k=top_k, gate_version=gate_version)
    else:
        groups["A_dense_only"] = {
            "mode": "dense",
            "status": "skipped",
            "reason": "no_embedder_configured_for_external_index",
        }
    groups["B_bm25_only"] = evaluate_retriever_mode(retriever, cases, mode="bm25", top_k=top_k, gate_version=gate_version)
    if has_dense:
        groups["C_hybrid_rrf"] = evaluate_retriever_mode(retriever, cases, mode="hybrid", top_k=top_k, gate_version=gate_version)
    else:
        groups["C_hybrid_rrf"] = {
            "mode": "hybrid",
            "status": "skipped",
            "reason": "no_embedder_configured_for_external_index",
        }
    groups["D_hybrid_reranker"] = {
        "mode": "hybrid+reranker",
        "status": "skipped",
        "reason": "no_local_reranker_configured",
    }

    corpus_count = retriever.bm25_store.count if retriever.bm25_store else 0
    report = {
        "eval_mode": "external_persisted_index",
        "split": "external",
        "gate_version": gate_version,
        "dataset_label": str(resolved_cases),
        "index_dir": str(resolved_index),
        "corpus_chunk_count": corpus_count,
        "rrf_k": rrf_k,
        "top_k": top_k,
        "command": f"python -m evaluation.hybrid_retrieval_eval --mode external --index-dir {index_dir} --cases {cases_path} --rrf-k {rrf_k} --gate-version {gate_version}",
        "groups": groups,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if gate_version == "v1" else f"_gate_{gate_version}"
    json_path = output_dir / f"hybrid_retrieval_external{suffix}.json"
    md_path = output_dir / f"hybrid_retrieval_external{suffix}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_format_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid RAG (Dense / BM25 / RRF) Evaluator")
    parser.add_argument("--mode", choices=["offline", "external"], default="offline")
    parser.add_argument("--split", choices=["dev", "test", "paraphrase"], default="test")
    parser.add_argument("--index-dir", type=str, default=None)
    parser.add_argument("--cases", type=str, default=None)
    parser.add_argument("--embedding-model-path", type=str, default=None)
    parser.add_argument("--embedding-base-url", type=str, default=None)
    parser.add_argument("--embedding-model", type=str, default=None)
    parser.add_argument("--embedding-api-key-env", type=str, default="EMBEDDING_API_KEY")
    parser.add_argument("--embedding-cache-path", type=str, default=None)
    parser.add_argument("--embedding-dimensions", type=int, default=1024)
    parser.add_argument("--live-embedding", action="store_true")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--gate-version", choices=["v1", "v2", "both"], default="v1")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.mode == "offline":
        report = run_offline_evaluation(
            split=args.split,
            rrf_k=args.rrf_k,
            top_k=args.top_k,
            gate_version=args.gate_version,
            output_dir=out_dir,
        )
    else:
        if not args.index_dir or not args.cases:
            raise SystemExit("--mode external requires --index-dir and --cases")
        report = run_external_evaluation(
            index_dir=Path(args.index_dir),
            cases_path=Path(args.cases),
            embedding_model_path=args.embedding_model_path,
            embedding_base_url=args.embedding_base_url,
            embedding_model=args.embedding_model,
            embedding_api_key_env=args.embedding_api_key_env,
            embedding_cache_path=args.embedding_cache_path,
            embedding_dimensions=args.embedding_dimensions,
            cache_only=not args.live_embedding,
            rrf_k=args.rrf_k,
            top_k=args.top_k,
            gate_version=args.gate_version,
            output_dir=out_dir,
        )
    print(_format_markdown_report(report))


if __name__ == "__main__":
    main()
