"""Engineering-only retrieval and ICD fixture metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from .metrics import latency_statistics


RETRIEVAL_METRIC_DEFINITIONS = {
    "retrieval_hit_rate_at_k": "人工fixture中至少命中一个预期文档的案例比例，不是临床准确率。",
    "expected_document_recall_at_k": "人工fixture预期文档在Top-K中的平均召回比例。",
    "source_type_filter_accuracy": "要求来源过滤的案例中，返回来源全部符合要求的比例。",
    "citation_presence_accuracy": "应有或不应有引用的工程行为与预期一致的比例。",
    "citation_traceability_rate": "代码引用中可对应实际检索chunk的比例。",
    "unsupported_citation_rate": "代码引用中无法对应实际检索chunk的比例。",
    "no_evidence_behavior_accuracy": "无证据案例中未使用RAG且未生成引用的比例。",
    "icd_exact_match_accuracy": "ICD精确查询中首个候选等于预期编码的比例。",
    "icd_candidate_recall_at_k": "ICD候选查询中预期编码出现在Top-K的比例。",
    "retrieval_latency": "人工fixture检索耗时统计，不代表线上性能。",
}


@dataclass
class RetrievalCaseResult:
    case_id: str
    task_type: str
    retrieved_doc_ids: list[str] = field(default_factory=list)
    expected_doc_ids: list[str] = field(default_factory=list)
    retrieved_source_types: list[str] = field(default_factory=list)
    expected_source_type: str | None = None
    citation_count: int = 0
    traceable_citation_count: int = 0
    unsupported_citation_count: int = 0
    expect_citations: bool | None = None
    expect_no_evidence: bool = False
    rag_used: bool = False
    icd_candidate_codes: list[str] = field(default_factory=list)
    expected_icd_code: str | None = None
    icd_exact_query: bool = False
    elapsed_ms: float = 0.0
    manual_medical_quality_score: None = None


def _ratio(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def compute_retrieval_metrics(results: list[RetrievalCaseResult]) -> dict[str, Any]:
    retrieval = [item for item in results if item.task_type != "icd10"]
    expected = [item for item in retrieval if item.expected_doc_ids]
    filters = [item for item in retrieval if item.expected_source_type]
    citation_cases = [item for item in retrieval if item.expect_citations is not None]
    no_evidence = [item for item in retrieval if item.expect_no_evidence]
    icd = [item for item in results if item.task_type == "icd10" and item.expected_icd_code]
    exact = [item for item in icd if item.icd_exact_query]
    citation_total = sum(item.citation_count for item in retrieval)
    traceable_total = sum(item.traceable_citation_count for item in retrieval)
    unsupported_total = sum(item.unsupported_citation_count for item in retrieval)
    recalls = [
        len(set(item.expected_doc_ids) & set(item.retrieved_doc_ids)) / len(set(item.expected_doc_ids))
        for item in expected
    ]
    def recall_at(k: int) -> float | None:
        values=[]
        for item in expected:
            found=set(item.retrieved_doc_ids[:k]); target=set(item.expected_doc_ids)
            values.append(len(found & target) / len(target) if target else 0.0)
        return mean(values) if values else None
    def reciprocal_rank(item: RetrievalCaseResult) -> float:
        target=set(item.expected_doc_ids)
        for index, doc_id in enumerate(item.retrieved_doc_ids, 1):
            if doc_id in target: return 1.0 / index
        return 0.0
    return {
        "recall_at_1": recall_at(1),
        "recall_at_3": recall_at(3),
        "recall_at_5": recall_at(5),
        "mrr": mean([reciprocal_rank(item) for item in expected]) if expected else None,
        "hit_rate_at_1": _ratio([
            bool(set(item.expected_doc_ids) & set(item.retrieved_doc_ids[:1])) for item in expected
        ]),
        "hit_rate_at_3": _ratio([
            bool(set(item.expected_doc_ids) & set(item.retrieved_doc_ids[:3])) for item in expected
        ]),
        "hit_rate_at_5": _ratio([
            bool(set(item.expected_doc_ids) & set(item.retrieved_doc_ids[:5])) for item in expected
        ]),
        "retrieval_hit_rate_at_k": _ratio([
            bool(set(item.expected_doc_ids) & set(item.retrieved_doc_ids)) for item in expected
        ]),
        "expected_document_recall_at_k": mean(recalls) if recalls else None,
        "source_type_filter_accuracy": _ratio([
            bool(item.retrieved_source_types)
            and all(value == item.expected_source_type for value in item.retrieved_source_types)
            for item in filters
        ]),
        "citation_presence_accuracy": _ratio([
            (item.citation_count > 0) == item.expect_citations for item in citation_cases
        ]),
        "citation_traceability_rate": traceable_total / citation_total if citation_total else None,
        "unsupported_citation_rate": unsupported_total / citation_total if citation_total else None,
        "no_evidence_behavior_accuracy": _ratio([
            not item.rag_used and item.citation_count == 0 for item in no_evidence
        ]),
        "icd_exact_match_accuracy": _ratio([
            bool(item.icd_candidate_codes) and item.icd_candidate_codes[0] == item.expected_icd_code
            for item in exact
        ]),
        "icd_candidate_recall_at_k": _ratio([
            item.expected_icd_code in item.icd_candidate_codes for item in icd
        ]),
        "retrieval_latency": latency_statistics([item.elapsed_ms for item in retrieval]) if retrieval else None,
        "manual_medical_quality_score": None,
    }
