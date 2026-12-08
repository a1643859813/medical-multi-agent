# -*- coding: utf-8 -*-
"""Stage 17B: retrieval depth, trace, 4x450 context and skill integration."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import pytest

from agent.rag_context import (
    MAX_CONTEXT_BLOCKS,
    PROMPT_EVIDENCE_BLOCK_CHARS,
    _truncate_text,
    build_rag_context,
    build_sentence_evidence,
    truncation_status,
)
from agent.schemas import MessageRole, RouteResult, RouteType, SkillRequest
from agent.skills.clinical_guideline import ClinicalGuidelineSkill
from agent.skills.medical_qa import MedicalQASkill
from agent.stage_trace import MeasuredRetriever, StageTraceCollector, stage_trace_scope
from rag.retriever import Retriever
from rag.schemas import DocumentChunk, SearchHit
from rag.vector_store import InMemoryVectorStore


# --------------------------------------------------------------- helpers ---


class _Embedder:
    dimension = 4
    model_name = "stub"

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vector) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return list(self._vector)


class _SpyStore(InMemoryVectorStore):
    """Records the k passed to search(), then delegates to the real store."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[int] = []

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        self.calls.append(top_k)
        return super().search(query_embedding, top_k)


def _chunk(index: int, text: str = "", doc_id: str = "", metadata: dict | None = None) -> DocumentChunk:
    body = text or (f"第{index}段证据。" * 40)
    return DocumentChunk(
        chunk_id=f"c{index}",
        doc_id=doc_id or f"doc{index}",
        text=body,
        title=f"标题{index}",
        section_path=[f"第{index}章"],
        chunk_index=index,
        char_start=0,
        char_end=len(body),
        metadata=metadata or {"source_type": "official", "document_type": "临床诊疗指南"},
    )


def _hit(index: int, text: str = "", doc_id: str = "", metadata: dict | None = None) -> SearchHit:
    return SearchHit(_chunk(index, text, doc_id, metadata), 1.0 - index * 0.01, index + 1)


class _RetrieverStub:
    """Minimal retriever contract used by the two skills."""

    def __init__(self, hits: list[SearchHit] | None = None, error: Exception | None = None) -> None:
        self.hits = list(hits or [])
        self.error = error
        self.calls: list[int] = []
        self.vector_store = object()

    def retrieve(self, query: str, top_k: int = 5, score_threshold=None, max_chunks_per_document=None):
        return self.retrieve_with_status(query, top_k, score_threshold, max_chunks_per_document).chunks

    def retrieve_with_status(self, query: str, top_k: int = 5, score_threshold=None, max_chunks_per_document=None):
        from rag.retriever import RetrievalResult

        self.calls.append(top_k)
        if self.error is not None:
            raise self.error
        return RetrievalResult(self.hits[:top_k], False, None)


class _Reply:
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls: list[Any] = []
        self.raw_finish_reason = None


class _Client:
    def __init__(self, content: str = "这是基于证据的一般健康知识说明。") -> None:
        self.content = content
        self.requests: list[list[dict]] = []

    def chat(self, messages, tools=None, **kwargs):
        self.requests.append(messages)
        return _Reply(self.content)


class _NoLimitBudget:
    """Duck-typed ContextBudget that never drops evidence in unit tests."""

    max_context_tokens = 10**9
    reserve_output_tokens = 0
    safety_margin_tokens = 0

    def input_limit(self) -> int:
        return 10**9

    def count(self, messages) -> int:
        return 0


def _request(question: str = "慢性肾病早期有哪些信号？", route: RouteType = RouteType.MEDICAL_QA) -> SkillRequest:
    return SkillRequest(
        user_message=question,
        user_id="u1",
        session_id="s1",
        route_result=RouteResult(route, 0.9, "test"),
    )


def _old_collect(retriever: Retriever, query: str, limit: int):
    """Reference copy of the pre-17B behaviour (full scan then slice)."""

    vector = retriever.embedder.embed_query(query)
    candidates = retriever.vector_store.search(vector, max(1, retriever.vector_store.count))
    selected = []
    for hit in candidates:
        selected.append(SearchHit(copy.deepcopy(hit.chunk), hit.score, len(selected) + 1))
        if len(selected) >= limit:
            break
    return [(h.chunk.chunk_id, round(h.score, 9), h.rank) for h in selected]


# ------------------------------------------------------- 17B1 retriever ---


@pytest.mark.parametrize("limit", [1, 3, 5, 15, 50])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_retriever_matches_pre_17b_behaviour(limit: int, seed: int) -> None:
    store = InMemoryVectorStore()
    chunks = [_chunk(i) for i in range(20)]
    vectors = [[((i + seed) % 5 + 1) / 10, 1.0, 0.0, 0.0] for i in range(20)]
    store.add(chunks, vectors)
    retriever = Retriever(_Embedder([1.0, 1.0, 0.0, 0.0]), store)

    new = [(h.chunk.chunk_id, round(h.score, 9), h.rank) for h in retriever.retrieve("q", top_k=limit)]
    assert new == _old_collect(retriever, "q", limit)


def test_retriever_uses_limit_as_k_without_filters() -> None:
    store = _SpyStore()
    store.add([_chunk(i) for i in range(10)], [[1.0, 0.0, 0.0, 0.0] for _ in range(10)])
    Retriever(_Embedder([1.0, 0.0, 0.0, 0.0]), store).retrieve("q", top_k=4)
    assert store.calls == [4]


def test_retriever_keeps_full_scan_with_per_document_quota() -> None:
    store = _SpyStore()
    store.add([_chunk(i) for i in range(10)], [[1.0, 0.0, 0.0, 0.0] for _ in range(10)])
    Retriever(_Embedder([1.0, 0.0, 0.0, 0.0]), store).retrieve("q", top_k=4, max_chunks_per_document=1)
    assert store.calls == [store.count]


def test_retriever_keeps_full_scan_with_score_threshold() -> None:
    store = _SpyStore()
    store.add([_chunk(i) for i in range(10)], [[1.0, 0.0, 0.0, 0.0] for _ in range(10)])
    Retriever(_Embedder([1.0, 0.0, 0.0, 0.0]), store).retrieve("q", top_k=4, score_threshold=0.5)
    assert store.calls == [store.count]


def test_retriever_order_and_scores_are_stable() -> None:
    store = InMemoryVectorStore()
    store.add([_chunk(i) for i in range(8)], [[1.0, i / 10, 0.0, 0.0] for i in range(8)])
    retriever = Retriever(_Embedder([1.0, 0.0, 0.0, 0.0]), store)
    first = retriever.retrieve("q", top_k=5)
    second = retriever.retrieve("q", top_k=5)
    assert [(h.chunk.chunk_id, h.score, h.rank) for h in first] == [
        (h.chunk.chunk_id, h.score, h.rank) for h in second
    ]
    assert [h.rank for h in first] == [1, 2, 3, 4, 5]


def test_retriever_returns_all_hits_when_store_is_smaller_than_limit() -> None:
    store = InMemoryVectorStore()
    store.add([_chunk(0), _chunk(1)], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    hits = Retriever(_Embedder([1.0, 0.0, 0.0, 0.0]), store).retrieve("q", top_k=10)
    assert len(hits) == 2


# ---------------------------------------------------------- 17B1 trace ---


def test_measured_retriever_times_retrieve_with_status_once() -> None:
    collector = StageTraceCollector("req-1")
    stub = _RetrieverStub([_hit(0)])
    wrapped = MeasuredRetriever(stub)
    with stage_trace_scope(collector):
        result = wrapped.retrieve_with_status("q", top_k=3)
    assert result.reranker_applied is False
    timings = collector.snapshot()
    assert len(timings) == 1
    assert timings[0].stage == "Retrieval"
    assert timings[0].status == "ok"


def test_measured_retriever_does_not_double_count_retrieve() -> None:
    collector = StageTraceCollector("req-2")
    wrapped = MeasuredRetriever(_RetrieverStub([_hit(0)]))
    with stage_trace_scope(collector):
        wrapped.retrieve("q", top_k=1)
    assert len(collector.snapshot()) == 1


def test_measured_retriever_marks_errors_and_reraises() -> None:
    collector = StageTraceCollector("req-3")
    wrapped = MeasuredRetriever(_RetrieverStub(error=RuntimeError("boom")))
    with stage_trace_scope(collector):
        with pytest.raises(RuntimeError, match="boom"):
            wrapped.retrieve_with_status("q", top_k=1)
    timings = collector.snapshot()
    assert len(timings) == 1
    assert timings[0].status == "error"


def test_measured_retriever_forwards_unknown_attributes() -> None:
    stub = _RetrieverStub()
    wrapped = MeasuredRetriever(stub)
    assert wrapped.hits is stub.hits


# ------------------------------------------------ 17B2 truncation/context ---


def _sentence_text(total: int, tail: str = "") -> str:
    body = ""
    while len(body) < total:
        body += "这是一个完整的医学证据句子。"
    return body + tail


def test_truncation_prefers_sentence_boundary() -> None:
    text = "甲" * 300 + "。" + "乙" * 300
    out = _truncate_text(text, 450)
    assert len(out) <= 450
    assert out.endswith("…")
    assert out[:-1].endswith("。")


def test_truncation_falls_back_to_hard_cut() -> None:
    out = _truncate_text("甲" * 700, 450)
    assert len(out) <= 450
    assert out.endswith("…")
    assert "甲" in out


def test_truncation_never_exceeds_cap() -> None:
    text = _sentence_text(2000)
    for cap in (100, 200, 450, 600):
        assert len(_truncate_text(text, cap)) <= cap


def test_truncation_leaves_short_text_untouched() -> None:
    text = "短句。"
    assert _truncate_text(text, 450) == text
    assert _truncate_text(text, None) == text


def test_truncation_status_aggregation() -> None:
    assert truncation_status(()) == "none"
    assert truncation_status(("complete", "complete")) == "none"
    assert truncation_status(("sentence", "complete")) == "sentence_boundary"
    assert truncation_status(("hard", "hard")) == "hard_cut"
    assert truncation_status(("sentence", "hard")) == "mixed"


def test_context_uses_four_blocks_of_450() -> None:
    assert MAX_CONTEXT_BLOCKS == 4
    assert PROMPT_EVIDENCE_BLOCK_CHARS == 450
    hits = [_hit(i, _sentence_text(1200)) for i in range(6)]
    ctx = build_rag_context(hits, object(), max_chars_per_block=PROMPT_EVIDENCE_BLOCK_CHARS)
    assert ctx.retrieved_count == 4
    assert len(ctx.truncation_modes) == 4
    for block in ctx.evidence_text.split("\n\n"):
        body = block.split("内容：", 1)[1]
        assert len(body) <= 450


def test_context_does_not_pad_missing_blocks() -> None:
    ctx = build_rag_context([_hit(0), _hit(1)], object())
    assert ctx.retrieved_count == 2
    assert ctx.evidence_text.count("[证据") == 2


def test_context_has_no_per_document_quota() -> None:
    hits = [_hit(i, doc_id="same") for i in range(5)]
    ctx = build_rag_context(hits, object())
    assert ctx.retrieved_count == 4


def test_sentence_evidence_matches_citations() -> None:
    hits = [_hit(i, _sentence_text(900)) for i in range(4)]
    ctx = build_rag_context(hits, object())
    sentences = build_sentence_evidence(hits, max_chars_per_block=PROMPT_EVIDENCE_BLOCK_CHARS)
    assert {s.evidence_id for s in sentences} == set(range(1, len(ctx.citations) + 1))
    for item in sentences:
        assert item.sentence in ctx.evidence_text or item.sentence.rstrip("…") in ctx.evidence_text


# --------------------------------------------------- 17B2/17B3 skills ---


def test_medical_qa_uses_four_candidates_and_four_blocks() -> None:
    retriever = _RetrieverStub([_hit(i, _sentence_text(800)) for i in range(8)])
    client = _Client()
    skill = MedicalQASkill(client, retriever=retriever, context_budget=_NoLimitBudget())
    response = skill.run(_request())

    assert retriever.calls == [MAX_CONTEXT_BLOCKS]
    trace = response.metadata["retrieval_trace"]
    assert trace["retrieval_status"] == "ok"
    assert trace["candidate_count"] == MAX_CONTEXT_BLOCKS
    assert trace["filtered_count"] == MAX_CONTEXT_BLOCKS
    assert trace["final_retrieved_count"] == MAX_CONTEXT_BLOCKS
    assert trace["context_block_count"] == MAX_CONTEXT_BLOCKS
    assert trace["retrieval_elapsed_ms"] >= 0.0
    assert trace["context_elapsed_ms"] >= 0.0
    assert trace["refusal_reason"] == ""


def test_medical_qa_marks_empty_retrieval() -> None:
    skill = MedicalQASkill(_Client(), retriever=_RetrieverStub([]), context_budget=_NoLimitBudget())
    response = skill.run(_request())
    trace = response.metadata["retrieval_trace"]
    assert trace["retrieval_status"] == "empty"
    assert trace["candidate_count"] == 0


def test_medical_qa_marks_retrieval_error() -> None:
    skill = MedicalQASkill(
        _Client(), retriever=_RetrieverStub(error=RuntimeError("x")), context_budget=_NoLimitBudget()
    )
    response = skill.run(_request())
    trace = response.metadata["retrieval_trace"]
    assert trace["retrieval_status"] == "error"
    assert response.metadata["retrieval_error_type"] == "RuntimeError"


def test_evidence_rag_marks_filtered_empty() -> None:
    rejected = {"source_type": "official", "document_type": "疾病管理指南"}
    retriever = _RetrieverStub([_hit(i, doc_id=f"d{i}", metadata=rejected) for i in range(5)])
    skill = ClinicalGuidelineSkill(_Client(), retriever=retriever, context_budget=_NoLimitBudget())
    response = skill.run(_request(route=RouteType.CLINICAL_GUIDELINE))

    trace = response.metadata["retrieval_trace"]
    assert trace["retrieval_status"] == "filtered_empty"
    assert trace["candidate_count"] == 5
    assert trace["filtered_count"] == 0
    assert trace["refusal_reason"] == "no_evidence"
    assert response.evidence_status == "refused_no_evidence"


def test_evidence_rag_keeps_four_of_accepted() -> None:
    retriever = _RetrieverStub([_hit(i, _sentence_text(800)) for i in range(10)])
    skill = ClinicalGuidelineSkill(_Client(), retriever=retriever, context_budget=_NoLimitBudget())
    response = skill.run(_request(route=RouteType.CLINICAL_GUIDELINE))

    trace = response.metadata["retrieval_trace"]
    assert retriever.calls == [15]
    assert trace["candidate_count"] == 10
    assert trace["filtered_count"] == 10
    assert trace["final_retrieved_count"] == MAX_CONTEXT_BLOCKS
    assert trace["context_block_count"] == MAX_CONTEXT_BLOCKS


def test_both_skills_build_the_same_context_shape() -> None:
    hits = [_hit(i, _sentence_text(800)) for i in range(8)]
    medical = MedicalQASkill(_Client(), retriever=_RetrieverStub(hits), context_budget=_NoLimitBudget())
    guideline = ClinicalGuidelineSkill(_Client(), retriever=_RetrieverStub(hits), context_budget=_NoLimitBudget())

    a = medical.run(_request())
    b = guideline.run(_request(route=RouteType.CLINICAL_GUIDELINE))
    for resp in (a, b):
        assert resp.metadata["retrieval_trace"]["context_block_count"] == MAX_CONTEXT_BLOCKS
        assert len(resp.evidence_texts) == MAX_CONTEXT_BLOCKS
        assert all(len(text) <= PROMPT_EVIDENCE_BLOCK_CHARS for text in resp.evidence_texts)


def test_model_sees_exactly_the_grounded_evidence() -> None:
    hits = [_hit(i, _sentence_text(800)) for i in range(4)]
    client = _Client()
    skill = MedicalQASkill(client, retriever=_RetrieverStub(hits), context_budget=_NoLimitBudget())
    response = skill.run(_request())

    system_content = client.requests[0][0]["content"]
    for text in response.evidence_texts:
        assert text in system_content
    for item in response.sentence_evidence:
        assert item.sentence.rstrip("…") in system_content


def test_trace_metadata_carries_no_text() -> None:
    question = "慢性肾病早期有哪些信号？"
    answer = "这是基于证据的一般健康知识说明。"
    skill = MedicalQASkill(_Client(answer), retriever=_RetrieverStub([_hit(i) for i in range(4)]),
                           context_budget=_NoLimitBudget())
    response = skill.run(_request(question))
    dumped = json.dumps(response.metadata, ensure_ascii=False)
    assert question not in dumped
    assert answer not in dumped
    assert not re.search(r"[\u4e00-\u9fff]{6,}", dumped)
