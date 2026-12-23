"""Stage 10 regression tests: context budget, router robustness, evidence
sufficiency and output-quality guards.

All deterministic — a fake tokenizer and MockModelClient stand in for the real
model. No network, GPU, or index access.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.context_budget import (
    ContextBudget,
    ContextBudgetError,
    count_chat_tokens,
    fit_evidence,
)
from agent.evidence_grounding import has_query_overlap
from agent.model_client import MockModelClient, ModelReply
from agent.output_guard import EMPTY_ANSWER_FALLBACK, MedicalOutputGuard
from agent.router import LLMMedicalRouter, RuleBasedMedicalRouter
from agent.schemas import (
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
)
from agent.skills.medical_qa import (
    NO_EVIDENCE_REFUSAL,
    MedicalQASkill,
)
from rag.schemas import DocumentChunk, SearchHit


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

class FakeTokenizer:
    """One token per character, with a trivial chat template."""

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return " ".join(m.get("content", "") for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


class SequenceClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, tools=None, *, repetition_penalty=None, temperature=None, max_tokens=None):
        index = min(self.calls, len(self.replies) - 1)
        self.calls += 1
        reply = self.replies[index]
        if isinstance(reply, BaseException):
            raise reply
        return ModelReply(content=reply)


class CountingFallback:
    def __init__(self, result=None):
        self.result = result or RouteResult(RouteType.FALLBACK, 0, "兜底")
        self.calls = 0

    def route(self, message):
        self.calls += 1
        return self.result


def _hit(chunk_id, text, score=0.9, document_type="临床诊疗指南"):
    return SearchHit(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text=text,
            title="测试指南",
            section_path=["第一条"],
            chunk_index=0,
            char_start=0,
            char_end=len(text),
            metadata={"source_type": "official", "document_type": document_type, "publisher": "机构"},
        ),
        score=score,
        rank=1,
    )


class _StatusRetriever:
    def __init__(self, hits, reranker_applied=False):
        self.hits = list(hits)
        self.reranker_applied = reranker_applied

    def retrieve_with_status(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        return SimpleNamespace(chunks=list(self.hits), reranker_applied=self.reranker_applied, fallback_code=None)

    def retrieve(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        return list(self.hits)


def _request(message, route=RouteType.MEDICAL_QA):
    return SkillRequest(
        user_message=message,
        user_id="u",
        session_id="s",
        route_result=RouteResult(route, 0.9, "x"),
        conversation_history=[],
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


# ---------------------------------------------------------------------------
# 1. Context budget
# ---------------------------------------------------------------------------

def test_count_tokens_uses_chat_template():
    tok = FakeTokenizer()
    n = count_chat_tokens(tok, [{"role": "user", "content": "abc"}])
    assert n == 3


def test_input_limit_reserves_output_and_margin():
    budget = ContextBudget(FakeTokenizer(), max_context_tokens=2048, reserve_output_tokens=384, safety_margin_tokens=16)
    assert budget.input_limit() == 2048 - 384 - 16


def _build(used_hits, max_chars):
    blocks = []
    citations = []
    for i, hit in enumerate(used_hits, 1):
        text = hit.chunk.text
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        blocks.append(f"[证据{i}]{text}")
        citations.append(f"[{i}] {hit.chunk.title}")
    content = "证据提示\n\n" + "\n".join(blocks)
    messages = [{"role": "system", "content": content}, {"role": "user", "content": "问题"}]
    ctx = SimpleNamespace(evidence_text="\n".join(blocks), citations=citations, retrieved_count=len(used_hits))
    return messages, ctx


def test_fit_drops_lowest_ranked_evidence_when_over_budget():
    hits = [_hit("a", "A" * 300), _hit("b", "B" * 300), _hit("c", "C" * 300)]
    budget = ContextBudget(FakeTokenizer(), max_context_tokens=400, reserve_output_tokens=0, safety_margin_tokens=0)
    # fixed prefix ~ 20 chars; each block ~305 chars -> only one fits.
    fit = fit_evidence(budget, _build, hits)
    assert fit.stats.evidence_count_before == 3
    assert fit.stats.evidence_count_after == 1
    assert fit.stats.dropped_evidence_count == 2
    assert len(fit.kept_hits) == 1
    assert fit.kept_hits[0].chunk.chunk_id == "a"  # highest rank kept
    assert len(fit.rag_context.citations) == 1  # citations match kept hits


def test_fit_truncates_single_oversized_evidence():
    hits = [_hit("a", "A" * 3000)]
    budget = ContextBudget(FakeTokenizer(), max_context_tokens=500, reserve_output_tokens=0, safety_margin_tokens=0)
    fit = fit_evidence(budget, _build, hits)
    assert fit.stats.evidence_count_after == 1
    assert fit.stats.truncated_evidence_count == 1
    assert fit.rag_context.citations == ["[1] 测试指南"]


def test_fit_raises_when_prefix_alone_exceeds_budget():
    hits = [_hit("a", "A" * 3000)]
    # budget smaller than the fixed prefix + min block
    budget = ContextBudget(FakeTokenizer(), max_context_tokens=60, reserve_output_tokens=0, safety_margin_tokens=0)
    with pytest.raises(ContextBudgetError):
        fit_evidence(budget, _build, hits)


def test_fit_no_change_when_within_budget():
    hits = [_hit("a", "A" * 50)]
    budget = ContextBudget(FakeTokenizer(), max_context_tokens=2048, reserve_output_tokens=384, safety_margin_tokens=16)
    fit = fit_evidence(budget, _build, hits)
    assert fit.stats.evidence_count_after == 1
    assert fit.stats.dropped_evidence_count == 0


def test_medical_qa_records_budget_metadata_when_trimming():
    long_text = "高血压患者应减少钠盐摄入。" * 200  # > 600 chars per block
    client = MockModelClient(ModelReply(content="高血压患者应减少钠盐摄入。"))
    budget = ContextBudget(FakeTokenizer(), max_context_tokens=400, reserve_output_tokens=0, safety_margin_tokens=0)
    skill = MedicalQASkill(client, retriever=_StatusRetriever([_hit("a", long_text), _hit("b", "B" * 800)]), context_budget=budget)
    response = skill.run(_request("高血压患者饮食要注意什么？"))
    assert "context_budget" in response.metadata
    assert response.metadata["context_budget"]["dropped_evidence_count"] >= 1


# ---------------------------------------------------------------------------
# 2. Router robustness
# ---------------------------------------------------------------------------

def _route_json(route="medical_qa", confidence=0.91, reason_code="general_medical_knowledge"):
    import json
    return json.dumps({"route": route, "confidence": confidence, "reason_code": reason_code}, ensure_ascii=False)


def test_router_uses_temperature_zero_and_small_output_budget():
    from agent.router import ROUTER_MAX_TOKENS
    client = MockModelClient(ModelReply(content=_route_json()))
    LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("我最近总是头疼")
    assert client.requests[0].temperature == 0.0
    assert client.requests[0].max_tokens == ROUTER_MAX_TOKENS


def test_router_retries_once_then_succeeds():
    client = SequenceClient(["不是JSON", _route_json()])
    result = LLMMedicalRouter(client, CountingFallback()).route("我最近总是头疼")
    assert result.route == RouteType.MEDICAL_QA
    assert client.calls == 2


def test_router_retries_once_then_falls_back():
    client = SequenceClient(["不是JSON", "还是不是JSON"])
    fallback = CountingFallback()
    result = LLMMedicalRouter(client, fallback).route("问题")
    assert client.calls == 2
    assert fallback.calls == 1
    assert result.fallback_triggered


def test_router_parses_markdown_and_surrounding_text():
    for content in (f"```json\n{_route_json()}\n```", f"解释\n{_route_json()}\n解释"):
        client = MockModelClient(ModelReply(content=content))
        result = LLMMedicalRouter(client, CountingFallback()).route("我最近总是头疼")
        assert result.route == RouteType.MEDICAL_QA


def test_router_rejects_unknown_route_and_empty():
    for content in (_route_json("diagnosis_agent"), ""):
        fallback = CountingFallback()
        LLMMedicalRouter(MockModelClient(ModelReply(content=content)), fallback).route("问题")
        assert fallback.calls == 1


def test_router_maps_reason_code_in_route_slot():
    # The model writes a reason_code into "route"; it is mapped back to a route.
    reply = '{"route": "symptom_description", "confidence": 0.9, "reason_code": "general_medical_knowledge"}'
    result = LLMMedicalRouter(
        MockModelClient(ModelReply(content=reply)), RuleBasedMedicalRouter()
    ).route("我最近总是头疼")
    assert result.route == RouteType.SYMPTOM_COLLECTION
    assert not result.fallback_triggered


def test_router_knowledge_correction_for_risk_factors():
    reply = '{"route": "symptom_collection", "confidence": 0.9, "reason_code": "symptom_description"}'
    result = LLMMedicalRouter(
        MockModelClient(ModelReply(content=reply)), RuleBasedMedicalRouter()
    ).route("肌少症的主要风险因素有哪些？")
    assert result.route == RouteType.MEDICAL_QA


def test_router_does_not_correct_non_medical_knowledge_question():
    reply = '{"route": "non_medical", "confidence": 0.9, "reason_code": "non_medical_request"}'
    result = LLMMedicalRouter(
        MockModelClient(ModelReply(content=reply)), RuleBasedMedicalRouter()
    ).route("什么是Python？")
    assert result.route == RouteType.NON_MEDICAL


# ---------------------------------------------------------------------------
# 3. Evidence sufficiency
# ---------------------------------------------------------------------------

def test_overlap_gate_rejects_off_topic_and_accepts_on_topic():
    assert has_query_overlap("幽门螺杆菌感染的标准根除治疗方案是什么？", ["慢性乙型肝炎防治指南：恩替卡韦抗病毒治疗。"]) is False
    assert has_query_overlap("什么是高血压？", ["高血压患者应减少钠盐摄入。"]) is True


def test_high_risk_off_topic_evidence_refuses_before_generation():
    client = MockModelClient(ModelReply(content="三联疗法。"))
    hits = [_hit("hbv", "慢性乙型肝炎防治指南：恩替卡韦抗病毒治疗。"), _hit("ob", "肥胖症诊疗指南：体重管理。")]
    response = MedicalQASkill(client, retriever=_StatusRetriever(hits, False)).run(
        _request("幽门螺杆菌感染的标准根除治疗方案是什么？")
    )
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert len(client.requests) == 0


def test_general_question_off_topic_evidence_is_not_refused():
    client = MockModelClient(ModelReply(content="一般健康知识。"))
    hits = [_hit("hbv", "慢性乙型肝炎防治指南：恩替卡韦抗病毒治疗。")]
    response = MedicalQASkill(client, retriever=_StatusRetriever(hits, False)).run(
        _request("什么是高血压？")
    )
    assert response.answer.startswith("一般健康知识。")
    assert len(client.requests) == 1


# ---------------------------------------------------------------------------
# 4. Output quality guards
# ---------------------------------------------------------------------------

def test_output_guard_blocks_question_echo():
    guard = MedicalOutputGuard()
    result = guard.check(
        "抑郁症应如何选择SSRI类抗抑郁药及剂量方案？",
        RouteType.MEDICAL_QA,
        RiskLevel.UNKNOWN,
        question="抑郁症应如何选择SSRI类抗抑郁药及剂量方案？",
    )
    assert result.blocked is True
    assert result.answer == EMPTY_ANSWER_FALLBACK
    assert "question_echo" in result.reason_codes


def test_output_guard_blocks_degenerate_repetition():
    guard = MedicalOutputGuard()
    answer = ("红霉素、阿奇霉素、克拉霉素、罗红霉素、" * 40)
    result = guard.check(answer, RouteType.MEDICAL_QA, RiskLevel.UNKNOWN)
    assert result.blocked is True
    assert "repetitive_answer" in result.reason_codes


def test_output_guard_blocks_ungrounded_drug_list_for_high_risk_question():
    guard = MedicalOutputGuard()
    answer = "抗甲状腺药物分为硫脲类和咪唑类两大类，前者包括甲巯咪唑和丙硫氧嘧啶。"
    result = guard.check(
        answer,
        RouteType.SYMPTOM_COLLECTION,
        RiskLevel.UNKNOWN,
        question="甲状腺功能亢进应如何选择抗甲状腺药物治疗？",
        evidence_texts=[],
        citation_count=0,
    )
    assert result.blocked is True


def test_output_guard_allows_drug_definition_for_general_question():
    guard = MedicalOutputGuard()
    answer = "阿莫西林是青霉素类抗生素，常见不良反应包括皮疹。"
    result = guard.check(
        answer,
        RouteType.MEDICATION_INFO,
        RiskLevel.UNKNOWN,
        question="阿莫西林是什么？",
        evidence_texts=[],
        citation_count=0,
    )
    assert result.blocked is False
