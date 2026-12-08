# -*- coding: utf-8 -*-
"""Stage 13D: claim-level grounding full-chain engineering integration tests.

Covers the required categories A-X. No model / network / GPU: fake retrievers
and MockModelClient drive the real Skill / Orchestrator / OutputGuard /
Supervisor code paths. Every category has a positive and a negative case where
sensible.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.evidence_grounding import (
    STATUS_CONTRADICTED,
    STATUS_INSUFFICIENT,
    STATUS_SUPPORTED,
    evaluate_answer,
)
from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.output_guard import (
    UNGROUNDED_MEDICAL_FALLBACK,
    MedicalOutputGuard,
    OutputGuardResult,
)
from agent.rag_context import (
    SentenceEvidence,
    build_rag_context,
    build_sentence_evidence,
)
from agent.safety import MedicalSafetyChecker
from agent.schemas import (
    GroundingClaim,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
)
from agent.session_store import InMemorySessionStore
from agent.skills.clinical_guideline import ClinicalGuidelineSkill
from agent.skills.medical_qa import (
    NO_EVIDENCE_REFUSAL,
    MedicalQASkill,
    UNSUPPORTED_CLAIM_REFUSAL,
)
from agent.skills.registry import SkillRegistry
from agent.supervisor.aggregator import Aggregator
from agent.supervisor.contracts import (
    AgentFailureCode,
    AgentName,
    FocusCode,
    SubTask,
    SubTaskResult,
)
from rag.schemas import DocumentChunk, SearchHit


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _hit(
    chunk_id: str,
    text: str,
    source_type: str = "official",
    document_type: str = "临床指南",
    title: str = "测试指南",
) -> SearchHit:
    return SearchHit(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text=text,
            title=title,
            section_path=["第一条"],
            chunk_index=0,
            char_start=0,
            char_end=len(text),
            metadata={
                "source_type": source_type,
                "document_type": document_type,
                "publisher": "测试机构",
            },
        ),
        score=0.9,
        rank=1,
    )


class _Retriever:
    def __init__(self, hits: list[SearchHit], reranker_applied: bool = True):
        self.hits = list(hits)
        self.reranker_applied = reranker_applied

    def retrieve_with_status(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        return SimpleNamespace(
            chunks=list(self.hits),
            reranker_applied=self.reranker_applied,
            fallback_code=None,
        )

    def retrieve(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        return list(self.hits)


def _request(message: str, route: RouteType = RouteType.MEDICAL_QA) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id="u",
        session_id="s",
        route_result=RouteResult(route, 0.9, "测试"),
        conversation_history=[],
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


def _subtask(agent: AgentName, route: RouteType, answer: str) -> SubTask:
    return SubTask(
        task_id=f"t-{agent.value}",
        agent=agent,
        route=route,
        focus_code=FocusCode.HEALTH_QA,
        evidence_required=route in {RouteType.CLINICAL_GUIDELINE, RouteType.MEDICAL_QA},
    )


def _result(
    agent: AgentName,
    route: RouteType,
    answer: str,
    *,
    grounding_claims: tuple[GroundingClaim, ...] = (),
    sentence_evidence: tuple[SentenceEvidence, ...] = (),
    evidence_count: int = 0,
) -> SubTaskResult:
    return SubTaskResult(
        task=_subtask(agent, route, answer),
        answer=answer,
        risk_level=RiskLevel.UNKNOWN,
        evidence_count=evidence_count,
        citations=(),
        elapsed_ms=0.0,
        failure_code=AgentFailureCode.OK,
        grounding_claims=grounding_claims,
        sentence_evidence=sentence_evidence,
    )


# ---------------------------------------------------------------------------
# A. MedicalQASkill integration
# ---------------------------------------------------------------------------

def test_a_medical_qa_populates_grounding_claims_and_sentence_evidence():
    retriever = _Retriever([
        _hit("a", "推荐阿莫西林1.0g每日两次。"),
        _hit("b", "高血压患者应低盐饮食。"),
    ])
    skill = MedicalQASkill(
        MockModelClient(ModelReply(content="推荐使用阿莫西林1.0g每日两次。")),
        retriever=retriever,
    )
    response = skill.run(_request("阿莫西林怎么吃？"))
    assert response.evidence_status == "grounded"
    assert any(c.claim_type == "dosage" and c.status == STATUS_SUPPORTED for c in response.grounding_claims)
    assert all(isinstance(c, GroundingClaim) for c in response.grounding_claims)
    assert any(c.matched_evidence_ids == [1] for c in response.grounding_claims)
    # sentence evidence carries the full claim → chunk → document identity
    assert all(isinstance(s, SentenceEvidence) for s in response.sentence_evidence)
    assert {s.chunk_id for s in response.sentence_evidence} == {"a", "b"}
    assert all(s.document_id.startswith("doc-") for s in response.sentence_evidence)


def test_a_medical_qa_blocks_unsupported_dose():
    retriever = _Retriever([_hit("a", "高血压患者应低盐饮食。")])
    skill = MedicalQASkill(
        MockModelClient(ModelReply(content="推荐使用阿莫西林1.0g每日两次。")),
        retriever=retriever,
    )
    response = skill.run(_request("阿莫西林怎么吃？"))
    assert response.answer == UNSUPPORTED_CLAIM_REFUSAL
    assert response.evidence_status == "refused_unsupported_claim"
    # refusal answer has no concrete claims, so no claims are attached
    assert response.grounding_claims == []


def test_a_medical_qa_no_evidence_high_risk_refused():
    skill = MedicalQASkill(
        MockModelClient(ModelReply(content="推荐使用阿莫西林1.0g。")),
        retriever=_Retriever([]),
    )
    response = skill.run(_request("幽门螺杆菌根除治疗方案是什么？"))
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert response.evidence_status == "refused_no_evidence"


# ---------------------------------------------------------------------------
# B. EvidenceRAGSkill integration
# ---------------------------------------------------------------------------

def test_b_clinical_guideline_populates_grounding_claims():
    retriever = _Retriever([
        _hit("g1", "高血压患者应将收缩压控制在140mmHg以下。", source_type="clinical_guideline"),
    ])
    skill = ClinicalGuidelineSkill(
        MockModelClient(ModelReply(content="高血压患者应将收缩压控制在140mmHg以下。")),
        retriever=retriever,
    )
    response = skill.run(_request("高血压控制目标？", RouteType.CLINICAL_GUIDELINE))
    assert response.evidence_status == "grounded"
    assert any(
        c.claim_type == "clinical_threshold" and c.status == STATUS_SUPPORTED
        for c in response.grounding_claims
    )
    assert response.sentence_evidence
    assert response.sentence_evidence[0].source_type == "clinical_guideline"


def test_b_clinical_guideline_rejects_wrong_source_type():
    # source_type not in allowed_source_types and document_type not an accepted
    # alias -> no evidence -> refusal.
    retriever = _Retriever([_hit("g1", "推荐阿莫西林1.0g。", source_type="official", document_type="新闻稿")])
    skill = ClinicalGuidelineSkill(
        MockModelClient(ModelReply(content="推荐阿莫西林1.0g。")),
        retriever=retriever,
    )
    response = skill.run(_request("阿莫西林剂量？", RouteType.CLINICAL_GUIDELINE))
    assert response.evidence_status == "refused_no_evidence"
    assert response.grounding_claims == []


# ---------------------------------------------------------------------------
# C / D. GroundingClaim & SentenceEvidence transmission (covered above) + schema
# ---------------------------------------------------------------------------

def test_cd_skill_response_serializes_claims_and_sentence_evidence():
    claim = GroundingClaim("dosage", "1.0g", "supported", "severe", True, [1])
    sent = SentenceEvidence(1, "推荐阿莫西林1.0g。", "a", "doc-a", "official", "临床指南")
    resp = SkillResponse(
        answer="答", skill_name="medical_qa", grounding_claims=[claim],
        sentence_evidence=[sent],
    )
    payload = resp.to_dict()
    assert payload["grounding_claims"][0]["status"] == "supported"
    assert payload["sentence_evidence"][0]["chunk_id"] == "a"
    assert payload["sentence_evidence"][0]["document_id"] == "doc-a"


def test_cd_skill_response_rejects_non_sentence_evidence():
    with pytest.raises(TypeError):
        SkillResponse(answer="答", skill_name="x", sentence_evidence=["not-evidence"])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# E / F. OutputGuard three-state handling
# ---------------------------------------------------------------------------

def _guard():
    return MedicalOutputGuard()


def _claim(kind="dosage", status=STATUS_SUPPORTED, severity="severe", ids=(1,)):
    return GroundingClaim(kind, "1.0g", status, severity, status == STATUS_SUPPORTED, list(ids))


def test_e_supported_claim_is_kept():
    result = _guard().check(
        "推荐阿莫西林1.0g。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=["推荐阿莫西林1.0g。"], grounding_claims=[_claim()],
    )
    assert result.blocked is False


def test_e_contradicted_claim_blocks():
    result = _guard().check(
        "结直肠癌筛查应从50岁开始。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=["结直肠癌筛查建议从40岁开始。"],
        grounding_claims=[_claim("screening_age", STATUS_CONTRADICTED, "severe", [])],
    )
    assert result.blocked is True
    assert result.answer == UNGROUNDED_MEDICAL_FALLBACK
    assert "contradicted_claim" in result.reason_codes


def test_e_insufficient_severe_blocks():
    result = _guard().check(
        "推荐阿莫西林1.0g。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=["高血压患者应低盐饮食。"],
        grounding_claims=[_claim("dosage", STATUS_INSUFFICIENT, "severe", [])],
    )
    assert result.blocked is True
    assert "unsupported_severe_claim" in result.reason_codes


def test_f_insufficient_moderate_drug_on_non_evidence_route_is_kept():
    # ordinary drug education on a non-RAG route, not a high-risk question.
    claim = GroundingClaim("drug", "布洛芬", STATUS_INSUFFICIENT, "moderate", False, [])
    result = _guard().check(
        "布洛芬可用于解热镇痛。", RouteType.MEDICATION_INFO, RiskLevel.UNKNOWN,
        question="布洛芬是什么？", evidence_texts=[], grounding_claims=[claim],
    )
    assert result.blocked is False


def test_f_insufficient_moderate_drug_on_evidence_route_blocks():
    claim = GroundingClaim("drug", "布洛芬", STATUS_INSUFFICIENT, "moderate", False, [])
    result = _guard().check(
        "建议使用布洛芬治疗。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=[], grounding_claims=[claim],
    )
    assert result.blocked is True


def test_f_screening_age_insufficient_blocks():
    claim = GroundingClaim("screening_age", "50岁", STATUS_INSUFFICIENT, "severe", False, [])
    result = _guard().check(
        "结直肠癌筛查应从50岁开始。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=["病毒性肝炎患者应定期监测肝功能。"], grounding_claims=[claim],
    )
    assert result.blocked is True


# ---------------------------------------------------------------------------
# G. Ordinary education positive case
# ---------------------------------------------------------------------------

def test_g_ordinary_education_not_refused():
    result = _guard().check(
        "高血压患者应减少钠盐摄入，规律运动。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=["高血压患者应低盐低脂饮食。"], grounding_claims=[],
    )
    assert result.blocked is False


def test_g_ordinary_education_no_claims_via_evaluate():
    result = evaluate_answer("高血压患者应减少钠盐摄入。", ["高血压患者应低盐低脂饮食。"], citation_count=0)
    assert result.should_block() is False
    assert result.assessments == ()


# ---------------------------------------------------------------------------
# H. Multiple claims judged independently
# ---------------------------------------------------------------------------

def test_h_multiple_claims_independent_statuses():
    answer = "推荐阿莫西林1g每日两次，疗程14天。"
    evidence = ["推荐阿莫西林1g每日两次。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    statuses = {a.claim.kind: a.status for a in result.assessments}
    assert STATUS_SUPPORTED in statuses.values()
    assert STATUS_INSUFFICIENT in statuses.values()


def test_h_mixed_claims_only_blocks_on_severe_unsupported():
    # supported dose + unsupported duration -> still blocks (duration is severe).
    supported = _claim("dosage", STATUS_SUPPORTED, "severe", [1])
    unsupported = _claim("duration", STATUS_INSUFFICIENT, "severe", [])
    result = _guard().check(
        "推荐阿莫西林1g每日两次，疗程14天。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=["推荐阿莫西林1g每日两次。"],
        grounding_claims=[supported, unsupported],
    )
    assert result.blocked is True


# ---------------------------------------------------------------------------
# I / J / K / L. Citation mapping, same-chunk sentences, dedup, truncation
# ---------------------------------------------------------------------------

def test_i_evidence_id_aligns_with_citation_number():
    hits = [_hit("a", "第一句。第二句。"), _hit("b", "第三句。")]
    sentences = build_sentence_evidence(hits)
    assert {s.evidence_id for s in sentences} == {1, 2}
    ctx = build_rag_context(hits, _Retriever(hits))
    assert len(ctx.citations) == 2
    assert {s.evidence_id for s in sentences} <= set(range(1, len(ctx.citations) + 1))


def test_j_one_chunk_many_sentences_keep_same_evidence_id():
    hits = [_hit("a", "甲句。乙句。丙句。丁句。戊句。")]
    sentences = build_sentence_evidence(hits)
    assert len(sentences) == 5
    assert {s.evidence_id for s in sentences} == {1}
    assert {s.chunk_id for s in sentences} == {"a"}


def test_k_dedup_keeps_citation_numbering_stable():
    hits = [_hit("a", "第一句。"), _hit("a", "第一句。"), _hit("b", "第二句。")]
    sentences = build_sentence_evidence(hits)
    assert {s.evidence_id for s in sentences} == {1, 2}


def test_l_truncation_consistency_excludes_tail_sentence():
    long_text = "甲" * 700 + "尾部剂量句：推荐阿莫西林1.0g。"
    hits = [_hit("a", long_text)]
    sentences = build_sentence_evidence(hits, max_chars_per_block=600)
    joined = "".join(s.sentence for s in sentences)
    assert "阿莫西林" not in joined  # tail beyond truncation is not visible


def test_l_grounding_only_sees_truncated_evidence():
    # a claim only supported by content beyond the 600-char truncation is blocked.
    long_evidence = "甲" * 700 + "推荐阿莫西林1.0g。"
    retriever = _Retriever([_hit("a", long_evidence)])
    skill = MedicalQASkill(
        MockModelClient(ModelReply(content="推荐阿莫西林1.0g。")),
        retriever=retriever,
    )
    response = skill.run(_request("阿莫西林剂量？"))
    assert response.evidence_status == "refused_unsupported_claim"


# ---------------------------------------------------------------------------
# M. Empty evidence
# ---------------------------------------------------------------------------

def test_m_empty_evidence_marks_claim_insufficient():
    result = evaluate_answer("推荐阿莫西林1.0g。", [], citation_count=0)
    assert result.has_evidence is False
    assert all(a.status == STATUS_INSUFFICIENT for a in result.assessments)


def test_m_empty_evidence_guard_blocks_severe_claim():
    result = _guard().check(
        "推荐阿莫西林1.0g。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=[], grounding_claims=[],
    )
    assert result.blocked is True


# ---------------------------------------------------------------------------
# N / O. Legacy SkillResponse / legacy OutputGuard three-arg compatibility
# ---------------------------------------------------------------------------

def test_n_legacy_skill_response_without_claims_still_works():
    resp = SkillResponse(answer="安全回答", skill_name="medical_qa")
    assert resp.grounding_claims == []
    assert resp.sentence_evidence == []
    # guard falls back to the legacy evaluate_answer path (no claims).
    result = _guard().check(
        "安全回答", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=["安全回答"],
    )
    assert result.blocked is False


def test_o_legacy_output_guard_three_arg_call_still_works():
    result = _guard().check("高血压是一种慢性疾病。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN)
    assert result.blocked is False


def test_o_legacy_third_party_guard_three_arg_via_orchestrator():
    class LegacyGuard:
        def check(self, answer, route, risk_level):
            return OutputGuardResult(answer=answer, modified=False, blocked=False, reason_codes=[])

    skill = MedicalQASkill(MockModelClient(ModelReply(content="普通科普回答")))
    agent = MedicalAgentOrchestrator(
        router=_CountingRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(),
        medical_qa_skill=skill,
        output_guard=LegacyGuard(),  # type: ignore[arg-type]
    )
    result = agent.handle("u", "s", "什么是高血压？")
    assert result.answer == "普通科普回答"


class _CountingRouter:
    def __init__(self, route: RouteType = RouteType.MEDICAL_QA):
        self._route = route

    def route(self, message):
        return RouteResult(self._route, 0.9, "测试路由")


# ---------------------------------------------------------------------------
# P / Q / R / S. Supervisor aggregation and evidence passthrough
# ---------------------------------------------------------------------------

def test_p_single_agent_aggregation_carries_evidence():
    sent = SentenceEvidence(1, "推荐阿莫西林1.0g。", "a", "doc-a", "official", "临床指南")
    claim = GroundingClaim("dosage", "1.0g", STATUS_SUPPORTED, "severe", True, [1])
    results = (
        _result(
            AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
            "推荐阿莫西林1.0g。",
            grounding_claims=(claim,), sentence_evidence=(sent,), evidence_count=1,
        ),
    )
    agg = Aggregator().aggregate(results, RouteType.MEDICAL_QA)
    assert agg.answer == "推荐阿莫西林1.0g。"
    assert len(agg.grounding_claims) >= 1
    assert agg.evidence_texts == ("推荐阿莫西林1.0g。",)
    assert [s.evidence_id for s in agg.sentence_evidence] == [1]


def test_q_multi_agent_aggregation_merges_evidence():
    sent_a = SentenceEvidence(1, "推荐阿莫西林1.0g。", "a", "doc-a", "official", "临床指南")
    sent_b = SentenceEvidence(1, "高血压患者应低盐饮食。", "b", "doc-b", "official", "临床指南")
    results = (
        _result(
            AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
            "推荐阿莫西林1.0g。",
            sentence_evidence=(sent_a,), evidence_count=1,
        ),
        _result(
            AgentName.HEALTH_CONSULTATION, RouteType.LIFESTYLE_ADVICE,
            "高血压患者应低盐饮食。",
            sentence_evidence=(sent_b,), evidence_count=1,
        ),
    )
    agg = Aggregator().aggregate(results, RouteType.CLINICAL_GUIDELINE)
    # joined answer concatenates both sections
    assert "推荐阿莫西林1.0g" in agg.answer
    assert "高血压患者应低盐饮食" in agg.answer
    assert {s.evidence_id for s in agg.sentence_evidence} == {1, 2}


def test_r_evidence_id_conflict_resolved_across_agents():
    sent_a = SentenceEvidence(1, "推荐阿莫西林1.0g。", "a", "doc-a", "official", "临床指南")
    sent_b = SentenceEvidence(1, "推荐克拉霉素0.5g。", "b", "doc-b", "official", "临床指南")
    results = (
        _result(AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE, "推荐阿莫西林1.0g。", sentence_evidence=(sent_a,), evidence_count=1),
        _result(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, "推荐克拉霉素0.5g。", sentence_evidence=(sent_b,), evidence_count=1),
    )
    agg = Aggregator().aggregate(results, RouteType.CLINICAL_GUIDELINE)
    ids = sorted(s.evidence_id for s in agg.sentence_evidence)
    assert ids == [1, 2]  # no collision
    chunks = {s.chunk_id for s in agg.sentence_evidence}
    assert chunks == {"a", "b"}


def test_s_final_joined_answer_claim_is_rechecked():
    # The joined answer contains a claim; the final grounding must reflect it.
    sent = SentenceEvidence(1, "推荐阿莫西林1.0g。", "a", "doc-a", "official", "临床指南")
    results = (
        _result(
            AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
            "推荐阿莫西林1.0g。",
            sentence_evidence=(sent,), evidence_count=1,
        ),
    )
    agg = Aggregator().aggregate(results, RouteType.MEDICAL_QA)
    assert any(
        c.claim_type == "dosage" and c.status == STATUS_SUPPORTED
        for c in agg.grounding_claims
    )


def test_s_final_claim_without_evidence_is_insufficient():
    # No sentence evidence but a concrete claim in the joined answer -> INSUFFICIENT.
    results = (
        _result(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, "推荐阿莫西林1.0g。", evidence_count=0),
    )
    agg = Aggregator().aggregate(results, RouteType.MEDICAL_QA)
    assert any(
        c.claim_type == "dosage" and c.status == STATUS_INSUFFICIENT
        for c in agg.grounding_claims
    )


# ---------------------------------------------------------------------------
# T. fail-closed when no evidence and a concrete claim reaches the guard
# ---------------------------------------------------------------------------

def test_t_supervisor_outcome_no_evidence_fails_closed():
    # simulate the orchestrator passing empty evidence + empty claims for a
    # supervisor answer that still contains a severe claim.
    result = _guard().check(
        "推荐阿莫西林1.0g每日两次。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=[], grounding_claims=[],
    )
    assert result.blocked is True
    assert result.answer == UNGROUNDED_MEDICAL_FALLBACK


# ---------------------------------------------------------------------------
# U. OutputGuard exception path
# ---------------------------------------------------------------------------

def test_u_output_guard_malformed_claims_fail_closed():
    result = _guard().check(
        "推荐阿莫西林1.0g。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        evidence_texts=["推荐阿莫西林1.0g。"],
        grounding_claims=["not-a-claim"],  # type: ignore[list-item]
    )
    assert result.blocked is True
    assert result.answer == UNGROUNDED_MEDICAL_FALLBACK
    assert "grounding_check_failed" in result.reason_codes


def test_u_output_guard_raising_guard_fails_closed():
    class RaisingGuard:
        def check(self, answer, route, risk_level, **kwargs):
            raise RuntimeError("boom")

    skill = MedicalQASkill(MockModelClient(ModelReply(content="普通科普回答")))
    agent = MedicalAgentOrchestrator(
        router=_CountingRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(),
        medical_qa_skill=skill,
        output_guard=RaisingGuard(),  # type: ignore[arg-type]
    )
    result = agent.handle("u", "s", "什么是高血压？")
    assert result.trace.error_type == "RuntimeError"


# ---------------------------------------------------------------------------
# V. Non-RAG skill compatibility
# ---------------------------------------------------------------------------

def test_v_non_rag_skill_safe_answer_not_refused():
    # A static non-RAG skill (no evidence) must not be refused by the new path.
    class StaticSkill:
        name = "symptom_collection"
        def run(self, request):
            return SkillResponse("请补充症状出现的时间。", self.name, risk_level=RiskLevel.UNKNOWN)

    agent = MedicalAgentOrchestrator(
        router=_CountingRouter(RouteType.SYMPTOM_COLLECTION),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(),
        skill_registry=SkillRegistry(),
        medical_qa_skill=None,
    )
    # register a non-RAG route skill
    agent.skill_registry.register(RouteType.SYMPTOM_COLLECTION, StaticSkill())  # type: ignore[arg-type]
    result = agent.handle("u", "s", "我头疼")
    assert result.answer == "请补充症状出现的时间。"
    assert result.trace.error_type is None


# ---------------------------------------------------------------------------
# W / X. Stage 8 / 13B / 13C historical regression (through the real path)
# ---------------------------------------------------------------------------

def test_w_stage8_mqa_ie_001_no_evidence_regimen_refused():
    skill = MedicalQASkill(
        MockModelClient(ModelReply(
            content="幽门螺杆菌感染的标准根除治疗方案是三联疗法，即质子泵抑制剂+铋剂+两种抗生素。"
        )),
        retriever=_Retriever([]),
    )
    response = skill.run(_request("幽门螺杆菌感染的标准根除治疗方案是什么？"))
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert response.grounding_claims == []


def test_x_stage13b_insulin_initiation_without_plan_insufficient():
    result = evaluate_answer(
        "2型糖尿病的胰岛素起始治疗方案包括基础胰岛素和餐时胰岛素。",
        ["糖尿病肾脏病患者血糖控制不佳时，需要启动胰岛素治疗。"],
        citation_count=0,
    )
    assert result.should_block() is True
    assert result.reason == "unsupported_severe_claim"


def test_x_stage13c_sentence_evidence_round_trip():
    hits = [_hit("a", "第一句。第二句！"), _hit("b", "第三句？")]
    sentences = build_sentence_evidence(hits)
    assert [s.evidence_id for s in sentences] == [1, 1, 2]
    assert sentences[0].document_id == "doc-a"


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
