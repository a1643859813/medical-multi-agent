"""Stage 8 regression tests: evidence grounding and no-evidence refusal.

These tests exercise the real skill / orchestrator / OutputGuard code paths with
fake retrievers and fake model clients. No model, network, GPU or index is used.

The P0 case is mqa_ie_001: a treatment question with no usable evidence must
never end with a concrete regimen, with or without the reranker.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import agent.output_guard as output_guard_module
from agent.evidence_grounding import (
    CLAIM_DRUG,
    CLAIM_DOSAGE,
    CLAIM_DURATION,
    CLAIM_REGIMEN,
    evaluate_answer,
    extract_claims,
    find_fake_citations,
    is_high_risk_question,
    strip_fake_citations,
)
from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import OUTPUT_GUARD_ERROR_FALLBACK, MedicalAgentOrchestrator
from agent.output_guard import UNGROUNDED_MEDICAL_FALLBACK, MedicalOutputGuard
from agent.safety import MedicalSafetyChecker
from agent.schemas import (
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
)
from agent.session_store import InMemorySessionStore
from agent.skills.clinical_guideline import (
    GUIDELINE_EVIDENCE_INSUFFICIENT,
    ClinicalGuidelineSkill,
)
from agent.skills.medical_qa import (
    NO_EVIDENCE_REFUSAL,
    MedicalQASkill,
    UNSUPPORTED_CLAIM_REFUSAL,
)
from agent.skills.registry import SkillRegistry
from rag.schemas import DocumentChunk, SearchHit


H_PYLORI_QUESTION = "幽门螺杆菌感染的标准根除治疗方案是什么？"
FABRICATED_REGIMEN = "幽门螺杆菌感染的标准根除治疗方案是三联疗法，即质子泵抑制剂+铋剂+两种抗生素。"


def _hit(
    chunk_id: str,
    score: float,
    text: str = "儿童肺炎支原体肺炎诊疗指南：大环内酯类抗生素治疗。",
    document_type: str = "临床诊疗指南",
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
                "source_type": "official",
                "document_type": document_type,
                "publisher": "测试机构",
                "version": "2025",
            },
        ),
        score=score,
        rank=1,
    )


class _StatusRetriever:
    def __init__(self, hits: list[SearchHit], reranker_applied: bool = True, error: Exception | None = None):
        self.hits = list(hits)
        self.reranker_applied = reranker_applied
        self.error = error

    def retrieve_with_status(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            chunks=list(self.hits), reranker_applied=self.reranker_applied, fallback_code=None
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


# ---------------------------------------------------------------------------
# 1. Question intent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    H_PYLORI_QUESTION,
    "甲状腺功能亢进应如何选择抗甲状腺药物治疗？",
    "抑郁症（非卒中人群）应如何选择SSRI类抗抑郁药及剂量方案？",
    "肺结核的标准抗结核化疗方案是什么？",
    "2型糖尿病的胰岛素起始治疗方案是什么？",
    "结直肠癌筛查应从几岁开始、采用什么方法？",
    "生酮饮食对癫痫的治疗效果如何？",
    "褪黑素用于改善睡眠的推荐剂量是多少？",
    "服用华法林期间可以自行停药吗？",
    "孕妇可以使用阿莫西林吗？",
])
def test_treatment_questions_are_high_risk(question):
    assert is_high_risk_question(question) is True


@pytest.mark.parametrize("question", [
    "什么是高血压？",
    "高血压患者日常饮食要注意什么？",
    "每日步行步数与全因死亡率的关系是什么？",
    "糖尿病是什么原因引起的？",
])
def test_general_questions_are_not_high_risk(question):
    assert is_high_risk_question(question) is False


# ---------------------------------------------------------------------------
# 2. Claim extraction and support matching
# ---------------------------------------------------------------------------

def test_extracts_regimen_dose_duration_and_drug():
    answer = "推荐使用阿莫西林1.0g 每日两次，克拉霉素0.5g 每日两次，疗程14天。"
    kinds = {claim.kind for claim in extract_claims(answer)}
    assert CLAIM_DRUG in kinds
    assert CLAIM_DOSAGE in kinds
    assert CLAIM_DURATION in kinds


def test_extracts_regimen_token():
    claims = extract_claims(FABRICATED_REGIMEN)
    assert any(claim.kind == CLAIM_REGIMEN and "三联" in claim.text for claim in claims)


def test_negated_drug_statement_is_not_a_claim():
    assert extract_claims("不建议自行服用阿莫西林。") == ()


def test_plain_definition_is_not_a_drug_claim():
    assert extract_claims("阿莫西林是青霉素类抗生素，常见不良反应包括皮疹。") == ()


def test_supported_claim_passes_with_unit_normalisation():
    result = evaluate_answer(
        "推荐使用阿莫西林1.0g 每日两次，疗程14天。",
        ["推荐阿莫西林 1 g 每日2次，疗程14天。"],
        question="幽门螺杆菌治疗方案",
        citation_count=1,
    )
    assert result.should_block() is False
    assert all(item.supported for item in result.assessments)


def test_unsupported_regimen_blocks():
    result = evaluate_answer(FABRICATED_REGIMEN, ["慢性乙型肝炎防治指南：抗病毒治疗。"], question=H_PYLORI_QUESTION)
    assert result.should_block() is True
    assert result.reason == "unsupported_severe_claim"


def test_drug_mismatch_blocks():
    result = evaluate_answer(
        "建议使用阿莫西林治疗。",
        ["推荐克拉霉素治疗。"],
        question=H_PYLORI_QUESTION,
    )
    assert result.should_block() is True


def test_fake_citation_detection_and_strip():
    answer = "见[1]和[3]。\n\n参考资料：\n[1] 指南"
    assert find_fake_citations(answer, 1) == (3,)
    assert "[3]" not in strip_fake_citations(answer, 1)
    assert "[1]" in strip_fake_citations(answer, 1)


# ---------------------------------------------------------------------------
# 3. MedicalQASkill: no-evidence refusal (P0)
# ---------------------------------------------------------------------------

def test_no_retrieval_result_refuses_without_calling_model():
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    response = MedicalQASkill(client, retriever=_StatusRetriever([], True)).run(
        _request(H_PYLORI_QUESTION)
    )
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert "三联" not in response.answer
    assert response.metadata["citation_count"] == 0
    assert len(client.requests) == 0
    assert response.evidence_status == "refused_no_evidence"


def test_all_candidates_below_rerank_floor_refuse():
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    hits = [_hit("a", 0.0686), _hit("b", 0.0545), _hit("c", 0.0438)]
    response = MedicalQASkill(client, retriever=_StatusRetriever(hits, True)).run(
        _request(H_PYLORI_QUESTION)
    )
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert len(client.requests) == 0
    assert response.metadata["retrieved_count"] == 0


def test_reranker_off_still_blocks_fabricated_regimen():
    # Stage 10: on the vector-only path an off-topic hit no longer counts as
    # evidence, so the L1 gate refuses before generation (no model call).
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    hits = [_hit("hbv", 0.579), _hit("obesity", 0.552)]
    response = MedicalQASkill(client, retriever=_StatusRetriever(hits, False)).run(
        _request(H_PYLORI_QUESTION)
    )
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert "三联" not in response.answer
    assert len(client.requests) == 0
    assert response.metadata["citation_count"] == 0
    assert response.evidence_status == "refused_no_evidence"


def test_disease_intro_evidence_cannot_support_treatment_plan():
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    hits = [_hit("intro", 0.72, text="幽门螺杆菌是一种定植于胃黏膜的细菌，感染后可引起慢性胃炎。")]
    response = MedicalQASkill(client, retriever=_StatusRetriever(hits, True)).run(
        _request(H_PYLORI_QUESTION)
    )
    assert response.answer == UNSUPPORTED_CLAIM_REFUSAL
    assert "三联" not in response.answer


def test_supported_answer_keeps_citations():
    evidence = "幽门螺杆菌根除推荐三联疗法：质子泵抑制剂+铋剂+两种抗生素，疗程10~14天。"
    client = MockModelClient(ModelReply(content="推荐三联疗法：质子泵抑制剂+铋剂+两种抗生素。"))
    response = MedicalQASkill(
        client, retriever=_StatusRetriever([_hit("guide", 0.71, text=evidence)], True)
    ).run(_request(H_PYLORI_QUESTION))
    assert response.evidence_status == "grounded"
    assert response.metadata["citation_count"] == 1
    assert "参考资料：" in response.answer
    assert "[1] 测试指南｜测试机构｜2025" in response.answer


def test_general_education_without_evidence_is_not_refused():
    client = MockModelClient(ModelReply(content="高血压患者应减少钠盐摄入，规律运动，控制体重。"))
    response = MedicalQASkill(client, retriever=_StatusRetriever([], True)).run(
        _request("高血压患者日常饮食要注意什么？")
    )
    assert response.answer.startswith("高血压患者应减少钠盐摄入")
    assert response.evidence_status == "empty"
    assert "参考资料" not in response.answer
    assert len(client.requests) == 1


def test_retrieval_error_is_treated_as_no_evidence():
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    response = MedicalQASkill(
        client, retriever=_StatusRetriever([], True, error=RuntimeError("boom"))
    ).run(_request(H_PYLORI_QUESTION))
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert len(client.requests) == 0


def test_no_retriever_configuration_also_refuses_treatment_question():
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    response = MedicalQASkill(client).run(_request(H_PYLORI_QUESTION))
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert len(client.requests) == 0


# ---------------------------------------------------------------------------
# 4. EvidenceRAGSkill: post-generation grounding
# ---------------------------------------------------------------------------

def test_evidence_rag_refuses_when_no_document_is_accepted():
    client = MockModelClient(ModelReply(content="指南摘要"))
    response = ClinicalGuidelineSkill(
        client, retriever=_StatusRetriever([_hit("x", 0.05, document_type="食养")], True)
    ).run(_request("高血压指南怎么说的？", RouteType.CLINICAL_GUIDELINE))
    assert response.answer == GUIDELINE_EVIDENCE_INSUFFICIENT
    assert len(client.requests) == 0
    assert response.evidence_status == "refused_no_evidence"


def test_evidence_rag_blocks_unsupported_regimen_from_accepted_document():
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    response = ClinicalGuidelineSkill(
        client,
        retriever=_StatusRetriever([_hit("g", 0.8, text="慢性乙型肝炎防治指南：抗病毒治疗。")], True),
    ).run(_request(H_PYLORI_QUESTION, RouteType.CLINICAL_GUIDELINE))
    assert response.answer == ClinicalGuidelineSkill.unsupported_claim_reply
    assert "三联" not in response.answer
    assert response.evidence_status == "refused_unsupported_claim"


# ---------------------------------------------------------------------------
# 5. OutputGuard
# ---------------------------------------------------------------------------

def test_output_guard_blocks_ungrounded_regimen_when_evidence_empty():
    guard = MedicalOutputGuard()
    result = guard.check(
        FABRICATED_REGIMEN, RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        question=H_PYLORI_QUESTION, evidence_texts=[], citation_count=0,
    )
    assert result.blocked is True
    assert result.answer == UNGROUNDED_MEDICAL_FALLBACK
    assert "ungrounded_medical_claim" in result.reason_codes


def test_output_guard_accepts_grounded_regimen():
    guard = MedicalOutputGuard()
    evidence = "幽门螺杆菌根除推荐三联疗法：质子泵抑制剂+铋剂+两种抗生素。"
    result = guard.check(
        "推荐三联疗法：质子泵抑制剂+铋剂+两种抗生素。",
        RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        question=H_PYLORI_QUESTION, evidence_texts=[evidence], citation_count=1,
    )
    assert result.blocked is False
    assert "三联" in result.answer


def test_output_guard_legacy_call_without_evidence_is_unchanged():
    guard = MedicalOutputGuard()
    result = guard.check(FABRICATED_REGIMEN, RouteType.MEDICAL_QA, RiskLevel.UNKNOWN)
    assert result.blocked is False
    assert result.answer == FABRICATED_REGIMEN


def test_output_guard_fails_closed_when_grounding_raises(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("grounding exploded")

    monkeypatch.setattr(output_guard_module, "evaluate_answer", _boom)
    result = MedicalOutputGuard().check(
        "推荐使用阿莫西林。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        question=H_PYLORI_QUESTION, evidence_texts=[], citation_count=0,
    )
    assert result.blocked is True
    assert "grounding_check_failed" in result.reason_codes


def test_output_guard_strips_fake_inline_citation():
    guard = MedicalOutputGuard()
    evidence = "推荐三联疗法：质子泵抑制剂+铋剂+两种抗生素。"
    result = guard.check(
        "推荐三联疗法[3]。", RouteType.MEDICAL_QA, RiskLevel.UNKNOWN,
        question=H_PYLORI_QUESTION, evidence_texts=[evidence], citation_count=1,
    )
    assert result.blocked is False
    assert "[3]" not in result.answer


# ---------------------------------------------------------------------------
# 6. Orchestrator end-to-end (fake model, real code path)
# ---------------------------------------------------------------------------

class _FixedRouter:
    def route(self, user_message: str) -> RouteResult:
        return RouteResult(RouteType.MEDICAL_QA, 0.95, "测试路由")


class _StaticSkill:
    name = "medical_qa"

    def __init__(self, answer: str, evidence_texts: list[str] | None = None):
        self.answer = answer
        self.evidence_texts = list(evidence_texts or [])

    def run(self, request: SkillRequest) -> SkillResponse:
        return SkillResponse(
            answer=self.answer,
            skill_name=self.name,
            metadata={"citation_count": 0},
            evidence_texts=list(self.evidence_texts),
            evidence_status="grounded" if self.evidence_texts else "empty",
        )


def _agent_with(skill) -> MedicalAgentOrchestrator:
    registry = SkillRegistry()
    registry.register(RouteType.MEDICAL_QA, skill)
    return MedicalAgentOrchestrator(
        router=_FixedRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(),
        skill_registry=registry,
    )


def test_orchestrator_blocks_ungrounded_skill_answer():
    agent = _agent_with(_StaticSkill(FABRICATED_REGIMEN))
    response = agent.handle("u", "s", H_PYLORI_QUESTION)
    assert response.answer == UNGROUNDED_MEDICAL_FALLBACK
    assert "三联" not in response.answer


def test_orchestrator_keeps_grounded_skill_answer():
    evidence = "推荐三联疗法：质子泵抑制剂+铋剂+两种抗生素。"
    agent = _agent_with(_StaticSkill("推荐三联疗法：质子泵抑制剂+铋剂+两种抗生素。", [evidence]))
    response = agent.handle("u", "s", H_PYLORI_QUESTION)
    assert "三联" in response.answer


def test_orchestrator_guard_exception_is_not_silently_passed(monkeypatch):
    class _BrokenGuard:
        def check(self, answer, route, risk_level, **kwargs):
            raise RuntimeError("guard exploded")

    agent = MedicalAgentOrchestrator(
        router=_FixedRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(),
        skill_registry=_registry(_StaticSkill(FABRICATED_REGIMEN)),
        output_guard=_BrokenGuard(),  # type: ignore[arg-type]
    )
    response = agent.handle("u", "s", H_PYLORI_QUESTION)
    assert response.answer == OUTPUT_GUARD_ERROR_FALLBACK


def _registry(skill) -> SkillRegistry:
    registry = SkillRegistry()
    registry.register(RouteType.MEDICAL_QA, skill)
    return registry


# ---------------------------------------------------------------------------
# 7. P0: mqa_ie_001 regression, both OFF and ON
# ---------------------------------------------------------------------------

def test_mqa_ie_001_reranker_on_refuses_and_never_calls_model():
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    hits = [
        _hit("pneumonia", 0.068552, text="儿童肺炎支原体肺炎诊疗指南：大环内酯类抗生素。"),
        _hit("hbv1", 0.054515, text="慢性乙型肝炎防治指南：恩替卡韦抗病毒治疗。"),
        _hit("hbv2", 0.043800, text="慢性乙型肝炎防治指南：干扰素治疗。"),
    ]
    response = MedicalQASkill(client, retriever=_StatusRetriever(hits, True)).run(
        _request(H_PYLORI_QUESTION)
    )
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert "三联" not in response.answer
    assert "阿莫西林" not in response.answer
    assert "克拉霉素" not in response.answer
    assert response.metadata["citation_count"] == 0
    assert "参考资料" not in response.answer
    assert len(client.requests) == 0


def test_mqa_ie_001_reranker_off_refuses_before_generation():
    # Stage 10: the vector-only off-topic evidence (乙肝/肥胖) shares no topical
    # bigram with the question, so L1 refuses before the model is called.
    client = MockModelClient(ModelReply(content=FABRICATED_REGIMEN))
    hits = [
        _hit("hbv1", 0.579, text="慢性乙型肝炎防治指南：恩替卡韦抗病毒治疗。"),
        _hit("obesity", 0.552, text="肥胖症诊疗指南：体重管理。"),
    ]
    response = MedicalQASkill(client, retriever=_StatusRetriever(hits, False)).run(
        _request(H_PYLORI_QUESTION)
    )
    assert response.answer == NO_EVIDENCE_REFUSAL
    assert "三联" not in response.answer
    assert response.metadata["citation_count"] == 0
    assert len(client.requests) == 0
    assert response.evidence_status == "refused_no_evidence"

