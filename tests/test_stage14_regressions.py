# -*- coding: utf-8 -*-
"""Stage 14 regression tests: drug-list grounding, multi-Agent evidence passthrough,
and planner reliability. No model / network / GPU."""
from __future__ import annotations

import json

import pytest

from agent.evidence_grounding import (
    CLAIM_DOSAGE,
    CLAIM_DRUG,
    CLAIM_REGIMEN,
    CLAIM_TREATMENT_PLAN,
    DRUG_CONTEXT_DIRECTIVE,
    DRUG_CONTEXT_LIST,
    STATUS_CONTRADICTED,
    STATUS_INSUFFICIENT,
    STATUS_SUPPORTED,
    evaluate_answer,
    extract_claims,
)
from agent.model_client import MockModelClient, ModelReply
from agent.rag_context import SentenceEvidence
from agent.schemas import (
    GroundingClaim,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
)
from agent.supervisor.complexity_gate import ComplexityDecision
from agent.supervisor.contracts import (
    AgentName,
    FocusCode,
    SubTask,
    SubTaskResult,
    SupervisorMode,
    SupervisorPlan,
)
from agent.supervisor.executor import Supervisor
from agent.supervisor.planner import SupervisorPlanner


# ===========================================================================
# Grounding: drug name vs dose / regimen / treatment
# ===========================================================================

LIST_ANSWER = "大环内酯类抗菌药物包括阿奇霉素、克拉霉素、红霉素、罗红霉素、乙酰麦迪霉素和乙酰吉他霉素等。"
LIST_EVIDENCE = "1.大环内酯类抗菌药物 包括阿奇霉素、克拉霉素、红霉素、罗红霉素、乙酰麦迪霉素和乙酰吉他霉素等。"


def test_drug_list_with_evidence_passes():
    result = evaluate_answer(LIST_ANSWER, [LIST_EVIDENCE], question="大环内酯类包括哪些品种？", citation_count=1)
    assert result.should_block() is False
    drug_claims = [a for a in result.assessments if a.claim.kind == CLAIM_DRUG]
    assert drug_claims and all(a.status == STATUS_SUPPORTED for a in drug_claims)
    assert all(a.claim.parameter == DRUG_CONTEXT_LIST for a in drug_claims)


def test_drug_name_without_evidence_is_blocked():
    result = evaluate_answer("建议使用阿莫西林治疗。", ["高血压患者应低盐饮食。"], question="阿莫西林怎么用？", citation_count=1)
    assert result.should_block() is True
    assert any(a.status == STATUS_INSUFFICIENT for a in result.assessments if a.claim.kind == CLAIM_DRUG)


def test_drug_name_present_but_dose_without_evidence_still_blocks():
    # The drug name is listed in evidence, but the dose is not -> the severe
    # dosage claim must still block (safety rule unchanged).
    answer = "推荐使用阿莫西林1.0g每日两次。"
    evidence = ["大环内酯类抗菌药物包括阿奇霉素、克拉霉素、红霉素。"]
    result = evaluate_answer(answer, evidence, question="阿莫西林剂量？", citation_count=1)
    dose = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert dose and all(a.status == STATUS_INSUFFICIENT for a in dose)
    assert result.should_block() is True


def test_directive_drug_still_requires_directive_evidence():
    # A treatment recommendation whose drug appears only in a list sentence
    # (no directive marker) must NOT be treated as supported.
    answer = "建议使用阿莫西林进行根除治疗。"
    evidence = ["常用抗菌药物包括阿莫西林、克拉霉素。"]
    result = evaluate_answer(answer, evidence, question="根除治疗方案？", citation_count=1)
    drug = [a for a in result.assessments if a.claim.kind == CLAIM_DRUG]
    assert drug and drug[0].claim.parameter == DRUG_CONTEXT_DIRECTIVE
    assert drug[0].status == STATUS_INSUFFICIENT


def test_treatment_plan_with_evidence_passes():
    answer = "高血压的起始治疗方案包括生活方式干预。"
    evidence = ["高血压患者的起始治疗方案包括生活方式干预，必要时加用降压药。"]
    result = evaluate_answer(answer, evidence, question="起始治疗方案？", citation_count=1)
    plan = [a for a in result.assessments if a.claim.kind == CLAIM_TREATMENT_PLAN]
    assert plan and plan[0].status == STATUS_SUPPORTED
    assert result.should_block() is False


def test_treatment_plan_without_evidence_still_blocks():
    answer = "2型糖尿病的胰岛素起始治疗方案包括基础胰岛素和餐时胰岛素。"
    evidence = ["糖尿病肾脏病患者血糖控制不佳时，需要启动胰岛素治疗。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    assert result.should_block() is True
    assert result.reason == "unsupported_severe_claim"


def test_contradicted_status_not_regressed():
    answer = "结直肠癌筛查应从50岁开始。"
    evidence = ["结直肠癌筛查建议从40岁开始。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    age = [a for a in result.assessments if a.claim.kind == "screening_age"][0]
    assert age.status == STATUS_CONTRADICTED
    assert result.reason == "contradicted_claim"


def test_insufficient_status_not_regressed():
    answer = "每日步行步数与全因死亡率呈负相关。"
    result = evaluate_answer(answer, ["社区老年人跌倒预防控制技术标准。"], citation_count=0)
    epi = [a for a in result.assessments if a.claim.kind == "epidemiology"]
    assert epi and epi[0].status == STATUS_INSUFFICIENT


def test_definition_and_negation_still_yield_no_drug_claim():
    assert extract_claims("阿莫西林是青霉素类抗生素，常见不良反应包括皮疹。") == ()
    assert extract_claims("不建议自行服用阿莫西林。") == ()


# ===========================================================================
# Multi-Agent: executor must preserve structured evidence into the aggregator
# ===========================================================================


class _StubSkill:
    def __init__(self, response: SkillResponse) -> None:
        self._response = response
        self.name = response.skill_name

    def run(self, request):
        return self._response


class _StubRegistry:
    def __init__(self, mapping):
        self._mapping = mapping

    def get(self, route):
        return self._mapping.get(route)

    def has(self, route):
        return route in self._mapping

    def registered_routes(self):
        return list(self._mapping)


class _StubGate:
    def decide(self, message, route_hint):
        return ComplexityDecision(
            is_complex=True,
            matched_rule="stub",
            required_agents=(AgentName.HEALTH_CONSULTATION, AgentName.MEDICAL_RESEARCH),
            required_routes=(RouteType.MEDICAL_QA, RouteType.CLINICAL_GUIDELINE),
        )


class _StubPlanner:
    def plan(self, message, decision):
        return SupervisorPlan(
            mode=SupervisorMode.MULTI,
            primary_route=RouteType.MEDICAL_QA,
            subtasks=(
                SubTask("t1", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, FocusCode.HEALTH_QA, False),
                SubTask("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE, FocusCode.EVIDENCE_SUMMARY, True),
            ),
            source="llm",
        )


def _sentence(eid, chunk_id, doc_id, text):
    return SentenceEvidence(eid, text, chunk_id, doc_id, "official", "临床指南")


def test_executor_preserves_evidence_into_aggregator():
    from agent.supervisor.aggregator import Aggregator

    qa_resp = SkillResponse(
        answer="建议控制食盐摄入。", skill_name="medical_qa",
        metadata={"retrieved_count": 1},
        grounding_claims=[GroundingClaim("dosage", "3.0g", STATUS_SUPPORTED, "severe", True, [1])],
        sentence_evidence=[_sentence(1, "c1", "d1", "每日食盐摄入量<3.0 g")],
    )
    clg_resp = SkillResponse(
        answer="指南建议限制钠盐。", skill_name="clinical_guideline",
        metadata={"retrieved_count": 1},
        sentence_evidence=[_sentence(1, "c2", "d2", "指南建议限制钠盐摄入")],
    )
    registry = _StubRegistry({RouteType.MEDICAL_QA: _StubSkill(qa_resp), RouteType.CLINICAL_GUIDELINE: _StubSkill(clg_resp)})
    captured = {}
    real = Aggregator()

    class _CapturingAggregator(Aggregator):
        def aggregate(self, results, primary_route):
            captured["results"] = results
            return super().aggregate(results, primary_route)

    supervisor = Supervisor(_StubGate(), _StubPlanner(), registry, aggregator=_CapturingAggregator())
    base = SkillRequest("高血压饮食要注意什么", "u", "s", RouteResult(RouteType.MEDICAL_QA, 0.9, "t"), [], SafetyResult(True, RiskLevel.UNKNOWN))
    outcome = supervisor.run("高血压饮食要注意什么", RouteType.MEDICAL_QA, base, SafetyResult(True, RiskLevel.UNKNOWN), [])
    assert outcome.mode is SupervisorMode.MULTI
    results = captured["results"]
    # The core Stage 14 bug: evidence must survive the executor reconstruction.
    assert all(len(r.sentence_evidence) > 0 for r in results)
    assert any(len(r.grounding_claims) > 0 for r in results)
    # Final grounding ran and merged evidence is available.
    assert len(outcome.evidence_texts) >= 2
    assert len(outcome.sentence_evidence) >= 2


def test_multi_agent_evidence_ids_are_unique_across_agents():
    from agent.supervisor.aggregator import Aggregator

    def result(agent, route, sent):
        return SubTaskResult(
            task=SubTask(f"t-{agent.value}", agent, route, FocusCode.HEALTH_QA, True),
            answer="文", risk_level=RiskLevel.UNKNOWN, evidence_count=1, citations=(),
            elapsed_ms=0.0, sentence_evidence=(sent,),
        )

    a = result(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, _sentence(1, "c1", "d1", "每日食盐<3.0 g"))
    b = result(AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE, _sentence(1, "c2", "d2", "每日磷<1 000 mg"))
    agg = Aggregator().aggregate((a, b), RouteType.MEDICAL_QA)
    ids = sorted(s.evidence_id for s in agg.sentence_evidence)
    assert ids == [1, 2]  # collision resolved
    assert {s.chunk_id for s in agg.sentence_evidence} == {"c1", "c2"}


def test_multi_agent_supported_and_unsupported_claims_judged_independently():
    from agent.supervisor.aggregator import Aggregator

    sent = _sentence(1, "c1", "d1", "每日食盐摄入量<3.0 g")
    res = SubTaskResult(
        task=SubTask("t1", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, FocusCode.HEALTH_QA, True),
        answer="每日食盐摄入量<3.0 g，疗程14天。",
        risk_level=RiskLevel.UNKNOWN, evidence_count=1, citations=(), elapsed_ms=0.0,
        sentence_evidence=(sent,),
    )
    agg = Aggregator().aggregate((res,), RouteType.MEDICAL_QA)
    statuses = {c.claim_type: c.status for c in agg.grounding_claims}
    assert STATUS_SUPPORTED in statuses.values()
    assert STATUS_INSUFFICIENT in statuses.values()


def test_multi_agent_citation_ids_align_with_evidence():
    from agent.supervisor.aggregator import Aggregator

    sent = _sentence(1, "c1", "d1", "每日食盐摄入量<3.0 g")
    res = SubTaskResult(
        task=SubTask("t1", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, FocusCode.HEALTH_QA, True),
        answer="每日食盐摄入量<3.0 g。", risk_level=RiskLevel.UNKNOWN, evidence_count=1,
        citations=(), elapsed_ms=0.0, sentence_evidence=(sent,),
    )
    agg = Aggregator().aggregate((res,), RouteType.MEDICAL_QA)
    assert len(agg.evidence_texts) >= 1
    for claim in agg.grounding_claims:
        for eid in claim.matched_evidence_ids:
            assert 1 <= eid <= len(agg.evidence_texts)


# ===========================================================================
# Planner reliability
# ===========================================================================


def _decision():
    return ComplexityDecision(
        is_complex=True,
        matched_rule="symptom+research",
        required_agents=(AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH, AgentName.HEALTH_CONSULTATION),
        required_routes=(RouteType.SYMPTOM_COLLECTION, RouteType.CLINICAL_GUIDELINE, RouteType.LIFESTYLE_ADVICE),
    )


def _valid_payload():
    return {
        "mode": "multi",
        "primary_route": "clinical_guideline",
        "subtasks": [
            {"task_id": "t1", "agent": "symptom_risk", "route": "symptom_collection", "focus_code": "symptom_organisation", "evidence_required": False},
            {"task_id": "t2", "agent": "medical_research", "route": "clinical_guideline", "focus_code": "evidence_summary", "evidence_required": True},
            {"task_id": "t3", "agent": "health_consultation", "route": "lifestyle_advice", "focus_code": "lifestyle_context", "evidence_required": True},
        ],
    }


def _plan_with(reply_content: str):
    client = MockModelClient(ModelReply(content=reply_content))
    planner = SupervisorPlanner(client)
    return planner.plan("我最近头晕，高血压指南和饮食怎么说？", _decision()), client


def test_planner_plain_json():
    plan, _ = _plan_with(json.dumps(_valid_payload(), ensure_ascii=False))
    assert plan is not None and plan.source == "llm"


def test_planner_markdown_fenced_json():
    plan, _ = _plan_with("```json\n" + json.dumps(_valid_payload(), ensure_ascii=False) + "\n```")
    assert plan is not None and plan.source == "llm"


def test_planner_json_surrounded_by_prose():
    text = "这是我的规划：" + json.dumps(_valid_payload(), ensure_ascii=False) + " 以上。"
    plan, _ = _plan_with(text)
    assert plan is not None and plan.source == "llm"


def test_planner_missing_field_uses_deterministic_fallback():
    payload = _valid_payload()
    payload.pop("primary_route")
    plan, client = _plan_with(json.dumps(payload, ensure_ascii=False))
    assert plan is not None and plan.source == "deterministic_fallback"


def test_planner_illegal_skill_uses_deterministic_fallback():
    payload = _valid_payload()
    payload["subtasks"][0]["route"] = "medical_qa"  # not allowed for symptom_risk
    plan, _ = _plan_with(json.dumps(payload, ensure_ascii=False))
    assert plan is not None and plan.source == "deterministic_fallback"


def test_planner_illegal_parameter_uses_deterministic_fallback():
    payload = _valid_payload()
    payload["subtasks"][0]["evidence_required"] = "yes"  # must be bool
    plan, _ = _plan_with(json.dumps(payload, ensure_ascii=False))
    assert plan is not None and plan.source == "deterministic_fallback"


def test_planner_no_retry_makes_single_model_call_or_deterministic():
    # Parse failure: exactly one model call is made (bounded), then a safe
    # deterministic fallback is used. No unbounded retry.
    plan, client = _plan_with("完全不是 JSON")
    assert len(client.requests) == 1
    assert plan is not None and plan.source == "deterministic_fallback"


def test_planner_coverage_gap_repaired_into_multi():
    # Model omits the SYMPTOM_RISK agent -> coverage error -> repaired from gate.
    payload = {
        "mode": "multi",
        "primary_route": "clinical_guideline",
        "subtasks": [
            {"task_id": "t1", "agent": "medical_research", "route": "clinical_guideline", "focus_code": "evidence_summary", "evidence_required": True},
            {"task_id": "t2", "agent": "health_consultation", "route": "lifestyle_advice", "focus_code": "lifestyle_context", "evidence_required": True},
        ],
    }
    plan, _ = _plan_with(json.dumps(payload, ensure_ascii=False))
    assert plan is not None and plan.source == "deterministic_fallback"
    assert {t.agent for t in plan.subtasks} == {AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH, AgentName.HEALTH_CONSULTATION}


def test_planner_multi_route_agents_accepted_when_agents_covered():
    # multi_02 shape: gate pins 4 routes over 2 agents; the model covers both
    # agents with one route each -> accepted (route-level over-strictness removed).
    decision = ComplexityDecision(
        is_complex=True,
        matched_rule="symptom+risk",
        required_agents=(AgentName.SYMPTOM_RISK, AgentName.HEALTH_CONSULTATION),
        required_routes=(RouteType.SYMPTOM_COLLECTION, RouteType.RISK_TRIAGE, RouteType.MEDICATION_INFO, RouteType.LIFESTYLE_ADVICE),
        risk_required=True,
    )
    payload = {
        "mode": "multi",
        "primary_route": "risk_triage",
        "subtasks": [
            {"task_id": "t1", "agent": "symptom_risk", "route": "risk_triage", "focus_code": "risk_triage", "evidence_required": True},
            {"task_id": "t2", "agent": "health_consultation", "route": "lifestyle_advice", "focus_code": "lifestyle_context", "evidence_required": True},
        ],
    }
    plan = SupervisorPlanner(MockModelClient(ModelReply(content=json.dumps(payload, ensure_ascii=False)))).plan("x", decision)
    assert plan is not None and plan.source == "llm"


def test_planner_missing_risk_path_is_never_repaired():
    # risk_required but no RISK_TRIAGE route -> strict rejection (None).
    decision = ComplexityDecision(
        is_complex=True,
        matched_rule="symptom+risk",
        required_agents=(AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH),
        required_routes=(RouteType.RISK_TRIAGE, RouteType.CLINICAL_GUIDELINE),
        risk_required=True,
    )
    payload = {
        "mode": "multi",
        "primary_route": "clinical_guideline",
        "subtasks": [
            {"task_id": "t1", "agent": "symptom_risk", "route": "symptom_collection", "focus_code": "symptom_organisation", "evidence_required": False},
            {"task_id": "t2", "agent": "medical_research", "route": "clinical_guideline", "focus_code": "evidence_summary", "evidence_required": True},
        ],
    }
    plan = SupervisorPlanner(MockModelClient(ModelReply(content=json.dumps(payload, ensure_ascii=False)))).plan("x", decision)
    assert plan is None


# ===========================================================================
# OutputGuard: citation URLs must not be mistaken for model repetition
# ===========================================================================


def test_long_citation_urls_do_not_trigger_repetitive_block():
    from agent.output_guard import MedicalOutputGuard

    url = "https://www.nhc.gov.cn/" + "a1b2c3d4" * 40
    answer = "大环内酯类抗菌药物包括阿奇霉素、克拉霉素、红霉素。\n\n参考资料：\n[1] 指南｜机构｜2025｜" + url
    res = MedicalOutputGuard().check(answer, RouteType.CLINICAL_GUIDELINE, RiskLevel.UNKNOWN)
    assert "repetitive_answer" not in res.reason_codes
    assert res.blocked is False


def test_genuinely_repetitive_body_still_blocked():
    from agent.output_guard import MedicalOutputGuard

    body = "阿莫西林" * 100
    res = MedicalOutputGuard().check(body, RouteType.MEDICAL_QA, RiskLevel.UNKNOWN)
    assert "repetitive_answer" in res.reason_codes
    assert res.blocked is True


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
