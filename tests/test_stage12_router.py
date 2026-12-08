# -*- coding: utf-8 -*-
"""Stage 12 hybrid-router tests: deterministic layer (R1/R2/R3), decision
source, and negative/boundary guards.

No model / network / GPU. Pure unit tests of the deterministic rules and the
router's decision-source plumbing.
"""
from __future__ import annotations

import pytest

from agent.model_client import MockModelClient, ModelReply
from agent.router import (
    LLMMedicalRouter,
    RuleBasedMedicalRouter,
    correct_document_citation_route,
    correct_knowledge_question_route,
    correct_treatment_query_route,
    deterministic_route,
)
from agent.schemas import RouteResult, RouteType


def _route_json(route="medical_qa", confidence=0.9, reason_code="general_medical_knowledge"):
    import json
    return json.dumps({"route": route, "confidence": confidence, "reason_code": reason_code}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# deterministic_route (pre-LLM layer)
# ---------------------------------------------------------------------------

def test_deterministic_knowledge_question_routes_medical_qa():
    for q in ("什么是优质蛋白质？", "高血压患者每日食盐和钠摄入量的建议值是多少？",
              "沙库巴曲缬沙坦的推荐起始剂量是多少？", "SGLT2抑制剂在心衰预防中有什么作用？"):
        result = deterministic_route(q)
        assert result is not None and result.route == RouteType.MEDICAL_QA
        assert result.decision_source == "rule"


def test_deterministic_doc_citation_with_content_intent_routes_clinical():
    for q in (
        "《慢性乙型肝炎防治指南（2022年版）》如何表述慢性HBV感染自然史分期与抗病毒治疗适应证的关系？",
        "《中国糖尿病肾脏病防治指南（2021年版）》在治疗部分重点关注什么方向？",
        "《儿童肺炎支原体肺炎诊疗指南（2025年版）》列出的大环内酯类抗菌药物包括哪些品种？",
    ):
        result = deterministic_route(q)
        assert result is not None and result.route == RouteType.CLINICAL_GUIDELINE


def test_deterministic_doc_definition_question_is_not_forced_clinical():
    # "如何定义X" is a definition question, not a document-content inquiry.
    assert deterministic_route("《中国糖尿病肾脏病防治指南（2021年版）》如何定义糖尿病肾脏病（DKD）？") is None


def test_deterministic_clinical_treatment_signals():
    for q in ("肺结核的标准抗结核化疗方案是什么？", "结直肠癌筛查应从几岁开始、采用什么方法？"):
        result = deterministic_route(q)
        assert result is not None and result.route == RouteType.CLINICAL_GUIDELINE


def test_deterministic_lifestyle_signals():
    for q in ("糖尿病患者的主食应如何安排？", "高血压患者戒烟有哪些具体建议？", "生酮饮食对癫痫的治疗效果如何？"):
        result = deterministic_route(q)
        assert result is not None and result.route == RouteType.LIFESTYLE_ADVICE


def test_deterministic_non_medical_and_icd():
    assert deterministic_route("什么是Python？").route == RouteType.NON_MEDICAL
    assert deterministic_route("帮我查一下ICD-10编码").route == RouteType.ICD10_LOOKUP


def test_deterministic_symptom_report_is_deferred():
    # A genuine symptom report must NOT be force-routed to medical_qa.
    assert deterministic_route("最近三天胸痛、出汗、呼吸困难怎么办？") is None
    assert deterministic_route("我最近总是头疼，帮我看看") is None


def test_deterministic_ambiguous_question_is_deferred():
    # No high-confidence signal -> defer to LLM.
    assert deterministic_route("布洛芬有什么注意事项？") is None


# ---------------------------------------------------------------------------
# Hybrid router: rules short-circuit the LLM
# ---------------------------------------------------------------------------

def test_hybrid_rule_hit_does_not_call_llm():
    client = MockModelClient(ModelReply(content=_route_json()))
    result = LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("什么是高血压？")
    assert result.route == RouteType.MEDICAL_QA
    assert result.decision_source == "rule"
    assert len(client.requests) == 0


def test_hybrid_deferred_question_calls_llm_and_records_source():
    client = MockModelClient(ModelReply(content=_route_json("symptom_collection", 0.9, "symptom_description")))
    result = LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("我最近总是头疼")
    assert result.route == RouteType.SYMPTOM_COLLECTION
    assert result.decision_source == "llm"
    assert len(client.requests) == 1


def test_hybrid_parse_failure_records_fallback_source():
    client = MockModelClient(ModelReply(content="不是JSON"))
    result = LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("布洛芬有什么注意事项？")
    assert result.decision_source == "fallback"
    assert result.fallback_triggered


# ---------------------------------------------------------------------------
# Post-LLM correction functions (safety net) set decision_source
# ---------------------------------------------------------------------------

def test_correct_document_citation_bidirectional_medical_qa_to_clinical():
    q = "《中国糖尿病肾脏病防治指南（2021年版）》在治疗部分重点关注什么方向？"
    result = correct_document_citation_route(q, RouteResult(RouteType.MEDICAL_QA, 0.8, "x", False, "llm"))
    assert result.route == RouteType.CLINICAL_GUIDELINE
    assert result.decision_source == "rule_correction"


def test_correct_document_citation_keeps_definition_question():
    q = "《中国糖尿病肾脏病防治指南（2021年版）》如何定义糖尿病肾脏病（DKD）？"
    result = correct_document_citation_route(q, RouteResult(RouteType.MEDICAL_QA, 0.8, "x", False, "llm"))
    assert result.route == RouteType.MEDICAL_QA
    assert result.decision_source == "llm"


def test_correct_knowledge_question_sets_rule_correction():
    q = "肌少症的主要风险因素有哪些？"
    result = correct_knowledge_question_route(q, RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "x", False, "llm"))
    assert result.route == RouteType.MEDICAL_QA
    assert result.decision_source == "rule_correction"


def test_correct_treatment_query_sets_rule_correction():
    q = "幽门螺杆菌感染的标准根除治疗方案是什么？"
    result = correct_treatment_query_route(q, RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "x", False, "llm"))
    assert result.route == RouteType.MEDICAL_QA
    assert result.decision_source == "rule_correction"


# ---------------------------------------------------------------------------
# R3: medication rule narrowed (no "药物"/"剂量")
# ---------------------------------------------------------------------------

def test_rule_router_dose_without_drug_is_not_medication():
    result = RuleBasedMedicalRouter().route("高血压的推荐剂量是多少？")
    assert result.route != RouteType.MEDICATION_INFO


def test_rule_router_specific_drug_usage_is_medication():
    for q in ("布洛芬有什么不良反应？", "阿莫西林和什么药有相互作用？", "这个药的说明书怎么看？"):
        result = RuleBasedMedicalRouter().route(q)
        assert result.route == RouteType.MEDICATION_INFO


def test_rule_router_drug_category_knowledge_is_not_medication():
    # "涉及哪些药物类别" (no 药物/剂量 trigger now) must not be medication_info.
    result = RuleBasedMedicalRouter().route("《指南》涉及哪些抗病毒药物类别？")
    assert result.route != RouteType.MEDICATION_INFO


# ---------------------------------------------------------------------------
# RouteResult decision_source is serializable and backward-compatible
# ---------------------------------------------------------------------------

def test_route_result_decision_source_defaults_empty():
    result = RouteResult(RouteType.MEDICAL_QA, 0.8, "x")
    assert result.decision_source == ""
    assert result.to_dict()["decision_source"] == ""


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
