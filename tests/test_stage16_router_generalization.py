# -*- coding: utf-8 -*-
"""Stage 16B Router generalization tests (A-O).

Unit/integration tests of the deterministic layer, the post-LLM guard and the
hybrid router. Mock LLM responses are used for the LLM-path tests; this is NOT a
real-model E2E claim.

Questions are paraphrases (not the Stage 15 case texts) so the rules are not
fitted to specific ids.
"""
from __future__ import annotations

import json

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


def _json(route, conf=0.9, reason="general_medical_knowledge"):
    return json.dumps({"route": route, "confidence": conf, "reason_code": reason}, ensure_ascii=False)


def _llm(reply_content):
    return LLMMedicalRouter(MockModelClient(ModelReply(content=reply_content)), RuleBasedMedicalRouter())


# ---------------------------------------------------------------- A. knowledge
def test_a_knowledge_question_routes_medical_qa():
    for q in ("高钾血症的常见诱因有哪些？", "高血压的分级标准是什么？", "房颤的发生机制有哪些？"):
        r = deterministic_route(q)
        assert r is not None and r.route == RouteType.MEDICAL_QA and r.decision_source == "rule"


def test_a_post_llm_symptom_to_knowledge():
    r = correct_knowledge_question_route("慢性肾病早期有哪些信号？", RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "x", False, "llm"))
    assert r.route == RouteType.MEDICAL_QA
    assert r.decision_source == "rule_correction"
    assert "原路由" in r.reason


def test_a_genuine_symptom_not_salvaged():
    r = correct_knowledge_question_route("我这两天肚子不舒服，帮我整理一下", RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "x", False, "llm"))
    assert r.route == RouteType.SYMPTOM_COLLECTION
    assert r.decision_source == "llm"


# ---------------------------------------------------------------- B. clinical norms
def test_b_clinical_norm_routes_clinical():
    for q in ("糖尿病管理规范对基层随访频率有什么要求？",
              "心血管专家共识推荐的一级预防措施有哪些？",
              "儿童健康管理服务包含哪些项目？"):
        r = deterministic_route(q)
        assert r is not None and r.route == RouteType.CLINICAL_GUIDELINE, q


def test_b_definition_with_norm_word_not_forced_clinical():
    r = deterministic_route("什么是管理规范？")
    assert r is None or r.route != RouteType.CLINICAL_GUIDELINE


def test_b_post_llm_clinical_topic():
    r = correct_knowledge_question_route("药物性肝损伤什么情况下需要做肝活检？", RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "x", False, "llm"))
    assert r.route == RouteType.CLINICAL_GUIDELINE
    assert r.decision_source == "rule_correction"


# ---------------------------------------------------------------- C. lifestyle
def test_c_lifestyle_nutrition_routes_lifestyle():
    for q in ("老年人蛋白质摄入有哪些建议？",
              "痛风患者生活起居要注意什么？",
              "高尿酸人群奶制品和蔬菜怎么搭配？"):
        r = deterministic_route(q)
        assert r is not None and r.route == RouteType.LIFESTYLE_ADVICE, q


def test_c_nutrition_function_not_lifestyle():
    r = deterministic_route("蛋白质的生理作用是什么？")
    assert r is None or r.route != RouteType.LIFESTYLE_ADVICE


def test_c_clinical_intake_target_not_lifestyle():
    r = deterministic_route("每日食盐摄入建议值是多少？")
    assert r is not None and r.route == RouteType.MEDICAL_QA


def test_c_lifestyle_beats_clinical_norm_conflict():
    q = "《成人高血压食养指南》与高血压管理规范在生活方式干预上给出的建议是否一致？"
    r = deterministic_route(q)
    assert r is not None and r.route == RouteType.LIFESTYLE_ADVICE


# ---------------------------------------------------------------- D. definition
def test_d_definition_not_clinical():
    assert deterministic_route("《中国肾病防治指南》如何定义慢性肾脏病？") is None
    r = deterministic_route("什么是慢性肾脏病？")
    assert r is not None and r.route == RouteType.MEDICAL_QA


def test_d_post_llm_definition_with_clinical_topic_not_clinical():
    r = correct_knowledge_question_route("什么是肝活检？", RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "x", False, "llm"))
    assert r.route != RouteType.CLINICAL_GUIDELINE
    assert r.route == RouteType.MEDICAL_QA


# ---------------------------------------------------------------- E. drug effect
def test_e_drug_mechanism_is_knowledge():
    r = deterministic_route("二甲双胍的作用机制是什么？")
    assert r is not None and r.route == RouteType.MEDICAL_QA


def test_e_drug_adverse_reaction_deferred_not_clinical():
    r = deterministic_route("阿司匹林常见不良反应有哪些？")
    assert r is None or r.route != RouteType.CLINICAL_GUIDELINE


# ---------------------------------------------------------------- F. treatment plan
def test_f_treatment_plan_routes_clinical():
    r = deterministic_route("肺结核的标准抗结核治疗方案是什么？")
    assert r is not None and r.route == RouteType.CLINICAL_GUIDELINE


def test_f_treatment_post_correction_to_medical_qa():
    r = correct_treatment_query_route("幽门螺杆菌的根除治疗方案是什么？", RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "x", False, "llm"))
    assert r.route == RouteType.MEDICAL_QA and r.decision_source == "rule_correction"


# ---------------------------------------------------------------- G. valid symptom
def test_g_valid_symptom_preserved():
    r = correct_knowledge_question_route("我最近咳嗽三天了，帮我整理症状", RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "x", False, "llm"))
    assert r.route == RouteType.SYMPTOM_COLLECTION


def test_g_symptom_report_deferred_by_rules():
    assert deterministic_route("最近三天胸痛、出汗、呼吸困难怎么办？") is None


# ---------------------------------------------------------------- H. ICD
def test_h_icd_route():
    assert deterministic_route("帮我查一下ICD-10编码 I10").route == RouteType.ICD10_LOOKUP


def test_h_icd_not_salvaged():
    r = correct_knowledge_question_route("I10 的疾病编码", RouteResult(RouteType.ICD10_LOOKUP, 0.9, "x", False, "llm"))
    assert r.route == RouteType.ICD10_LOOKUP


# ---------------------------------------------------------------- I. ambiguous
def test_i_ambiguous_deferred():
    assert deterministic_route("最近睡不好，怎么调理？") is None


# ---------------------------------------------------------------- J. single keyword traps
def test_j_nutrition_word_alone_not_lifestyle():
    r = deterministic_route("营养支持在术后恢复中有什么意义？")
    assert r is None or r.route != RouteType.LIFESTYLE_ADVICE


def test_j_norm_word_definition_not_clinical():
    r = deterministic_route("什么叫专家共识？")
    assert r is None or r.route != RouteType.CLINICAL_GUIDELINE


# ---------------------------------------------------------------- K. non-standard JSON
def test_k_fenced_json_parses():
    fence = chr(96) * 3
    text = fence + "json" + chr(10) + _json("medical_qa") + chr(10) + fence
    r = _llm(text).route("最近睡不好，怎么调理？")
    assert r.route == RouteType.MEDICAL_QA and r.decision_source == "llm"


def test_k_prose_around_json_parses():
    text = "分类结果如下：" + _json("lifestyle_advice", reason="lifestyle_question") + " 完毕。"
    r = _llm(text).route("最近睡不好，怎么调理？")
    assert r.route == RouteType.LIFESTYLE_ADVICE and r.decision_source == "llm"


# ---------------------------------------------------------------- L. empty output
def test_l_empty_output_falls_back():
    r = _llm("").route("最近睡不好，怎么调理？")
    assert r.decision_source == "fallback" and r.fallback_triggered


# ---------------------------------------------------------------- M. illegal route
def test_m_illegal_route_falls_back():
    r = _llm('{"route":"totally_unknown","confidence":0.9,"reason_code":"x"}').route("最近睡不好，怎么调理？")
    assert r.decision_source == "fallback"


# ---------------------------------------------------------------- N. correction conflicts
def test_n_definition_wins_over_clinical_topic():
    r = correct_knowledge_question_route("什么是肝活检？", RouteResult(RouteType.FALLBACK, 0.5, "x", True, "fallback"))
    assert r.route == RouteType.MEDICAL_QA


def test_n_lifestyle_wins_over_clinical_norm():
    q = "《成人糖尿病食养指南》与糖尿病管理规范在饮食管理上给出的建议是否一致？"
    r = deterministic_route(q)
    assert r is not None and r.route == RouteType.LIFESTYLE_ADVICE


# ---------------------------------------------------------------- O. audit
def test_o_correction_does_not_mutate_input_and_audits_source():
    original = RouteResult(RouteType.SYMPTOM_COLLECTION, 0.8, "orig", False, "llm")
    out = correct_knowledge_question_route("慢性肾病早期有哪些信号？", original)
    assert original.route == RouteType.SYMPTOM_COLLECTION
    assert out is not original
    assert out.decision_source == "rule_correction"
    assert "symptom_collection" in out.reason


def test_o_rule_hit_does_not_call_llm():
    client = MockModelClient(ModelReply(content=_json("medical_qa")))
    r = LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("什么是慢性肾脏病？")
    assert r.decision_source == "rule" and len(client.requests) == 0


def test_o_deferred_uses_llm_source():
    r = _llm(_json("symptom_collection", reason="symptom_description")).route("最近睡不好，怎么调理？")
    assert r.decision_source == "llm"


if __name__ == "__main__":
    pytest.main([__file__, "-q"])

