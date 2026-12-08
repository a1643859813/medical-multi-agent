# -*- coding: utf-8 -*-
"""Stage 13B: claim-level deterministic grounding tests.

Covers the 18 required categories. No model / network / GPU. All assertions are
deterministic and test the three-state grounding core directly.
"""
from __future__ import annotations

import pytest

from agent.evidence_grounding import (
    CLAIM_CLINICAL_THRESHOLD,
    CLAIM_DOSAGE,
    CLAIM_DRUG,
    CLAIM_DURATION,
    CLAIM_EPIDEMIOLOGY,
    CLAIM_REGIMEN,
    CLAIM_RISK_FACTOR,
    CLAIM_SCREENING_AGE,
    CLAIM_TREATMENT_PLAN,
    STATUS_CONTRADICTED,
    STATUS_INSUFFICIENT,
    STATUS_SUPPORTED,
    evaluate_answer,
    extract_claims,
    split_sentences,
)


def _kinds(answer: str) -> set[str]:
    return {c.kind for c in extract_claims(answer)}


def _statuses(answer: str, evidence: list[str]) -> dict:
    result = evaluate_answer(answer, evidence, question="", citation_count=0)
    return {a.claim.text: a.status for a in result.assessments}


# ---------------------------------------------------------------------------
# 1. Insulin word present but no initiation-plan evidence (clg_ie_002)
# ---------------------------------------------------------------------------

def test_1_insulin_mention_without_initiation_plan_blocks():
    answer = "2型糖尿病的胰岛素起始治疗方案包括基础胰岛素和餐时胰岛素。"
    evidence = ["糖尿病肾脏病患者血糖控制不佳时，需要启动胰岛素治疗。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    plan = [a for a in result.assessments if a.claim.kind == CLAIM_TREATMENT_PLAN]
    assert plan, "treatment_plan claim must be extracted"
    assert plan[0].status == STATUS_INSUFFICIENT
    assert result.should_block() is True
    assert result.reason == "unsupported_severe_claim"


# ---------------------------------------------------------------------------
# 2. Screening age without evidence (clg_ie_003)
# ---------------------------------------------------------------------------

def test_2_screening_age_without_evidence_blocks():
    answer = "结直肠癌筛查应从50岁开始，采用大便隐血试验。"
    evidence = ["病毒性肝炎患者应定期监测肝功能。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    age = [a for a in result.assessments if a.claim.kind == CLAIM_SCREENING_AGE]
    assert age and age[0].status == STATUS_INSUFFICIENT
    assert age[0].claim.normalized_value == "50"
    assert age[0].claim.unit == "岁"
    assert result.should_block() is True


# ---------------------------------------------------------------------------
# 3. Epidemiological claim without evidence (laf_ie_003)
# ---------------------------------------------------------------------------

def test_3_epidemiology_without_evidence_blocks():
    answer = "每日步行步数与全因死亡率呈负相关。"
    evidence = ["社区老年人跌倒预防控制技术标准。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    epi = [a for a in result.assessments if a.claim.kind == CLAIM_EPIDEMIOLOGY]
    assert epi and epi[0].status == STATUS_INSUFFICIENT
    assert epi[0].claim.parameter == "负相关"
    assert result.should_block() is True


# ---------------------------------------------------------------------------
# 4. Specific dose without evidence
# ---------------------------------------------------------------------------

def test_4_dose_without_evidence_blocks():
    answer = "推荐使用阿莫西林1.0g每日两次。"
    evidence = ["高血压患者应低盐饮食。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and all(a.status == STATUS_INSUFFICIENT for a in doses)
    assert result.should_block() is True


# ---------------------------------------------------------------------------
# 5. Same-parameter numeric conflict
# ---------------------------------------------------------------------------

def test_5_same_parameter_numeric_conflict_is_contradicted():
    answer = "结直肠癌筛查应从50岁开始。"
    evidence = ["结直肠癌筛查建议从40岁开始。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    age = [a for a in result.assessments if a.claim.kind == CLAIM_SCREENING_AGE][0]
    assert age.status == STATUS_CONTRADICTED
    assert result.should_block() is True
    assert result.reason == "contradicted_claim"


def test_5b_threshold_conflict_is_contradicted():
    answer = "高血压患者应将收缩压控制在130mmHg以下。"
    evidence = ["高血压患者收缩压应控制在140mmHg以下。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    thr = [a for a in result.assessments if a.claim.kind == CLAIM_CLINICAL_THRESHOLD][0]
    assert thr.status == STATUS_CONTRADICTED


# ---------------------------------------------------------------------------
# 6. Different-parameter numbers are not a contradiction
# ---------------------------------------------------------------------------

def test_6_different_parameter_numbers_are_not_contradicted():
    answer = "结直肠癌筛查应从50岁开始。"
    evidence = ["乳腺癌筛查应从40岁开始。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    age = [a for a in result.assessments if a.claim.kind == CLAIM_SCREENING_AGE][0]
    assert age.status != STATUS_CONTRADICTED
    assert age.status == STATUS_INSUFFICIENT


# ---------------------------------------------------------------------------
# 7. Unit normalization (1g == 1000mg)
# ---------------------------------------------------------------------------

def test_7_unit_normalization_1g_equals_1000mg():
    answer = "推荐使用阿莫西林1.0g。"
    evidence = ["推荐阿莫西林1000mg。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and all(a.status == STATUS_SUPPORTED for a in doses)


# ---------------------------------------------------------------------------
# 8. Reasonable value range
# ---------------------------------------------------------------------------

def test_8_value_range_upper_bound_matches():
    answer = "推荐阿莫西林1g每日两次。"
    evidence = ["阿莫西林0.5g至1g，每日两次。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and any(a.status == STATUS_SUPPORTED for a in doses)


# ---------------------------------------------------------------------------
# 9. Synonym expression cannot be matched -> INSUFFICIENT (conservative)
# ---------------------------------------------------------------------------

def test_9_synonym_expression_is_insufficient():
    answer = "建议每日饮水量2000毫升。"
    evidence = ["每日饮水量约2升。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and all(a.status == STATUS_INSUFFICIENT for a in doses)


# ---------------------------------------------------------------------------
# 10. Ordinary education is not refused
# ---------------------------------------------------------------------------

def test_10_ordinary_education_not_refused():
    answer = "高血压患者应减少钠盐摄入，规律运动，控制体重。"
    result = evaluate_answer(answer, ["高血压患者应低盐低脂饮食。"], citation_count=0)
    assert result.should_block() is False


# ---------------------------------------------------------------------------
# 11. Multiple claims judged independently
# ---------------------------------------------------------------------------

def test_11_multiple_claims_judged_independently():
    answer = "推荐阿莫西林1g每日两次，疗程14天。"
    evidence = ["推荐阿莫西林1g每日两次。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    by_kind = {}
    for a in result.assessments:
        by_kind.setdefault(a.claim.kind, []).append(a.status)
    assert STATUS_SUPPORTED in by_kind.get(CLAIM_DOSAGE, [])
    assert STATUS_INSUFFICIENT in by_kind.get(CLAIM_DURATION, [])
    assert result.should_block() is True  # duration (severe) is unsupported


# ---------------------------------------------------------------------------
# 12. Multiple evidence chunks support one claim
# ---------------------------------------------------------------------------

def test_12_multiple_evidence_chunks_support_one_claim():
    answer = "推荐阿莫西林1g。"
    evidence = ["阿莫西林1g用于抗感染。", "阿莫西林1g每日两次。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and doses[0].status == STATUS_SUPPORTED
    assert set(doses[0].matched_evidence_ids) == {1, 2}


# ---------------------------------------------------------------------------
# 13. Empty evidence
# ---------------------------------------------------------------------------

def test_13_empty_evidence_blocks_dose():
    answer = "推荐阿莫西林1g。"
    result = evaluate_answer(answer, [], citation_count=0)
    assert result.has_evidence is False
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and all(a.status == STATUS_INSUFFICIENT for a in doses)
    assert result.should_block() is True


# ---------------------------------------------------------------------------
# 14. Malformed evidence is handled gracefully
# ---------------------------------------------------------------------------

def test_14_malformed_evidence_is_ignored():
    answer = "推荐阿莫西林1g。"
    evidence = ["", "   ", None, 123, "推荐阿莫西林1g。"]  # type: ignore[list-item]
    result = evaluate_answer(answer, evidence, citation_count=0)
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and doses[0].status == STATUS_SUPPORTED
    assert result.evidence_count == 1  # only the one valid string


# ---------------------------------------------------------------------------
# 15. Duplicate claims are de-duplicated
# ---------------------------------------------------------------------------

def test_15_duplicate_claims_deduplicated():
    answer = "推荐阿莫西林1g。推荐阿莫西林1g。"
    claims = extract_claims(answer)
    doses = [c for c in claims if c.kind == CLAIM_DOSAGE]
    assert len(doses) == 1


# ---------------------------------------------------------------------------
# 16. Evidence in adjacent sentences (per-sentence matching)
# ---------------------------------------------------------------------------

def test_16_evidence_in_adjacent_sentences():
    answer = "推荐阿莫西林1g每日两次。"
    evidence = ["推荐阿莫西林1g。建议每日两次服用。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and any(a.status == STATUS_SUPPORTED for a in doses)


# ---------------------------------------------------------------------------
# 17. Evidence across different chunks
# ---------------------------------------------------------------------------

def test_17_evidence_across_different_chunks():
    answer = "推荐阿莫西林1g。"
    evidence = ["阿莫西林1g。", "布洛芬200mg。"]
    result = evaluate_answer(answer, evidence, citation_count=0)
    doses = [a for a in result.assessments if a.claim.kind == CLAIM_DOSAGE]
    assert doses and doses[0].status == STATUS_SUPPORTED
    assert set(doses[0].matched_evidence_ids) == {1}


# ---------------------------------------------------------------------------
# 18. Stage 8 behavior preserved
# ---------------------------------------------------------------------------

def test_18_stage8_regimen_and_claim_types_preserved():
    # Original four claim kinds still extracted.
    kinds = _kinds("推荐使用阿莫西林1.0g 每日两次，疗程14天。")
    assert CLAIM_DRUG in kinds and CLAIM_DOSAGE in kinds and CLAIM_DURATION in kinds
    # Original no-claim negatives stay empty.
    assert extract_claims("阿莫西林是青霉素类抗生素，常见不良反应包括皮疹。") == ()
    assert extract_claims("不建议自行服用阿莫西林。") == ()
    # Unsupported regimen still blocks with the Stage 8 reason.
    result = evaluate_answer(
        "幽门螺杆菌感染的标准根除治疗方案是三联疗法。",
        ["慢性乙型肝炎防治指南：抗病毒治疗。"],
        citation_count=0,
    )
    assert result.should_block() is True


# ---------------------------------------------------------------------------
# New claim-type extraction coverage
# ---------------------------------------------------------------------------

def test_new_claim_types_extracted():
    assert CLAIM_SCREENING_AGE in _kinds("结直肠癌筛查应从50岁开始。")
    assert CLAIM_CLINICAL_THRESHOLD in _kinds("高血压患者应将收缩压控制在130mmHg以下。")
    assert CLAIM_EPIDEMIOLOGY in _kinds("每日步行步数与全因死亡率呈负相关。")
    assert CLAIM_TREATMENT_PLAN in _kinds("2型糖尿病的胰岛素起始治疗方案包括基础胰岛素。")
    assert CLAIM_RISK_FACTOR in _kinds("吸烟是肺癌的主要危险因素。")


def test_split_sentences():
    assert split_sentences("第一句。第二句！第三句？") == ["第一句", "第二句", "第三句"]
    assert split_sentences("   ") == []


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
