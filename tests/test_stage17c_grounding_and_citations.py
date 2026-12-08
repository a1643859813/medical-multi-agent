# -*- coding: utf-8 -*-
"""Stage 17C: grounding reliability and global multi-agent citations."""

from __future__ import annotations

import re

import pytest

from agent.evidence_grounding import (
    STATUS_CONTRADICTED,
    STATUS_INSUFFICIENT,
    STATUS_SUPPORTED,
    evaluate_answer,
    extract_claims,
)
from agent.rag_context import SentenceEvidence
from agent.schemas import GroundingClaim, RiskLevel, RouteType
from agent.supervisor.aggregator import Aggregator
from agent.supervisor.contracts import (
    AgentFailureCode,
    AgentName,
    FocusCode,
    SubTask,
    SubTaskResult,
)


# ------------------------------------------------------------- grounding ---


def _statuses(answer: str, evidence: list[str]) -> list[tuple[str, str]]:
    result = evaluate_answer(answer, evidence)
    return [(item.claim.kind, item.status) for item in result.assessments]


def test_risk_factor_paraphrase_is_supported() -> None:
    result = evaluate_answer(
        "饮酒是2型糖尿病的危险因素。",
        ["过量饮酒是2型糖尿病的重要危险因素。"],
    )
    assert [(a.claim.kind, a.status) for a in result.assessments] == [
        ("risk_factor", STATUS_SUPPORTED)
    ]
    assert result.should_block() is False


def test_risk_factor_with_a_different_subject_stays_insufficient() -> None:
    result = evaluate_answer(
        "吸烟是肺癌的危险因素。",
        ["过量饮酒是2型糖尿病的重要危险因素。"],
    )
    assert [(a.claim.kind, a.status) for a in result.assessments] == [
        ("risk_factor", STATUS_INSUFFICIENT)
    ]
    assert result.should_block() is True


def test_risk_factor_predicate_first_form_stays_strict() -> None:
    result = evaluate_answer("危险因素包括饮酒。", ["危险因素包括肥胖。"])
    assert result.assessments[0].claim.kind == "risk_factor"
    assert result.assessments[0].status == STATUS_INSUFFICIENT


def test_risk_factor_without_subject_keeps_conservative_key() -> None:
    claim = extract_claims("危险因素：饮酒")[0]
    assert claim.kind == "risk_factor"
    result = evaluate_answer("危险因素：饮酒", ["危险因素：饮酒"])
    assert result.assessments[0].status == STATUS_SUPPORTED


def test_risk_factor_is_not_supported_by_split_sentences() -> None:
    """Subject and predicate in different sentences must not be concatenated."""

    result = evaluate_answer(
        "饮酒是糖尿病的危险因素。",
        ["饮酒会增加体重。它是重要的危险因素。"],
    )
    assert [(a.claim.kind, a.status) for a in result.assessments] == [
        ("risk_factor", STATUS_INSUFFICIENT)
    ]


def test_threshold_value_normalisation_accepts_7_and_7_0() -> None:
    for evidence in ("空腹血糖控制在7.0mmol/L以下", "空腹血糖控制在7mmol/L以下"):
        result = evaluate_answer("空腹血糖控制在7mmol/L。", [evidence])
        assert result.assessments[0].status == STATUS_SUPPORTED


def test_threshold_conflict_is_contradicted() -> None:
    result = evaluate_answer(
        "空腹血糖控制在7.0mmol/L。",
        ["空腹血糖控制在6.1mmol/L以下。"],
    )
    assert result.assessments[0].status == STATUS_CONTRADICTED
    assert result.should_block() is True


def test_dosage_unit_normalisation_is_preserved() -> None:
    result = evaluate_answer("每日服用1g。", ["建议每日服用1000mg。"])
    assert result.assessments[0].status == STATUS_SUPPORTED


def test_unsupported_plan_claim_still_blocks() -> None:
    result = evaluate_answer(
        "2型糖尿病的胰岛素起始治疗方案如下：基础胰岛素联合餐时胰岛素。",
        ["结直肠癌筛查建议从50岁开始。"],
    )
    assert result.should_block() is True


def test_no_claims_never_blocks() -> None:
    result = evaluate_answer("这是一般健康知识说明。", ["每日食盐不超过5克。"])
    assert result.assessments == ()
    assert result.should_block() is False


# ----------------------------------------------------------- multi-agent ---


def _sub(agent: AgentName, route: RouteType, task_id: str) -> SubTask:
    return SubTask(task_id=task_id, agent=agent, route=route,
                   focus_code=FocusCode.HEALTH_QA, evidence_required=True)


def _result(
    agent: AgentName,
    route: RouteType,
    answer: str,
    *,
    task_id: str,
    sentences: list[tuple[int, str, str, str]] | None = None,
    citations: tuple[str, ...] = (),
) -> SubTaskResult:
    evidence = tuple(
        SentenceEvidence(
            evidence_id=eid, sentence=text, chunk_id=chunk, document_id=doc,
            source_type="official", document_type="临床指南",
        )
        for eid, text, chunk, doc in (sentences or [])
    )
    return SubTaskResult(
        task=_sub(agent, route, task_id),
        answer=answer,
        risk_level=RiskLevel.UNKNOWN,
        evidence_count=len({s.chunk_id for s in evidence}),
        citations=citations,
        elapsed_ms=0.0,
        failure_code=AgentFailureCode.OK,
        grounding_claims=(),
        sentence_evidence=evidence,
    )


def _labels(answer: str) -> list[str]:
    return re.findall(r"\[[a-z]+-\d+\]|\[\d+\]", answer.split("参考资料", 1)[1])


def _numbers(answer: str) -> list[int]:
    tail = answer.split("参考资料", 1)[1]
    return [int(re.search(r"(\d+)\]", label).group(1)) for label in _labels(answer)]


def test_two_agents_get_unique_global_citation_numbers() -> None:
    a = _result(
        AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
        "指南A建议每日食盐不超过5g。\n\n参考资料：\n[1] 指南A｜机构A｜v1｜第1章｜url-a",
        task_id="t1",
        sentences=[(1, "指南A建议每日食盐不超过5g", "chunk-a", "doc-a")],
        citations=("[1] 指南A｜机构A｜v1｜第1章｜url-a",),
    )
    b = _result(
        AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
        "一般建议少盐。\n\n参考资料：\n[1] 指南B｜机构B｜v1｜第2章｜url-b",
        task_id="t2",
        sentences=[(1, "一般建议少盐", "chunk-b", "doc-b")],
        citations=("[1] 指南B｜机构B｜v1｜第2章｜url-b",),
    )
    out = Aggregator().aggregate((a, b), RouteType.CLINICAL_GUIDELINE)

    labels = _labels(out.answer)
    assert labels == ["[evidence-1]", "[consult-2]"]
    assert out.answer.count("参考资料") == 1
    assert "url-a" in out.answer and "url-b" in out.answer


def test_local_ids_that_collide_are_remapped() -> None:
    a = _result(
        AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
        "见[1]。\n\n参考资料：\n[1] 指南A｜机构A｜v1｜第1章｜url-a",
        task_id="t1",
        sentences=[(1, "指南A内容", "chunk-a", "doc-a")],
    )
    b = _result(
        AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
        "见[1]。\n\n参考资料：\n[1] 指南B｜机构B｜v1｜第2章｜url-b",
        task_id="t2",
        sentences=[(1, "指南B内容", "chunk-b", "doc-b")],
    )
    out = Aggregator().aggregate((a, b), RouteType.CLINICAL_GUIDELINE)
    assert "见[evidence-1]" in out.answer
    assert "见[consult-2]" in out.answer


def test_same_chunk_from_two_agents_is_cited_once() -> None:
    a = _result(
        AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
        "A\n\n参考资料：\n[1] 共享指南｜机构｜v1｜第1章｜url-shared",
        task_id="t1",
        sentences=[(1, "共享内容", "chunk-shared", "doc-shared")],
    )
    b = _result(
        AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
        "B\n\n参考资料：\n[1] 共享指南｜机构｜v1｜第1章｜url-shared",
        task_id="t2",
        sentences=[(1, "共享内容", "chunk-shared", "doc-shared")],
    )
    out = Aggregator().aggregate((a, b), RouteType.CLINICAL_GUIDELINE)
    assert out.answer.count("url-shared") == 1
    assert _numbers(out.answer) == [1]


def test_final_grounding_uses_merged_evidence_and_global_ids() -> None:
    a = _result(
        AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
        "每日服用1g。\n\n参考资料：\n[1] 指南A｜机构A｜v1｜第1章｜url-a",
        task_id="t1",
        sentences=[(1, "每日服用1000mg", "chunk-a", "doc-a")],
    )
    b = _result(
        AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
        "注意休息。\n\n参考资料：\n[1] 指南B｜机构B｜v1｜第2章｜url-b",
        task_id="t2",
        sentences=[(1, "注意休息", "chunk-b", "doc-b")],
    )
    out = Aggregator().aggregate((a, b), RouteType.CLINICAL_GUIDELINE)

    claim_ids = {eid for c in out.grounding_claims for eid in c.matched_evidence_ids}
    assert claim_ids == {1}
    assert all(isinstance(c, GroundingClaim) for c in out.grounding_claims)
    assert max(_numbers(out.answer)) == len(out.evidence_texts)


def test_every_citation_number_resolves_to_a_merged_chunk() -> None:
    a = _result(
        AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
        "A\n\n参考资料：\n[1] 指南A｜机构A｜v1｜第1章｜url-a\n[2] 指南A2｜机构A｜v1｜第2章｜url-a2",
        task_id="t1",
        sentences=[(1, "内容1", "chunk-a1", "doc-a"),
                   (2, "内容2", "chunk-a2", "doc-a")],
    )
    out = Aggregator().aggregate((a,), RouteType.CLINICAL_GUIDELINE)
    assert sorted(_numbers(out.answer)) == [1, 2]
    assert len(out.sentence_evidence) == 2
    assert {s.chunk_id for s in out.sentence_evidence} == {"chunk-a1", "chunk-a2"}


def test_citation_without_sentence_evidence_keeps_a_unique_slot() -> None:
    a = _result(
        AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
        "正文\n\n参考资料：\n[1] 公开指南｜fixture_org｜v1｜2025-01-01｜测试章节",
        task_id="t1",
        sentences=[],
    )
    out = Aggregator().aggregate((a,), RouteType.CLINICAL_GUIDELINE)
    assert "[evidence-1]" in out.answer
    assert "公开指南" in out.answer
    assert "[1] " not in out.answer


def test_body_brackets_without_citations_are_untouched() -> None:
    a = _result(
        AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
        "步骤[1]用于正文编号。",
        task_id="t1",
        sentences=[(1, "无关内容", "chunk-x", "doc-x")],
    )
    out = Aggregator().aggregate((a,), RouteType.MEDICAL_QA)
    assert "步骤[1]用于正文编号" in out.answer


def test_citation_numbers_are_contiguous_from_one() -> None:
    a = _result(
        AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
        "A\n\n参考资料：\n[1] G1｜o｜v｜s｜u1\n[2] G2｜o｜v｜s｜u2\n[3] G3｜o｜v｜s｜u3",
        task_id="t1",
        sentences=[(1, "c1", "chunk-1", "doc-1"), (2, "c2", "chunk-2", "doc-2"),
                   (3, "c3", "chunk-3", "doc-3")],
    )
    out = Aggregator().aggregate((a,), RouteType.CLINICAL_GUIDELINE)
    assert _numbers(out.answer) == [1, 2, 3]
    assert len(out.evidence_texts) == 3
