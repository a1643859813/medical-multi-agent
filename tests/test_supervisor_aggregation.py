"""Tests for the deterministic Aggregator."""

from __future__ import annotations

import unittest

from agent.schemas import RiskLevel, RouteType
from agent.supervisor.aggregator import (
    AGGREGATION_ALL_FAILED_FALLBACK,
    EVIDENCE_INSUFFICIENT_NOTICE,
    PARTIAL_FAILURE_NOTICE,
    Aggregator,
)
from agent.supervisor.contracts import (
    AgentFailureCode,
    AgentName,
    ConflictCode,
    FocusCode,
    SubTask,
    SubTaskResult,
)


def _ok(
    agent: AgentName,
    route: RouteType,
    answer: str,
    risk: RiskLevel = RiskLevel.UNKNOWN,
    evidence_count: int = 1,
    task_id: str = "t1",
    evidence_required: bool = False,
) -> SubTaskResult:
    return SubTaskResult(
        task=SubTask(task_id=task_id, agent=agent, route=route,
                     focus_code=FocusCode.HEALTH_QA, evidence_required=evidence_required),
        answer=answer,
        risk_level=risk,
        evidence_count=evidence_count,
        citations=(),
        elapsed_ms=0.0,
        failure_code=AgentFailureCode.OK,
    )


def _failed(agent: AgentName, route: RouteType,
            code: AgentFailureCode = AgentFailureCode.SKILL_RAISED) -> SubTaskResult:
    return SubTaskResult(
        task=SubTask(task_id="t1", agent=agent, route=route,
                     focus_code=FocusCode.HEALTH_QA, evidence_required=False),
        answer="",
        risk_level=RiskLevel.UNKNOWN,
        evidence_count=0,
        citations=(),
        elapsed_ms=0.0,
        failure_code=code,
    )


class AggregatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agg = Aggregator()

    def test_01_empty_input_returns_fallback(self) -> None:
        result = self.agg.aggregate((), RouteType.MEDICAL_QA)
        self.assertEqual(result.answer, AGGREGATION_ALL_FAILED_FALLBACK)
        self.assertEqual(result.conflict_codes, (ConflictCode.PARTIAL_FAILURE,))
        self.assertEqual(result.contributing_agents, ())

    def test_02_single_ok_result_passes_through(self) -> None:
        result = self.agg.aggregate(
            (_ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, "hello"),),
            RouteType.MEDICAL_QA,
        )
        self.assertEqual(result.answer, "hello")
        self.assertEqual(result.conflict_codes, (ConflictCode.NONE,))
        self.assertFalse(result.partial_failure)

    def test_03_partial_failure_flag(self) -> None:
        results = (
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, "ok"),
            _failed(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertTrue(result.partial_failure)
        self.assertIn(PARTIAL_FAILURE_NOTICE, result.answer)
        self.assertIn(ConflictCode.PARTIAL_FAILURE, result.conflict_codes)

    def test_04_risk_level_conflict(self) -> None:
        results = (
            _ok(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, "low",
                risk=RiskLevel.LOW, task_id="t1"),
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, "high",
                risk=RiskLevel.HIGH, task_id="t2"),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertIn(ConflictCode.RISK_LEVEL_CONFLICT, result.conflict_codes)
        self.assertEqual(result.risk_level, RiskLevel.HIGH)

    def test_05_evidence_insufficient_vs_claim_suppresses(self) -> None:
        results = (
            _ok(AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE,
                "无证据", evidence_count=0, task_id="t1", evidence_required=True),
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
                "根据指南，应低盐饮食。", task_id="t2", evidence_required=True),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertIn(ConflictCode.EVIDENCE_INSUFFICIENT_VS_CLAIM, result.conflict_codes)
        self.assertNotIn("根据指南", result.answer)
        self.assertTrue(result.evidence_insufficient)

    def test_06_icd_treated_as_diagnosis_replaced_with_boundary(self) -> None:
        from agent.tooling.icd10_tools import LookupICD10CandidatesTool
        results = (
            _ok(AgentName.MEDICAL_RESEARCH, RouteType.ICD10_LOOKUP,
                "I10｜原发性高血压，你已经确诊为高血压。",
                evidence_count=1, task_id="t1"),
        )
        result = self.agg.aggregate(results, RouteType.ICD10_LOOKUP)
        self.assertIn(ConflictCode.ICD_TREATED_AS_DIAGNOSIS, result.conflict_codes)
        self.assertNotIn("确诊为", result.answer)
        self.assertIn(LookupICD10CandidatesTool.NON_DIAGNOSTIC_NOTICE, result.answer)

    def test_07_risk_downplayed_replaced_with_neutral(self) -> None:
        results = (
            _ok(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, "high",
                risk=RiskLevel.HIGH, task_id="t1"),
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
                "在家休息就行，不用去医院。",
                risk=RiskLevel.HIGH, task_id="t2"),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertIn(ConflictCode.RISK_DOWNPLAYED, result.conflict_codes)
        self.assertEqual(result.risk_level, RiskLevel.HIGH)
        self.assertNotIn("不用去医院", result.answer)
        self.assertIn("需结合专业医生评估", result.answer)

    def test_08_multiple_conflict_codes_accumulate(self) -> None:
        results = (
            _ok(AgentName.MEDICAL_RESEARCH, RouteType.ICD10_LOOKUP,
                "I10｜原发性高血压，你已经确诊为高血压。",
                evidence_count=0, task_id="t1", evidence_required=True),
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
                "根据指南，这是常见病，不用去医院。",
                risk=RiskLevel.HIGH, task_id="t2", evidence_required=True),
        )
        result = self.agg.aggregate(results, RouteType.ICD10_LOOKUP)
        self.assertIn(ConflictCode.ICD_TREATED_AS_DIAGNOSIS, result.conflict_codes)
        self.assertIn(ConflictCode.EVIDENCE_INSUFFICIENT_VS_CLAIM, result.conflict_codes)
        self.assertIn(ConflictCode.RISK_DOWNPLAYED, result.conflict_codes)

    def test_09_preserves_citation_block_with_namespacing(self) -> None:
        answer = "正文\n\n参考资料：\n[1] 公开指南｜fixture_org｜v1｜2025-01-01｜测试章节"
        results = (
            _ok(AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE, answer, task_id="t1"),
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, "其他", task_id="t2"),
        )
        result = self.agg.aggregate(results, RouteType.CLINICAL_GUIDELINE)
        self.assertIn("[evidence-1]", result.answer)
        self.assertNotIn("[1] ", result.answer)
        self.assertIn("公开指南", result.answer)

    def test_10_normal_brackets_in_body_preserved(self) -> None:
        results = (
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
                "步骤[1]用于正文编号。", task_id="t1"),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertIn("步骤[1]用于正文编号", result.answer)

    def test_11_partial_failure_notice_appended(self) -> None:
        results = (
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, "ok"),
            _failed(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertIn(PARTIAL_FAILURE_NOTICE, result.answer)

    def test_12_evidence_insufficient_notice_appended(self) -> None:
        results = (
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
                "ok", evidence_count=0, evidence_required=True),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertIn(EVIDENCE_INSUFFICIENT_NOTICE, result.answer)
        self.assertTrue(result.evidence_insufficient)

    def test_13_no_synthesised_medical_facts(self) -> None:
        results = (
            _ok(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, "first", task_id="t1"),
            _ok(AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE, "second", task_id="t2"),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        joined = "\n\n---\n\n".join(["first", "second"])
        for token in joined.split():
            self.assertIn(token, result.answer)

    def test_14_aggregator_does_not_create_medical_content_in_downplay_suppression(self) -> None:
        results = (
            _ok(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, "高风险",
                risk=RiskLevel.HIGH, task_id="t1"),
            _ok(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA,
                "不用去医院。", risk=RiskLevel.HIGH, task_id="t2"),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertIn("需结合专业医生评估", result.answer)
        self.assertNotIn("不用去医院", result.answer)
        self.assertNotIn("高血压", result.answer)


    def test_15_partial_failure_recognises_budget_blocked_subtask(self) -> None:
        """Budget-blocked SubTasks (failure_code != OK) must register as
        partial_failure and the answer must carry the fixed notice."""
        from agent.supervisor.contracts import AgentFailureCode
        results = (
            _ok(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, "ok", task_id="t1"),
            SubTaskResult(
                task=SubTask(task_id="t2", agent=AgentName.MEDICAL_RESEARCH,
                             route=RouteType.ICD10_LOOKUP,
                             focus_code=FocusCode.CANDIDATE_QUERY, evidence_required=True),
                answer="",
                risk_level=RiskLevel.UNKNOWN,
                evidence_count=0,
                citations=(),
                elapsed_ms=0.0,
                failure_code=AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED,
                error_type="model_call_budget_exceeded",
            ),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertTrue(result.partial_failure)
        self.assertIn(PARTIAL_FAILURE_NOTICE, result.answer)

    def test_16_partial_failure_recognises_agent_budget_blocked_subtask(self) -> None:
        """An agent-budget-dropped optional SubTask must register as
        partial_failure (and never be marked OK)."""
        from agent.supervisor.contracts import AgentFailureCode
        results = (
            _ok(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, "ok", task_id="t1"),
            SubTaskResult(
                task=SubTask(task_id="t2", agent=AgentName.HEALTH_CONSULTATION,
                             route=RouteType.MEDICAL_QA,
                             focus_code=FocusCode.HEALTH_QA, evidence_required=False),
                answer="",
                risk_level=RiskLevel.UNKNOWN,
                evidence_count=0,
                citations=(),
                elapsed_ms=0.0,
                failure_code=AgentFailureCode.AGENT_BUDGET_EXCEEDED,
                error_type="agent_budget_exceeded",
            ),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertTrue(result.partial_failure)
        self.assertIn(PARTIAL_FAILURE_NOTICE, result.answer)

    def test_17_partial_failure_recognises_deadline_exceeded_subtask(self) -> None:
        from agent.supervisor.contracts import AgentFailureCode
        results = (
            _ok(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, "ok", task_id="t1"),
            SubTaskResult(
                task=SubTask(task_id="t2", agent=AgentName.MEDICAL_RESEARCH,
                             route=RouteType.ICD10_LOOKUP,
                             focus_code=FocusCode.CANDIDATE_QUERY, evidence_required=True),
                answer="",
                risk_level=RiskLevel.UNKNOWN,
                evidence_count=0,
                citations=(),
                elapsed_ms=0.0,
                failure_code=AgentFailureCode.DEADLINE_EXCEEDED,
                error_type="deadline_exceeded",
            ),
        )
        result = self.agg.aggregate(results, RouteType.MEDICAL_QA)
        self.assertTrue(result.partial_failure)
        self.assertIn(PARTIAL_FAILURE_NOTICE, result.answer)


if __name__ == "__main__":
    unittest.main()
