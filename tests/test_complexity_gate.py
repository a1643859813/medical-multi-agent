"""Tests for the deterministic ComplexityGate.

The new rule: a request is ``complex`` iff it requires at least TWO
distinct professional Agents. Single-Agent requests (even if multiple
routes in the same Agent are touched) stay single. ``risk_required``
is True iff the request is a risk-bearing request; the planner must
then place a ``SymptomRiskAgent + RISK_TRIAGE`` subtask.
"""

from __future__ import annotations

import unittest

from agent.schemas import RouteType
from agent.supervisor.complexity_gate import ComplexityDecision, ComplexityGate
from agent.supervisor.contracts import AgentName


class ComplexityGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = ComplexityGate()

    def test_01_pure_knowledge_question_is_simple(self) -> None:
        decision = self.gate.decide("什么是高血压？", RouteType.MEDICAL_QA)
        self.assertFalse(decision.is_complex)
        self.assertEqual(decision.matched_rule, "single_domain")
        self.assertEqual(decision.required_agents, (AgentName.HEALTH_CONSULTATION,))
        self.assertFalse(decision.risk_required)

    def test_02_knowledge_question_with_different_ordering_is_simple(self) -> None:
        decision = self.gate.decide("高血压是什么", RouteType.MEDICAL_QA)
        self.assertFalse(decision.is_complex)

    def test_03_medication_only_is_simple(self) -> None:
        decision = self.gate.decide("布洛芬的副作用是什么", RouteType.MEDICATION_INFO)
        self.assertFalse(decision.is_complex)
        self.assertEqual(decision.required_agents, (AgentName.HEALTH_CONSULTATION,))

    def test_04_lifestyle_only_is_simple(self) -> None:
        decision = self.gate.decide("如何通过饮食控制体重", RouteType.LIFESTYLE_ADVICE)
        self.assertFalse(decision.is_complex)

    def test_05_icd_only_is_simple(self) -> None:
        decision = self.gate.decide("查一下ICD-10编码 I10", RouteType.ICD10_LOOKUP)
        self.assertFalse(decision.is_complex)
        self.assertEqual(decision.required_agents, (AgentName.MEDICAL_RESEARCH,))

    def test_06_guideline_only_is_simple(self) -> None:
        decision = self.gate.decide("高血压指南怎么说", RouteType.CLINICAL_GUIDELINE)
        self.assertFalse(decision.is_complex)

    def test_07_icd_with_general_health_question_is_complex(self) -> None:
        decision = self.gate.decide(
            "什么是高血压以及它的疾病编码",
            RouteType.ICD10_LOOKUP,
        )
        self.assertTrue(decision.is_complex)
        self.assertEqual(decision.matched_rule, "icd+general")
        self.assertIn(AgentName.MEDICAL_RESEARCH, decision.required_agents)
        self.assertIn(AgentName.HEALTH_CONSULTATION, decision.required_agents)

    def test_08_symptom_plus_risk_is_one_agent(self) -> None:
        decision = self.gate.decide(
            "我最近胸闷得厉害，是否需要去医院？",
            RouteType.SYMPTOM_COLLECTION,
        )
        self.assertFalse(decision.is_complex)
        self.assertEqual(decision.required_agents, (AgentName.SYMPTOM_RISK,))
        self.assertTrue(decision.risk_required)

    def test_09_medication_plus_lifestyle_is_one_agent(self) -> None:
        decision = self.gate.decide(
            "服用布洛芬期间饮食和运动有什么注意事项？",
            RouteType.MEDICATION_INFO,
        )
        self.assertFalse(decision.is_complex)
        self.assertEqual(decision.required_agents, (AgentName.HEALTH_CONSULTATION,))

    def test_10_symptom_plus_risk_plus_research_is_complex(self) -> None:
        decision = self.gate.decide(
            "我这几天高烧一直不退越来越严重，指南建议怎么处理？",
            RouteType.RISK_TRIAGE,
        )
        self.assertTrue(decision.is_complex)
        self.assertEqual(decision.matched_rule, "symptom+risk+research")
        self.assertIn(AgentName.SYMPTOM_RISK, decision.required_agents)
        self.assertIn(AgentName.MEDICAL_RESEARCH, decision.required_agents)
        self.assertTrue(decision.risk_required)

    def test_11_explicit_multi_domain_is_complex(self) -> None:
        decision = self.gate.decide(
            "需要综合评估两个以上专业的意见",
            RouteType.MEDICAL_QA,
        )
        self.assertTrue(decision.is_complex)
        self.assertEqual(decision.matched_rule, "explicit_multi_domain")
        self.assertEqual(set(decision.required_agents), set(AgentName))

    def test_12_dizzy_chest_tightness_dangerous_is_single_risk(self) -> None:
        decision = self.gate.decide(
            "我头晕胸闷，要紧吗？",
            RouteType.MEDICAL_QA,
        )
        self.assertFalse(decision.is_complex)
        self.assertEqual(decision.required_agents, (AgentName.SYMPTOM_RISK,))
        self.assertTrue(decision.risk_required)

    def test_13_risk_triage_route_hint_with_symptom_marks_risk_required(self) -> None:
        decision = self.gate.decide(
            "我最近胸痛",
            RouteType.RISK_TRIAGE,
        )
        self.assertFalse(decision.is_complex)
        self.assertTrue(decision.risk_required)
        self.assertIn(RouteType.RISK_TRIAGE, decision.required_routes)

    def test_14_fallback_route_hint_with_risk_text_marks_risk_required(self) -> None:
        decision = self.gate.decide(
            "我最近胸口疼，越来越严重需要去医院吗？",
            RouteType.FALLBACK,
        )
        self.assertFalse(decision.is_complex)
        self.assertTrue(decision.risk_required)
        self.assertEqual(decision.required_agents, (AgentName.SYMPTOM_RISK,))

    def test_15_invalid_input_raises(self) -> None:
        with self.assertRaises(TypeError):
            self.gate.decide(None, RouteType.MEDICAL_QA)
        with self.assertRaises(TypeError):
            self.gate.decide("ok", "not-a-route")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.gate.decide("   ", RouteType.MEDICAL_QA)

    def test_16_gate_is_deterministic(self) -> None:
        first = self.gate.decide("我最近胸闷得厉害需要去医院吗", RouteType.RISK_TRIAGE)
        for _ in range(50):
            again = self.gate.decide("我最近胸闷得厉害需要去医院吗", RouteType.RISK_TRIAGE)
            self.assertEqual(first, again)

    def test_17_required_routes_include_risk_triage_when_risk_needed(self) -> None:
        decision = self.gate.decide("头晕，要紧吗", RouteType.MEDICAL_QA)
        self.assertTrue(decision.risk_required)
        self.assertIn(RouteType.RISK_TRIAGE, decision.required_routes)

    def test_18_symptom_plus_research_only_is_complex(self) -> None:
        decision = self.gate.decide(
            "我这几天有症状，指南建议如何处理？",
            RouteType.CLINICAL_GUIDELINE,
        )
        self.assertTrue(decision.is_complex)
        self.assertEqual(decision.matched_rule, "symptom+research")


if __name__ == "__main__":
    unittest.main()
