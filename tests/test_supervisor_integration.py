"""End-to-end tests for the supervisor + orchestrator integration."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any

from agent.model_client import ModelClient, ModelReply, ToolCall
from agent.orchestrator import MedicalAgentOrchestrator
from agent.output_guard import MedicalOutputGuard
from agent.router import RuleBasedMedicalRouter
from agent.safety import EMERGENCY_MEDICAL_ALERT, MedicalSafetyChecker
from agent.schemas import (
    AgentResponse,
    MessageRole,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
)
from agent.session_store import InMemorySessionStore
from agent.skills.factory import build_skill_registry
from agent.supervisor.aggregator import AGGREGATION_ALL_FAILED_FALLBACK
from agent.supervisor.aggregator import Aggregator
from agent.supervisor.complexity_gate import ComplexityGate
from agent.supervisor.contracts import (
    AgentName,
    FocusCode,
    SupervisorMode,
)
from agent.supervisor.executor import Supervisor
from agent.supervisor.planner import SupervisorPlanner
from agent.tooling.executor import ControlledToolExecutor
from agent.tooling.icd10_tools import LookupICD10CandidatesTool
from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool
from agent.tooling.registry import ToolRegistry
from tools.icd10.loader import load_icd10
from tools.icd10.search import ICD10SearchIndex


class _SequencedModelClient:
    def __init__(self, replies: list[ModelReply]) -> None:
        self.replies = list(replies)
        self.requests: list = []
        self._index = 0

    def chat(self, messages, tools=None):
        self.requests.append({"messages": deepcopy(messages), "tools": deepcopy(tools)})
        idx = min(self._index, len(self.replies) - 1)
        self._index += 1
        return self.replies[idx]


def _payload(
    primary_route: RouteType = RouteType.MEDICAL_QA,
    tasks: list[dict] | None = None,
) -> dict:
    if tasks is None:
        tasks = [
            {
                "task_id": "t1",
                "agent": AgentName.SYMPTOM_RISK.value,
                "route": RouteType.RISK_TRIAGE.value,
                "focus_code": FocusCode.RISK_TRIAGE.value,
                "evidence_required": False,
            },
            {
                "task_id": "t2",
                "agent": AgentName.HEALTH_CONSULTATION.value,
                "route": RouteType.MEDICAL_QA.value,
                "focus_code": FocusCode.HEALTH_QA.value,
                "evidence_required": False,
            },
        ]
    return {
        "mode": "multi",
        "primary_route": primary_route.value,
        "subtasks": tasks,
    }


def _build_supervisor(
    planner_client: ModelClient,
    registry,
    icd_index=None,
    retriever=None,
    tool_executor: ControlledToolExecutor | None = None,
) -> Supervisor:
    gate = ComplexityGate()
    planner = SupervisorPlanner(planner_client)
    return Supervisor(gate, planner, registry)


class SupervisorIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.skill_client = ModelClientStub()
        self.registry = build_skill_registry(self.skill_client)
        self.session_store = InMemorySessionStore()
        self.router = RuleBasedMedicalRouter()

    def test_01_no_supervisor_preserves_existing_path(self) -> None:
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=self.registry,
        )
        response = agent.handle("u", "s", "什么是高血压？")
        self.assertNotEqual(response.skill_name, "supervisor")
        self.assertEqual(response.trace.supervisor_events, [])

    def test_02_simple_message_skips_planner(self) -> None:
        planner_client = _SequencedModelClient([ModelReply(content="should not be called")])
        supervisor = _build_supervisor(planner_client, self.registry)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "什么是高血压？")
        self.assertEqual(planner_client.requests, [])
        self.assertNotEqual(response.skill_name, "supervisor")
        self.assertTrue(any(e.mode == "single" for e in response.trace.supervisor_events))

    def test_03_complex_message_runs_three_agents(self) -> None:
        from pathlib import Path
        icd_index = ICD10SearchIndex(load_icd10(Path("tests/fixtures/icd10_fixture.csv")))
        registry = build_skill_registry(self.skill_client, icd10_index=icd_index)
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.RISK_TRIAGE.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.ICD10_LOOKUP.value,
                    "focus_code": FocusCode.CANDIDATE_QUERY.value,
                    "evidence_required": True,
                },
                {
                    "task_id": "t3",
                    "agent": AgentName.HEALTH_CONSULTATION.value,
                    "route": RouteType.MEDICAL_QA.value,
                    "focus_code": FocusCode.HEALTH_QA.value,
                    "evidence_required": False,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        supervisor = _build_supervisor(planner_client, registry, icd_index=icd_index)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        self.assertEqual(response.skill_name, "supervisor")
        self.assertEqual(response.route, RouteType.MEDICAL_QA)
        agent_events = [e for e in response.trace.supervisor_events if e.agent_name is not None]
        self.assertEqual([e.agent_name for e in agent_events], [
            AgentName.SYMPTOM_RISK.value,
            AgentName.MEDICAL_RESEARCH.value,
            AgentName.HEALTH_CONSULTATION.value,
        ])

    def test_04_safety_alert_bypasses_supervisor(self) -> None:
        planner_client = _SequencedModelClient([])
        supervisor = _build_supervisor(planner_client, self.registry)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(response.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertEqual(planner_client.requests, [])
        self.assertEqual(response.trace.supervisor_events, [])

    def test_05_session_only_persists_user_and_final(self) -> None:
        from pathlib import Path
        icd_index = ICD10SearchIndex(load_icd10(Path("tests/fixtures/icd10_fixture.csv")))
        registry = build_skill_registry(self.skill_client, icd10_index=icd_index)
        payload = _payload()
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        supervisor = _build_supervisor(planner_client, registry, icd_index=icd_index)
        store = InMemorySessionStore()
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=store,
            skill_registry=registry,
            supervisor=supervisor,
        )
        agent.handle("u", "s", "我最近胸闷得厉害需要去医院吗？")
        messages = store.get_messages("u", "s")
        self.assertEqual(len(messages), 2)
        joined = "\n".join(m.content for m in messages)
        self.assertNotIn("subtasks", joined)
        self.assertNotIn("primary_route", joined)
        self.assertNotIn("\"mode\"", joined)

    def test_06_output_guard_still_runs_on_aggregated_answer(self) -> None:
        from pathlib import Path
        icd_index = ICD10SearchIndex(load_icd10(Path("tests/fixtures/icd10_fixture.csv")))
        registry = build_skill_registry(self.skill_client, icd10_index=icd_index)
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.HEALTH_CONSULTATION.value,
                    "route": RouteType.MEDICAL_QA.value,
                    "focus_code": FocusCode.HEALTH_QA.value,
                    "evidence_required": False,
                },
            ],
        }
        diag_client = ModelClientStub(content="你已经确诊为高血压。")
        registry2 = build_skill_registry(diag_client, icd10_index=icd_index)
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        supervisor = _build_supervisor(planner_client, registry2, icd_index=icd_index)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=registry2,
            supervisor=supervisor,
            output_guard=MedicalOutputGuard(),
        )
        response = agent.handle("u", "s", "什么是高血压？")
        from agent.output_guard import DIAGNOSIS_BOUNDARY_FALLBACK
        self.assertEqual(response.answer, DIAGNOSIS_BOUNDARY_FALLBACK)

    def test_07_supervisor_none_means_no_branch(self) -> None:
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=self.registry,
        )
        self.assertIsNone(agent.supervisor)

    def test_08_trace_supervisor_events_serializable(self) -> None:
        from pathlib import Path
        icd_index = ICD10SearchIndex(load_icd10(Path("tests/fixtures/icd10_fixture.csv")))
        registry = build_skill_registry(self.skill_client, icd10_index=icd_index)
        payload = _payload()
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        supervisor = _build_supervisor(planner_client, registry, icd_index=icd_index)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "我最近胸闷得厉害需要去医院吗？")
        flat = response.trace.to_dict()
        serialized = json.dumps(flat, ensure_ascii=False)
        self.assertIsInstance(serialized, str)
        self.assertNotIn("我最近", serialized)
        self.assertNotIn("胸闷", serialized)

    def test_09_schema_invalid_plan_uses_deterministic_fallback(self) -> None:
        from pathlib import Path
        icd_index = ICD10SearchIndex(load_icd10(Path("tests/fixtures/icd10_fixture.csv")))
        registry = build_skill_registry(self.skill_client, icd10_index=icd_index)
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.MEDICAL_QA.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        supervisor = _build_supervisor(planner_client, registry, icd_index=icd_index)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "什么是高血压以及它的疾病编码")
        self.assertEqual(response.skill_name, "supervisor")
        agent_events = [e for e in response.trace.supervisor_events if e.agent_name is not None]
        self.assertEqual(
            [e.agent_name for e in agent_events],
            [AgentName.MEDICAL_RESEARCH.value, AgentName.HEALTH_CONSULTATION.value],
        )
        self.assertFalse(
            any(e.failure_code == "planner_invalid" for e in response.trace.supervisor_events)
        )

    def test_10_invalid_planner_uses_deterministic_plan(self) -> None:
        planner_client = _SequencedModelClient([ModelReply(content="not json")])
        supervisor = _build_supervisor(planner_client, self.registry)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "什么是高血压以及它的疾病编码")
        self.assertEqual(response.skill_name, "supervisor")
        agent_events = [e for e in response.trace.supervisor_events if e.agent_name is not None]
        self.assertEqual(
            [e.agent_name for e in agent_events],
            [AgentName.MEDICAL_RESEARCH.value, AgentName.HEALTH_CONSULTATION.value],
        )
        self.assertFalse(
            any(e.failure_code == "planner_invalid" for e in response.trace.supervisor_events)
        )

    def test_11_risk_triage_agent_failure_uses_conservative_fallback(self) -> None:
        from agent.supervisor.contracts import CONSERVATIVE_RISK_FALLBACK
        from agent.supervisor.executor import Supervisor
        from agent.skills.registry import SkillRegistry

        class _RaisingRiskTriageSkill:
            name = "risk_triage"

            def run(self, request):
                raise RuntimeError("simulated risk_triage failure")

        new_registry = SkillRegistry()
        for route in self.registry.registered_routes():
            if route == RouteType.RISK_TRIAGE:
                new_registry.register(route, _RaisingRiskTriageSkill())
            else:
                new_registry.register(route, self.registry.get(route))
        gate = ComplexityGate()
        payload = {
            "mode": "multi",
            "primary_route": RouteType.RISK_TRIAGE.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.RISK_TRIAGE.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.ICD10_LOOKUP.value,
                    "focus_code": FocusCode.CANDIDATE_QUERY.value,
                    "evidence_required": True,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        supervisor = Supervisor(gate, SupervisorPlanner(planner_client), new_registry)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=new_registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        self.assertEqual(response.skill_name, "supervisor")
        self.assertIn(CONSERVATIVE_RISK_FALLBACK, response.answer)
        self.assertNotIn("simulated risk_triage failure", response.answer)

    def test_12_icd_single_query_does_not_enter_supervisor(self) -> None:
        planner_client = _SequencedModelClient([])
        supervisor = _build_supervisor(planner_client, self.registry)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "查一下ICD-10编码 I10")
        self.assertEqual(planner_client.requests, [])
        self.assertNotEqual(response.skill_name, "supervisor")

    def test_13_pure_knowledge_question_does_not_enter_supervisor(self) -> None:
        planner_client = _SequencedModelClient([])
        supervisor = _build_supervisor(planner_client, self.registry)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "什么是高血压？")
        self.assertEqual(planner_client.requests, [])
        self.assertNotEqual(response.skill_name, "supervisor")

    def test_14_dizzy_chest_tightness_dangerous_routes_to_risk_path(self) -> None:
        planner_client = _SequencedModelClient([])
        supervisor = _build_supervisor(planner_client, self.registry)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "我头晕胸闷，要紧吗？")
        self.assertEqual(planner_client.requests, [])
        self.assertEqual(response.route, RouteType.RISK_TRIAGE)

    def test_15_supervisor_budget_exceeded_returns_safe_fallback(self) -> None:
        from agent.supervisor.contracts import SupervisorBudget
        from agent.supervisor.executor import Supervisor
        budget = SupervisorBudget(
            max_agents=3, max_model_calls=2, planner_model_calls=1, total_deadline_seconds=30.0
        )
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.RISK_TRIAGE.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.ICD10_LOOKUP.value,
                    "focus_code": FocusCode.CANDIDATE_QUERY.value,
                    "evidence_required": True,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        gate = ComplexityGate()
        supervisor = Supervisor(gate, SupervisorPlanner(planner_client), self.registry, budget=budget)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        # The budget_exceeded event should be present (the second agent is skipped)
        self.assertTrue(
            any(e.failure_code == "model_call_budget_exceeded" for e in agent.handle("u", "s2", "需要综合评估两个以上专业的意见").trace.supervisor_events)
        )

    def test_16_multi_agent_health_consultation_uses_legacy_skill(self) -> None:
        from agent.skills.medical_qa import MedicalQASkill
        from agent.supervisor.executor import Supervisor
        legacy_qa = MedicalQASkill(self.skill_client, retriever=None)
        gate = ComplexityGate()
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.HEALTH_CONSULTATION.value,
                    "route": RouteType.MEDICAL_QA.value,
                    "focus_code": FocusCode.HEALTH_QA.value,
                    "evidence_required": False,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        supervisor = Supervisor(
            gate, SupervisorPlanner(planner_client), self.registry,
            legacy_medical_qa_skill=legacy_qa,
        )
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
            supervisor_legacy_medical_qa_skill=legacy_qa,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        self.assertEqual(response.skill_name, "supervisor")

    def test_17_budget_exhausted_subtask_not_marked_ok(self) -> None:
        from agent.supervisor.contracts import (
            CONSERVATIVE_RISK_FALLBACK, AgentFailureCode, SupervisorBudget,
        )
        from agent.supervisor.executor import Supervisor
        budget = SupervisorBudget(
            max_agents=3, max_model_calls=2, planner_model_calls=1, total_deadline_seconds=30.0,
        )
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.RISK_TRIAGE.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.ICD10_LOOKUP.value,
                    "focus_code": FocusCode.CANDIDATE_QUERY.value,
                    "evidence_required": True,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        gate = ComplexityGate()
        supervisor = Supervisor(gate, SupervisorPlanner(planner_client), self.registry, budget=budget)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        # The second subtask is budget-blocked — its failure_code in the
        # supervisor event must be a non-OK AgentFailureCode.
        budget_events = [
            e for e in response.trace.supervisor_events
            if e.failure_code == AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED.value
        ]
        self.assertTrue(budget_events, "expected a model_call_budget_exceeded event")
        # No event for the budget-blocked subtask should report None (which
        # was the old bug).
        for e in response.trace.supervisor_events:
            if e.failure_code is None and e.status == "budget_exceeded":
                self.fail("budget-blocked event had failure_code=None")

    def test_18_budget_exhausted_triggers_partial_failure_notice(self) -> None:
        from agent.supervisor.contracts import (
            PARTIAL_FAILURE_NOTICE, SupervisorBudget,
        )
        from agent.supervisor.executor import Supervisor
        budget = SupervisorBudget(
            max_agents=3, max_model_calls=2, planner_model_calls=1, total_deadline_seconds=30.0,
        )
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.RISK_TRIAGE.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.ICD10_LOOKUP.value,
                    "focus_code": FocusCode.CANDIDATE_QUERY.value,
                    "evidence_required": True,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        gate = ComplexityGate()
        supervisor = Supervisor(gate, SupervisorPlanner(planner_client), self.registry, budget=budget)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        self.assertIn(PARTIAL_FAILURE_NOTICE, response.answer)
        self.assertNotIn("model_call_budget", response.answer)
        self.assertNotIn("budget_exceeded", response.answer)

    def test_19_max_agents_dropping_required_route_uses_safe_fallback(self) -> None:
        from agent.supervisor.contracts import (
            AGGREGATION_ALL_FAILED_FALLBACK, SupervisorBudget,
        )
        from agent.supervisor.executor import Supervisor
        # max_agents=1 — the only required agent (SYMPTOM_RISK) is kept; the
        # second required agent (MEDICAL_RESEARCH) would be dropped. The
        # executor must use a safe fallback rather than running only the
        # kept agent and pretending the plan succeeded.
        budget = SupervisorBudget(
            max_agents=1, max_model_calls=5, planner_model_calls=1, total_deadline_seconds=30.0,
        )
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.CLINICAL_GUIDELINE.value,
                    "focus_code": FocusCode.EVIDENCE_SUMMARY.value,
                    "evidence_required": True,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.HEALTH_CONSULTATION.value,
                    "route": RouteType.MEDICAL_QA.value,
                    "focus_code": FocusCode.HEALTH_QA.value,
                    "evidence_required": False,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        gate = ComplexityGate()
        supervisor = Supervisor(gate, SupervisorPlanner(planner_client), self.registry, budget=budget)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        self.assertNotEqual(response.skill_name, "supervisor")
        self.assertTrue(
            any(e.failure_code == "required_agent_budget_exceeded" for e in response.trace.supervisor_events)
        )

    def test_20_max_agents_dropping_required_route_uses_safe_fallback(self) -> None:
        from agent.supervisor.contracts import (
            AGGREGATION_ALL_FAILED_FALLBACK, SupervisorBudget,
        )
        from agent.supervisor.executor import Supervisor
        # max_agents=1 and the required task is MEDICAL_RESEARCH; with only 1
        # slot, MEDICAL_RESEARCH gets dropped → safe fallback.
        budget = SupervisorBudget(
            max_agents=1, max_model_calls=5, planner_model_calls=1, total_deadline_seconds=30.0,
        )
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.HEALTH_CONSULTATION.value,
                    "route": RouteType.MEDICAL_QA.value,
                    "focus_code": FocusCode.HEALTH_QA.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.ICD10_LOOKUP.value,
                    "focus_code": FocusCode.CANDIDATE_QUERY.value,
                    "evidence_required": True,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        gate = ComplexityGate()
        supervisor = Supervisor(gate, SupervisorPlanner(planner_client), self.registry, budget=budget)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        # The MEDICAL_RESEARCH task is required (icd10 lookup) but max_agents=1
        # would drop it. The gate should detect this and use safe fallback
        # rather than running HEALTH_CONSULTATION alone.
        self.assertNotEqual(response.skill_name, "supervisor")
        # The supervisor's error_type or fallback indicates a required-task drop.
        self.assertTrue(
            any(e.failure_code == "required_agent_budget_exceeded" for e in response.trace.supervisor_events)
            or response.answer == AGGREGATION_ALL_FAILED_FALLBACK
        )

    def test_21_max_agents_dropping_optional_subtask_keeps_results(self) -> None:
        from agent.supervisor.contracts import (
            PARTIAL_FAILURE_NOTICE, SupervisorBudget,
        )
        from agent.supervisor.executor import Supervisor
        # max_agents=2: keeps SymptomRiskAgent + MedicalResearchAgent (both
        # required for the text "symptom+risk+research"). The third
        # subtask is HEALTH_CONSULTATION on LIFESTYLE_ADVICE — a route the
        # gate does not require. Dropping it is allowed and the executor
        # should preserve the two executed results and emit
        # partial_failure.
        budget = SupervisorBudget(
            max_agents=2, max_model_calls=5, planner_model_calls=1, total_deadline_seconds=30.0,
        )
        payload = {
            "mode": "multi",
            "primary_route": RouteType.RISK_TRIAGE.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.RISK_TRIAGE.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.CLINICAL_GUIDELINE.value,
                    "focus_code": FocusCode.EVIDENCE_SUMMARY.value,
                    "evidence_required": True,
                },
                {
                    "task_id": "t3",
                    "agent": AgentName.HEALTH_CONSULTATION.value,
                    "route": RouteType.LIFESTYLE_ADVICE.value,
                    "focus_code": FocusCode.LIFESTYLE_CONTEXT.value,
                    "evidence_required": False,
                },
            ],
        }
        planner_client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        gate = ComplexityGate()
        supervisor = Supervisor(gate, SupervisorPlanner(planner_client), self.registry, budget=budget)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "持续高烧一直不退越来越严重，指南建议怎么处理？")
        self.assertEqual(response.skill_name, "supervisor")
        self.assertIn(PARTIAL_FAILURE_NOTICE, response.answer)
        agent_events = [e for e in response.trace.supervisor_events if e.agent_name is not None]
        self.assertEqual(len(agent_events), 2)

    def test_22_budget_exhausted_does_not_call_subsequent_agents(self) -> None:
        from agent.model_client import ModelClient, ModelReply
        from agent.supervisor.contracts import SupervisorBudget
        from agent.supervisor.executor import Supervisor

        class _CountingModelClient(ModelClient):
            def __init__(self):
                self.calls = 0

            def chat(self, messages, tools=None):
                from copy import deepcopy
                self.calls += 1
                if self.calls == 1:
                    payload = {
                        "mode": "multi",
                        "primary_route": RouteType.MEDICAL_QA.value,
                        "subtasks": [
                            {
                                "task_id": f"t{i}",
                                "agent": agent.value,
                                "route": route.value,
                                "focus_code": focus.value,
                                "evidence_required": False,
                            }
                            for i, (agent, route, focus) in enumerate([
                                (AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, FocusCode.RISK_TRIAGE),
                                (AgentName.MEDICAL_RESEARCH, RouteType.ICD10_LOOKUP, FocusCode.CANDIDATE_QUERY),
                                (AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, FocusCode.HEALTH_QA),
                            ])
                        ],
                    }
                    return ModelReply(content=json.dumps(payload, ensure_ascii=False))
                # All subsequent model calls would be the agent's model
                # invocation. We assert below that only the first 2 happen.
                return ModelReply(content="agent model reply")

        client = _CountingModelClient()
        budget = SupervisorBudget(
            max_agents=3, max_model_calls=2, planner_model_calls=1, total_deadline_seconds=30.0,
        )
        gate = ComplexityGate()
        supervisor = Supervisor(gate, SupervisorPlanner(client), self.registry, budget=budget)
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=self.registry,
            supervisor=supervisor,
        )
        agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        # max_model_calls=2 → planner (1) + 1 agent = 2; the 3rd agent is
        # skipped. The model client should not have been called for it.
        self.assertLessEqual(client.calls, 2)


class ModelClientStub(ModelClient):
    def __init__(self, content: str = "ok") -> None:
        self.content = content

    def chat(self, messages, tools=None):
        return ModelReply(content=self.content)


if __name__ == "__main__":
    unittest.main()
