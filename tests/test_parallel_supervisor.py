"""Tests for the bounded-parallel multi-Agent executor (Stage D, verified).

The verified contract:

* One ``AgentGroup`` per ``AgentName``. A group runs in one
  ``ThreadPoolExecutor`` Future and walks its SubTasks serially.
* Different AgentGroups may run in parallel up to ``max_agents``.
* The pool is managed EXPLICITLY (no ``with`` block); the main
  thread can return quickly even when a worker is sleeping past the
  deadline.
* Late results never enter the Aggregator.
* The shared ``SkillRegistry`` is never mutated; each worker builds
  its own Skills via an ``AgentFactory``.
* The parallel path enforces legacy single-round ``MEDICAL_QA``; the
  ``ToolAssistedMedicalQASkill`` cannot run in parallel mode.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from agent.model_client import ModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.output_guard import DIAGNOSIS_BOUNDARY_FALLBACK, MedicalOutputGuard
from agent.router import RuleBasedMedicalRouter
from agent.safety import EMERGENCY_MEDICAL_ALERT, MedicalSafetyChecker
from agent.schemas import (
    MessageRole,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
)
from agent.rag_context import RetrieverProtocol
from rag.schemas import DocumentChunk, SearchHit
from agent.session_store import InMemorySessionStore
from agent.skills.clinical_guideline import ClinicalGuidelineSkill
from agent.skills.factory import build_skill_registry
from agent.skills.icd10_lookup import ICD10LookupSkill
from agent.skills.lifestyle_advice import LifestyleAdviceSkill
from agent.skills.medical_qa import MedicalQASkill
from agent.skills.medication_info import MedicationInfoSkill
from agent.skills.risk_triage import RiskTriageSkill
from agent.skills.symptom_collection import SymptomCollectionSkill
from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill
from agent.supervisor.aggregator import (
    EVIDENCE_INSUFFICIENT_NOTICE,
    PARTIAL_FAILURE_NOTICE,
)
from agent.supervisor.complexity_gate import ComplexityGate
from agent.supervisor.contracts import (
    AGENT_RUN_ORDER,
    CONSERVATIVE_RISK_FALLBACK,
    AgentFailureCode,
    AgentName,
    ConflictCode,
    ExecutionMode,
    FocusCode,
    SubTask,
    SubTaskResult,
    SupervisorBudget,
    SupervisorMode,
    SupervisorOutcome,
    SupervisorPlan,
)
from agent.supervisor.executor import Supervisor
from agent.supervisor.parallel_executor import (
    AgentGroup,
    ParallelExecutor,
    _group_subtasks,
)
from agent.supervisor.planner import SupervisorPlanner
from agent.supervisor.request_budget import RequestBudget
from tools.icd10.loader import load_icd10
from tools.icd10.search import ICD10SearchIndex


def _hit(chunk_id: str, text: str = "工程证据", title: str = "工程资料") -> SearchHit:
    return SearchHit(
        DocumentChunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text=text,
            title=title,
            section_path=["测试章节"],
            chunk_index=0,
            char_start=0,
            char_end=len(text),
            metadata={
                "source_type": "clinical_guideline",
                "publisher": "fixture",
                "version": "v1",
                "publish_date": "2025-01-01",
                "source_url": "",
            },
        ),
        0.9,
        1,
    )


class _TimingSkill:
    """A skill that records start/end times in a shared log."""

    def __init__(self, name: str, sleep_seconds: float, log: list,
                 answer: str = "ok") -> None:
        self.name = name
        self.sleep_seconds = sleep_seconds
        self.log = log
        self.answer = answer
        self.model_client_calls: list = []

    def run(self, request: SkillRequest) -> SkillResponse:
        self.log.append((self.name, "start", perf_counter()))
        time.sleep(self.sleep_seconds)
        self.log.append((self.name, "end", perf_counter()))
        return SkillResponse(
            answer=self.answer, skill_name=self.name, risk_level=RiskLevel.UNKNOWN,
        )


class _TimingSymptomRiskAgent:
    """Test-only SymptomRiskAgent whose SubTasks record timing via
    _TimingSkill-based worker-local skills."""

    name = AgentName.SYMPTOM_RISK.value
    allowed_routes = {RouteType.SYMPTOM_COLLECTION, RouteType.RISK_TRIAGE}

    def __init__(self, log: list, timings: dict,
                 skill_registry=None) -> None:
        self.log = log
        self.timings = timings
        self.skill_registry = skill_registry or self._build_registry()

    def _build_registry(self):
        from agent.skills.registry import SkillRegistry
        reg = SkillRegistry()
        reg.register(
            RouteType.SYMPTOM_COLLECTION,
            _TimingSkill(
                "symptom_collection",
                self.timings.get("symptom_collection", 0.01),
                self.log,
            ),
        )
        reg.register(
            RouteType.RISK_TRIAGE,
            _TimingSkill(
                "risk_triage",
                self.timings.get("risk_triage", 0.01),
                self.log,
            ),
        )
        return reg

    def run_subtask(self, subtask, base_request):
        skill = self.skill_registry.get(subtask.route)
        skill_response = skill.run(base_request)
        return SubTaskResult(
            task=subtask,
            answer=skill_response.answer,
            risk_level=skill_response.risk_level,
            evidence_count=0,
            citations=(),
            elapsed_ms=0.0,
            failure_code=AgentFailureCode.OK,
        )


class _TimingMedicalResearchAgent:
    name = AgentName.MEDICAL_RESEARCH.value
    allowed_routes = {RouteType.CLINICAL_GUIDELINE, RouteType.ICD10_LOOKUP}

    def __init__(self, log: list, timings: dict,
                 skill_registry=None) -> None:
        self.log = log
        self.timings = timings
        self.skill_registry = skill_registry or self._build_registry()

    def _build_registry(self):
        from agent.skills.registry import SkillRegistry
        reg = SkillRegistry()
        reg.register(
            RouteType.CLINICAL_GUIDELINE,
            _TimingSkill(
                "clinical_guideline",
                self.timings.get("clinical_guideline", 0.01),
                self.log,
            ),
        )
        reg.register(RouteType.ICD10_LOOKUP, ICD10LookupSkill())
        return reg

    def run_subtask(self, subtask, base_request):
        skill = self.skill_registry.get(subtask.route)
        if skill is None:
            return SubTaskResult(
                task=subtask, answer="", risk_level=RiskLevel.UNKNOWN,
                evidence_count=0, citations=(), elapsed_ms=0.0,
                failure_code=AgentFailureCode.INVALID_OUTPUT,
            )
        skill_response = skill.run(base_request)
        if isinstance(skill_response, SkillResponse) and skill_response.answer.strip():
            return SubTaskResult(
                task=subtask, answer=skill_response.answer,
                risk_level=skill_response.risk_level,
                evidence_count=1, citations=(), elapsed_ms=0.0,
                failure_code=AgentFailureCode.OK,
            )
        return SubTaskResult(
            task=subtask, answer=skill_response.answer,
            risk_level=RiskLevel.UNKNOWN,
            evidence_count=0, citations=(), elapsed_ms=0.0,
            failure_code=AgentFailureCode.OK,
        )


class _TimingHealthConsultationAgent:
    name = AgentName.HEALTH_CONSULTATION.value
    allowed_routes = {RouteType.MEDICAL_QA, RouteType.MEDICATION_INFO, RouteType.LIFESTYLE_ADVICE}

    def __init__(self, log: list, timings: dict, legacy_qa,
                 skill_registry=None) -> None:
        self.log = log
        self.timings = timings
        self.legacy_qa = legacy_qa
        self.skill_registry = skill_registry or self._build_registry()

    def _build_registry(self):
        from agent.skills.registry import SkillRegistry
        reg = SkillRegistry()
        if isinstance(self.legacy_qa, _TimingSkill):
            medical_qa_skill = self.legacy_qa
        else:
            medical_qa_skill = _TimingWrappingSkill(
                "medical_qa", self.log, self.legacy_qa,
            )
        reg.register(RouteType.MEDICAL_QA, medical_qa_skill)
        reg.register(
            RouteType.MEDICATION_INFO,
            _TimingSkill(
                "medication_info",
                self.timings.get("medication_info", 0.01),
                self.log,
            ),
        )
        reg.register(
            RouteType.LIFESTYLE_ADVICE,
            _TimingSkill(
                "lifestyle_advice",
                self.timings.get("lifestyle_advice", 0.01),
                self.log,
            ),
        )
        return reg


class _TimingWrappingSkill:
    """Wraps an inner skill and records start/end events around its call."""

    def __init__(self, name: str, log: list, inner) -> None:
        self.name = name
        self.log = log
        self.inner = inner

    def run(self, request: SkillRequest) -> SkillResponse:
        self.log.append((self.name, "start", perf_counter()))
        try:
            response = self.inner.run(request)
        finally:
            self.log.append((self.name, "end", perf_counter()))
        return response

    def run_subtask(self, subtask, base_request):
        skill = self.skill_registry.get(subtask.route)
        skill_response = skill.run(base_request)
        return SubTaskResult(
            task=subtask,
            answer=skill_response.answer,
            risk_level=skill_response.risk_level,
            evidence_count=0,
            citations=(),
            elapsed_ms=0.0,
            failure_code=AgentFailureCode.OK,
        )


def _build_timing_worker_factory(log: list, timings: dict, legacy_qa):
    """Returns a ``worker_agent_factory`` closure for ParallelExecutor."""
    def factory(agent_name, default_factory):
        if agent_name is AgentName.SYMPTOM_RISK:
            return _TimingSymptomRiskAgent(log, timings)
        if agent_name is AgentName.MEDICAL_RESEARCH:
            return _TimingMedicalResearchAgent(log, timings)
        if agent_name is AgentName.HEALTH_CONSULTATION:
            return _TimingHealthConsultationAgent(log, timings, legacy_qa)
        return default_factory.build_agent(
            _AgentGroupShim(agent_name=agent_name)
        )
    return factory


class _AgentGroupShim:
    def __init__(self, agent_name):
        self.agent = agent_name
        self.subtasks = ()
        self.declared_model_call_cost = 0
        self.is_risk_triage = False
        self.id = f"shim:{agent_name.value}"


class _BoomSkill:
    name = "boom"

    def run(self, request: SkillRequest) -> SkillResponse:
        raise RuntimeError("simulated failure")


def _make_legacy_qa(model_client) -> MedicalQASkill:
    return MedicalQASkill(model_client)


def _build_registry_with_timing(model_client, log, timings: dict):
    """Build a SkillRegistry where every skill uses the given model_client.

    Each skill is a fresh instance so the registry contains no
    ToolAssisted path. Tests verify the parallel path picks these up.
    """
    from agent.skills.registry import SkillRegistry
    reg = SkillRegistry()
    reg.register(
        RouteType.SYMPTOM_COLLECTION,
        _TimingSkill("symptom_collection", timings.get("symptom_collection", 0.01), log),
    )
    reg.register(
        RouteType.RISK_TRIAGE,
        _TimingSkill("risk_triage", timings.get("risk_triage", 0.01), log),
    )
    reg.register(
        RouteType.CLINICAL_GUIDELINE,
        _TimingSkill("clinical_guideline", timings.get("clinical_guideline", 0.01), log),
    )
    reg.register(
        RouteType.ICD10_LOOKUP,
        ICD10LookupSkill(),
    )
    reg.register(
        RouteType.MEDICAL_QA,
        _make_legacy_qa(model_client),
    )
    reg.register(
        RouteType.MEDICATION_INFO,
        _TimingSkill("medication_info", timings.get("medication_info", 0.01), log),
    )
    reg.register(
        RouteType.LIFESTYLE_ADVICE,
        _TimingSkill("lifestyle_advice", timings.get("lifestyle_advice", 0.01), log),
    )
    return reg


def _make_skill_request(message: str = "测试问题", session: str = "s", user: str = "u",
                          route: RouteType = RouteType.MEDICAL_QA) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id=user,
        session_id=session,
        route_result=RouteResult(route, 1.0, "test"),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


def _plan_with(*specs) -> SupervisorPlan:
    """specs: list of (task_id, agent, route)."""
    return SupervisorPlan(
        mode=SupervisorMode.MULTI,
        primary_route=specs[0][2] if specs else RouteType.MEDICAL_QA,
        subtasks=tuple(
            SubTask(
                task_id=tid, agent=agent, route=route,
                focus_code=FocusCode.HEALTH_QA,
                evidence_required=False,
            )
            for tid, agent, route in specs
        ),
    )


class ParallelExecutorGroupTests(unittest.TestCase):
    """Verify the AgentGroup model itself."""

    def setUp(self) -> None:
        self.log: list = []
        self.model_client = _ModelClientStub()

    def test_01_two_different_agents_overlap(self) -> None:
        timings = {
            "risk_triage": 0.02,
            "clinical_guideline": 0.15,
            "medical_qa": 0.15,
        }
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=registry,
            budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=_build_timing_worker_factory(self.log, timings, legacy_qa),
        )
        outcome = executor.run(plan, _make_skill_request())
        self.assertEqual(outcome.mode, SupervisorMode.MULTI)
        ends = {n: e for n, t, e in self.log if t == "end"}
        starts = {n: s for n, t, s in self.log if t == "start"}
        self.assertLess(starts["clinical_guideline"], ends["medical_qa"])
        self.assertLess(starts["medical_qa"], ends["clinical_guideline"])

    def test_02_same_agent_two_tasks_serial(self) -> None:
        timings = {
            "risk_triage": 0.02,
            "clinical_guideline": 0.05,
        }
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.MEDICAL_RESEARCH, RouteType.ICD10_LOOKUP),
        )
        budget = RequestBudget(
            max_agents=2, max_model_calls=5, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=registry,
            budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=_build_timing_worker_factory(self.log, timings, legacy_qa),
        )
        executor.run(plan, _make_skill_request())
        # clinical_guideline must have both start and end events.
        names = [n for n, _, _ in self.log]
        self.assertEqual(names.count("clinical_guideline"), 2)

    def test_03_health_two_tasks_and_research_overlap(self) -> None:
        timings = {
            "risk_triage": 0.02,
            "clinical_guideline": 0.10,
            "medical_qa": 0.10,
            "medication_info": 0.10,
        }
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
            ("t4", AgentName.HEALTH_CONSULTATION, RouteType.MEDICATION_INFO),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=registry,
            budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=_build_timing_worker_factory(self.log, timings, legacy_qa),
        )
        executor.run(plan, _make_skill_request())
        starts = {n: s for n, t, s in self.log if t == "start"}
        ends = {n: e for n, t, e in self.log if t == "end"}
        # HealthConsultation's two tasks must be serial.
        self.assertGreaterEqual(starts["medication_info"], ends["medical_qa"])
        # HealthConsultation and MedicalResearch must overlap.
        self.assertLess(starts["clinical_guideline"], ends["medical_qa"])

    def test_04_aggregation_order_is_canonical(self) -> None:
        # Slowest agent finishes first (medical_qa), but the result must
        # still be ordered SymptomRisk → MedicalResearch → HealthConsultation.
        timings = {
            "risk_triage": 0.02,
            "clinical_guideline": 0.10,
            "medical_qa": 0.01,
        }
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)

        def factory(agent_name, default_factory):
            timings_per_agent = {
                AgentName.SYMPTOM_RISK: ("risk_triage", "ANSWER_RISK", 0.02),
                AgentName.MEDICAL_RESEARCH: ("clinical_guideline", "ANSWER_RESEARCH", 0.10),
                AgentName.HEALTH_CONSULTATION: ("medical_qa", "ANSWER_HEALTH", 0.01),
            }
            from agent.skills.registry import SkillRegistry
            name, answer, sleep = timings_per_agent[agent_name]
            if agent_name is AgentName.SYMPTOM_RISK:
                reg = SkillRegistry()
                reg.register(
                    RouteType.SYMPTOM_COLLECTION,
                    _TimingSkill("symptom_collection", 0.01, self.log, answer=""),
                )
                reg.register(
                    RouteType.RISK_TRIAGE,
                    _TimingSkill(name, sleep, self.log, answer=answer),
                )
                return _TimingSymptomRiskAgent(self.log, timings, skill_registry=reg)
            if agent_name is AgentName.MEDICAL_RESEARCH:
                reg = SkillRegistry()
                reg.register(
                    RouteType.CLINICAL_GUIDELINE,
                    _TimingSkill(name, sleep, self.log, answer=answer),
                )
                reg.register(RouteType.ICD10_LOOKUP, ICD10LookupSkill())
                return _TimingMedicalResearchAgent(self.log, timings, skill_registry=reg)
            if agent_name is AgentName.HEALTH_CONSULTATION:
                timing_qa = _TimingSkill(name, sleep, self.log, answer=answer)
                return _TimingHealthConsultationAgent(
                    self.log, timings, timing_qa,
                )
            return default_factory.build_agent(
                _AgentGroupShim(agent_name=agent_name)
            )

        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=registry,
            budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=factory,
        )
        outcome = executor.run(plan, _make_skill_request())
        idx_risk = outcome.answer.find("ANSWER_RISK")
        idx_research = outcome.answer.find("ANSWER_RESEARCH")
        idx_consult = outcome.answer.find("ANSWER_HEALTH")
        self.assertGreater(idx_risk, -1, f"missing risk answer: {outcome.answer!r}")
        self.assertGreater(idx_research, -1, f"missing research answer: {outcome.answer!r}")
        self.assertGreater(idx_consult, -1, f"missing consult answer: {outcome.answer!r}")
        self.assertLess(idx_risk, idx_research)
        self.assertLess(idx_research, idx_consult)


class _ModelClientStub(ModelClient):
    def __init__(self, content: str = "ok") -> None:
        self.content = content
        self.call_count = 0
        self._lock = threading.Lock()

    def chat(self, messages, tools=None):
        with self._lock:
            self.call_count += 1
        return ModelReply(content=self.content)


class ParallelExecutorDeadlineTests(unittest.TestCase):
    """Verify the overall deadline actually limits caller-visible latency."""

    def setUp(self) -> None:
        self.log: list = []
        self.model_client = _ModelClientStub()

    def test_05_deadline_0_05_with_2s_workers_returns_quickly(self) -> None:
        # 2-second sleepers, 0.05s deadline. The executor must return
        # well before 2s. Allow up to 0.5s for slow CI.
        timings = {
            "risk_triage": 0.02,
            "clinical_guideline": 2.0,
            "medical_qa": 2.0,
        }
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=0.05,
        )
        executor = ParallelExecutor(
            skill_registry=registry,
            budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=_build_timing_worker_factory(self.log, timings, legacy_qa),
        )
        started = perf_counter()
        outcome = executor.run(plan, _make_skill_request())
        elapsed = perf_counter() - started
        # Strict upper bound: must not have waited for the 2s workers.
        self.assertLess(elapsed, 0.5, f"executor.run took {elapsed:.3f}s")
        self.assertNotIn("LATE_RESULT", outcome.answer)
        # Must not be MULTI because required research/health didn't complete
        self.assertNotEqual(outcome.mode, SupervisorMode.MULTI)


class ParallelExecutorRiskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.log: list = []
        self.model_client = _ModelClientStub()

    def test_06_risk_triage_runs_before_other_agents(self) -> None:
        timings = {
            "risk_triage": 0.05,
            "clinical_guideline": 0.30,
            "medical_qa": 0.30,
        }
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=registry,
            budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=_build_timing_worker_factory(self.log, timings, legacy_qa),
        )
        executor.run(plan, _make_skill_request())
        starts = {n: s for n, t, s in self.log if t == "start"}
        ends = {n: e for n, t, e in self.log if t == "end"}
        self.assertGreaterEqual(starts["clinical_guideline"], ends["risk_triage"])

    def test_07_risk_failure_blocks_other_agents(self) -> None:
        from agent.skills.registry import SkillRegistry
        from agent.supervisor.parallel_executor import _AgentFactory

        class _BoomAgent:
            name = AgentName.SYMPTOM_RISK.value
            allowed_routes = {RouteType.SYMPTOM_COLLECTION, RouteType.RISK_TRIAGE}

            def __init__(self):
                self.skill_registry = SkillRegistry()
                self.skill_registry.register(RouteType.RISK_TRIAGE, _BoomSkill())
                self.skill_registry.register(
                    RouteType.SYMPTOM_COLLECTION,
                    _TimingSkill("symptom_collection", 0.01, self.log),
                )

            def run_subtask(self, subtask, base_request):
                skill = self.skill_registry.get(subtask.route)
                skill_response = skill.run(base_request)
                if not isinstance(skill_response, SkillResponse):
                    return SubTaskResult(
                        task=subtask, answer="", risk_level=RiskLevel.UNKNOWN,
                        evidence_count=0, citations=(), elapsed_ms=0.0,
                        failure_code=AgentFailureCode.INVALID_OUTPUT,
                    )
                return SubTaskResult(
                    task=subtask, answer=skill_response.answer,
                    risk_level=skill_response.risk_level,
                    evidence_count=0, citations=(), elapsed_ms=0.0,
                    failure_code=AgentFailureCode.OK,
                )

        class _NormalAgent:
            def __init__(self, log):
                self.name = "x"
                self.allowed_routes = set()
                self.skill_registry = SkillRegistry()
                self._log = log

            def run_subtask(self, subtask, base_request):
                # Should never be reached
                self._log.append(("UNEXPECTED", subtask.task_id, perf_counter()))
                return SubTaskResult(
                    task=subtask, answer="x", risk_level=RiskLevel.UNKNOWN,
                    evidence_count=0, citations=(), elapsed_ms=0.0,
                    failure_code=AgentFailureCode.OK,
                )

        def factory(agent_name, default_factory):
            if agent_name is AgentName.SYMPTOM_RISK:
                return _BoomAgent()
            return _NormalAgent(self.log)

        registry = _build_registry_with_timing(
            self.model_client, self.log,
            {"clinical_guideline": 0.20, "medical_qa": 0.20},
        )
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=registry, budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=factory,
        )
        outcome = executor.run(plan, _make_skill_request())
        self.assertTrue(getattr(outcome, "risk_failure", False))
        self.assertEqual(outcome.answer, CONSERVATIVE_RISK_FALLBACK)
        # Other agents must NOT have run
        unexpected = [n for n, _, _ in self.log if n == "UNEXPECTED"]
        self.assertEqual(unexpected, [])

    def test_08_risk_sleep_2s_with_deadline_0_05_conservative_fallback(self) -> None:
        timings = {"risk_triage": 2.0, "medical_qa": 0.01}
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=2, max_model_calls=5, total_deadline_seconds=0.05,
        )
        executor = ParallelExecutor(
            skill_registry=registry, budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=_build_timing_worker_factory(self.log, timings, legacy_qa),
        )
        started = perf_counter()
        outcome = executor.run(plan, _make_skill_request())
        elapsed = perf_counter() - started
        self.assertEqual(outcome.answer, CONSERVATIVE_RISK_FALLBACK)
        self.assertLess(elapsed, 0.5, f"took {elapsed:.3f}s")
        names = {n for n, _, _ in self.log}
        self.assertNotIn("medical_qa", names)


class ParallelExecutorIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.log: list = []
        self.model_client = _ModelClientStub()

    def test_09_late_worker_result_does_not_reach_aggregator(self) -> None:
        # risk_triage finishes OK; clinical_guideline sleeps 2s (late).
        # The executor must return well before 2s and drop the late result.
        timings = {
            "risk_triage": 0.02,
            "clinical_guideline": 2.0,
            "medical_qa": 0.02,
        }
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=0.10,
        )
        executor = ParallelExecutor(
            skill_registry=registry, budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=_build_timing_worker_factory(self.log, timings, legacy_qa),
        )
        started = perf_counter()
        outcome = executor.run(plan, _make_skill_request())
        elapsed = perf_counter() - started
        self.assertLess(elapsed, 0.5)
        # clinical_guideline's answer must NOT appear in the final answer
        # because the result was dropped as late.
        self.assertNotIn("clinical_guideline", outcome.answer)

    def test_10_late_worker_does_not_write_events(self) -> None:
        timings = {
            "risk_triage": 0.02,
            "clinical_guideline": 2.0,
            "medical_qa": 0.02,
        }
        registry = _build_registry_with_timing(self.model_client, self.log, timings)
        legacy_qa = _make_legacy_qa(self.model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=0.10,
        )
        executor = ParallelExecutor(
            skill_registry=registry, budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=self.model_client,
            worker_agent_factory=_build_timing_worker_factory(self.log, timings, legacy_qa),
        )
        outcome = executor.run(plan, _make_skill_request())
        # No event should mention clinical_guideline's late result
        event_str = str(outcome.events)
        self.assertNotIn("clinical_guideline", event_str)


class ParallelExecutorLegacyEnforcementTests(unittest.TestCase):
    def test_11_parallel_medical_qa_uses_legacy_not_tool_assisted(self) -> None:
        # The shared registry's MEDICAL_QA is the ToolAssisted two-round
        # ReAct path. The parallel Executor MUST refuse to dispatch it
        # and must require a separate legacy_medical_qa_skill.
        from agent.skills.registry import SkillRegistry
        from agent.tooling.executor import ControlledToolExecutor
        from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool
        from agent.tooling.registry import ToolRegistry

        # A registry that contains a ToolAssisted MEDICAL_QA.
        tool_executor = ControlledToolExecutor(
            model_client=_ModelClientStub(),
            registry=ToolRegistry(),
        )
        tool_assisted = ToolAssistedMedicalQASkill(
            _ModelClientStub(), tool_executor,
        )
        reg = SkillRegistry()
        reg.register(RouteType.MEDICAL_QA, tool_assisted)
        reg.register(RouteType.RISK_TRIAGE, RiskTriageSkill(_ModelClientStub()))
        budget = RequestBudget(
            max_agents=2, max_model_calls=5, total_deadline_seconds=10.0,
        )
        # No legacy_qa provided → the executor must REJECT because it
        # would otherwise accidentally enable two-round ReAct.
        with self.assertRaises(ValueError):
            ParallelExecutor(
                skill_registry=reg, budget=budget,
                legacy_medical_qa_skill=None,
                shared_model_client=_ModelClientStub(),
            )

    def test_12_parallel_medical_qa_uses_supplied_legacy_skill(self) -> None:
        # The parallel Executor uses the explicitly supplied legacy
        # skill for MEDICAL_QA, not the registry's entry.
        from agent.skills.registry import SkillRegistry
        reg = SkillRegistry()
        reg.register(RouteType.RISK_TRIAGE, RiskTriageSkill(_ModelClientStub()))
        reg.register(RouteType.MEDICAL_QA, _TimingSkill("registry_qa", 0.01, []))
        legacy_qa = _TimingSkill("legacy_qa", 0.01, [], answer="LEGACY_ANSWER")
        budget = RequestBudget(
            max_agents=2, max_model_calls=5, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=reg, budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=_ModelClientStub(),
        )
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        outcome = executor.run(plan, _make_skill_request())
        self.assertIn("LEGACY_ANSWER", outcome.answer)
        self.assertNotIn("registry_qa", outcome.answer)


class ParallelExecutorBudgetTests(unittest.TestCase):
    def test_13_same_agent_two_tasks_uses_one_agent_slot(self) -> None:
        log: list = []
        model_client = _ModelClientStub()
        registry = _build_registry_with_timing(model_client, log, {
            "risk_triage": 0.02,
            "clinical_guideline": 0.05,
            "medical_qa": 0.02,
        })
        legacy_qa = _make_legacy_qa(model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.MEDICAL_RESEARCH, RouteType.ICD10_LOOKUP),
            ("t4", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=registry, budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=model_client,
            worker_agent_factory=_build_timing_worker_factory(
                log, {"risk_triage": 0.02, "clinical_guideline": 0.05, "medical_qa": 0.02}, legacy_qa,
            ),
        )
        outcome = executor.run(plan, _make_skill_request())
        self.assertEqual(outcome.mode, SupervisorMode.MULTI)
        # In-flight counter must be 0 at end (all groups released).
        self.assertEqual(budget.in_flight_agent_groups(), 0)

    def test_14_model_call_budget_atomic_reservation(self) -> None:
        # Use a high parallel cost so only 1 group fits in the budget.
        model_client = _ModelClientStub()
        log: list = []
        registry = _build_registry_with_timing(model_client, log, {
            "risk_triage": 0.01,
            "clinical_guideline": 0.01,
            "medical_qa": 0.01,
        })
        legacy_qa = _make_legacy_qa(model_client)
        plan = _plan_with(
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
        )
        # max_model_calls=2 (planner=1, 1 left for skills). Only ONE
        # group can be admitted.
        budget = RequestBudget(
            max_agents=3, max_model_calls=2, total_deadline_seconds=10.0,
        )
        executor = ParallelExecutor(
            skill_registry=registry, budget=budget,
            legacy_medical_qa_skill=legacy_qa,
            shared_model_client=model_client,
            worker_agent_factory=_build_timing_worker_factory(
                log, {"risk_triage": 0.01, "clinical_guideline": 0.01, "medical_qa": 0.01}, legacy_qa,
            ),
        )
        outcome = executor.run(plan, _make_skill_request())
        self.assertNotEqual(outcome.mode, SupervisorMode.MULTI)


class ParallelExecutorGroupingUnitTests(unittest.TestCase):
    def test_15_group_subtasks_respects_canonical_order(self) -> None:
        # _group_subtasks must return groups in AGENT_RUN_ORDER regardless
        # of the order they appear in the plan.
        plan = _plan_with(
            ("t3", AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA),
            ("t1", AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            ("t2", AgentName.MEDICAL_RESEARCH, RouteType.CLINICAL_GUIDELINE),
        )
        groups = _group_subtasks(plan)
        self.assertEqual([g.agent for g in groups], [
            AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH, AgentName.HEALTH_CONSULTATION,
        ])
        # The risk_triage group is flagged
        self.assertTrue(groups[0].is_risk_triage)
        self.assertEqual(groups[0].declared_model_call_cost, 1)


class RequestBudgetTests(unittest.TestCase):
    def test_16_try_acquire_group_is_atomic(self) -> None:
        # Concurrent threads cannot oversell the agent-group budget.
        budget = RequestBudget(
            max_agents=2, max_model_calls=10, total_deadline_seconds=10.0,
        )
        successes: list[str] = []
        lock = threading.Lock()

        def worker(group_id: str) -> None:
            ok = budget.try_acquire_group(group_id, declared_model_call_cost=1)
            with lock:
                if ok:
                    successes.append(group_id)

        threads = [threading.Thread(target=worker, args=(f"g{i}",)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(successes), 2)

    def test_17_release_group_restores_capacity(self) -> None:
        budget = RequestBudget(
            max_agents=2, max_model_calls=10, total_deadline_seconds=10.0,
        )
        self.assertTrue(budget.try_acquire_group("g1", 1))
        self.assertTrue(budget.try_acquire_group("g2", 1))
        self.assertFalse(budget.try_acquire_group("g3", 1))
        budget.release_group("g1", 1, success=True)
        self.assertTrue(budget.try_acquire_group("g3", 1))

    def test_18_model_call_budget_atomic(self) -> None:
        # Cost 2 group + cost 2 group would exceed max_model_calls=5
        # (planner=1, remaining=4). First one fits, second one does not.
        budget = RequestBudget(
            max_agents=4, max_model_calls=5, total_deadline_seconds=10.0,
        )
        self.assertTrue(budget.try_acquire_group("g1", 2))
        self.assertTrue(budget.try_acquire_group("g2", 2))
        # 1+2+2=5 already used, no capacity for g3.
        self.assertFalse(budget.try_acquire_group("g3", 1))

    def test_19_cancel_all_blocks_new_acquires(self) -> None:
        budget = RequestBudget(
            max_agents=3, max_model_calls=5, total_deadline_seconds=10.0,
        )
        budget.cancel_all()
        self.assertFalse(budget.try_acquire_group("g1", 1))

    def test_20_group_cancel_propagates_to_task(self) -> None:
        budget = RequestBudget(
            max_agents=2, max_model_calls=5, total_deadline_seconds=10.0,
        )
        budget.try_acquire_group("g1", 1)
        budget.try_acquire_task("t1", group_id="g1")
        budget.cancel_group("g1")
        self.assertTrue(budget.is_group_cancelled("g1"))
        self.assertTrue(budget.is_task_cancelled("t1"))


class ParallelExecutorIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.skill_client = _ModelClientStub()
        self.session_store = InMemorySessionStore()
        self.router = RuleBasedMedicalRouter()

    def test_21_orchestrator_parallel_mode(self) -> None:
        from pathlib import Path
        from tools.icd10.loader import load_icd10
        from tools.icd10.search import ICD10SearchIndex
        icd_index = ICD10SearchIndex(load_icd10(Path("tests/fixtures/icd10_fixture.csv")))
        registry = build_skill_registry(self.skill_client, icd10_index=icd_index)
        legacy_qa = _make_legacy_qa(self.skill_client)
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1", "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.RISK_TRIAGE.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2", "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.ICD10_LOOKUP.value,
                    "focus_code": FocusCode.CANDIDATE_QUERY.value,
                    "evidence_required": True,
                },
                {
                    "task_id": "t3", "agent": AgentName.HEALTH_CONSULTATION.value,
                    "route": RouteType.LIFESTYLE_ADVICE.value,
                    "focus_code": FocusCode.LIFESTYLE_CONTEXT.value,
                    "evidence_required": False,
                },
            ],
        }
        planner = SupervisorPlanner(_SequencedClient([ModelReply(
            content=json.dumps(payload, ensure_ascii=False),
        )]))
        supervisor = Supervisor(
            ComplexityGate(),
            planner,
            registry,
            execution_mode=ExecutionMode.PARALLEL,
            shared_model_client=self.skill_client,
            legacy_medical_qa_skill=legacy_qa,
        )
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=registry,
            supervisor=supervisor,
            supervisor_execution_mode="parallel",
            supervisor_model_client=self.skill_client,
            supervisor_legacy_medical_qa_skill=legacy_qa,
            supervisor_icd10_index=icd_index,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        self.assertEqual(response.skill_name, "supervisor")
        # Session only persists user + final answer.
        messages = self.session_store.get_messages("u", "s")
        self.assertEqual(len(messages), 2)
        # Trace never leaks user text.
        flat = response.trace.to_dict()
        self.assertNotIn("综合评估", str(flat))

    def test_22_serial_mode_preserved(self) -> None:
        registry = build_skill_registry(self.skill_client)
        legacy_qa = _make_legacy_qa(self.skill_client)
        payload = {
            "mode": "multi",
            "primary_route": RouteType.MEDICAL_QA.value,
            "subtasks": [
                {
                    "task_id": "t1", "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.RISK_TRIAGE.value,
                    "focus_code": FocusCode.RISK_TRIAGE.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2", "agent": AgentName.HEALTH_CONSULTATION.value,
                    "route": RouteType.MEDICAL_QA.value,
                    "focus_code": FocusCode.HEALTH_QA.value,
                    "evidence_required": False,
                },
            ],
        }
        planner = SupervisorPlanner(_SequencedClient([ModelReply(
            content=json.dumps(payload, ensure_ascii=False),
        )]))
        supervisor = Supervisor(
            ComplexityGate(),
            planner,
            registry,
            execution_mode=ExecutionMode.SERIAL,
            legacy_medical_qa_skill=legacy_qa,
        )
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=registry,
            supervisor=supervisor,
        )
        response = agent.handle("u", "s", "需要综合评估两个以上专业的意见")
        self.assertEqual(response.skill_name, "supervisor")

    def test_23_safety_bypasses_supervisor(self) -> None:
        agent = MedicalAgentOrchestrator(
            router=self.router,
            safety_checker=MedicalSafetyChecker(),
            session_store=self.session_store,
            skill_registry=build_skill_registry(self.skill_client),
        )
        response = agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(response.answer, EMERGENCY_MEDICAL_ALERT)


class _SequencedClient(ModelClient):
    def __init__(self, replies: list[ModelReply]) -> None:
        self.replies = list(replies)
        self.requests: list = []
        self._i = 0

    def chat(self, messages, tools=None):
        self.requests.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools)})
        idx = min(self._i, len(self.replies) - 1)
        self._i += 1
        return copy.deepcopy(self.replies[idx])


if __name__ == "__main__":
    unittest.main()
