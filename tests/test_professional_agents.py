"""Tests for the three professional agents (thin adapters over Skills)."""

from __future__ import annotations

import unittest

from agent.model_client import ModelClient, ModelReply
from agent.rag_context import RetrieverProtocol
from agent.schemas import (
    MessageRole,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
)
from agent.skills.factory import build_skill_registry
from agent.skills.registry import SkillRegistry
from agent.supervisor.contracts import (
    AgentFailureCode,
    AgentName,
    FocusCode,
    SubTask,
)
from agent.supervisor.professional_agents import (
    HealthConsultationAgent,
    MedicalResearchAgent,
    SymptomRiskAgent,
    build_agent,
)
from rag.schemas import DocumentChunk
from rag.schemas import SearchHit
from rag.vector_store import InMemoryVectorStore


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


class _FakeRetriever(RetrieverProtocol):
    def __init__(self, hits=None) -> None:
        self.vector_store = InMemoryVectorStore()
        self.hits = list(hits or [])

    def retrieve(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        return list(self.hits[:top_k])


def _request(message: str = "测试问题", route: RouteType = RouteType.MEDICAL_QA) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id="u",
        session_id="s",
        route_result=RouteResult(route, 1.0, "supervisor:test"),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


def _subtask(agent: AgentName, route: RouteType, focus: FocusCode = FocusCode.HEALTH_QA) -> SubTask:
    return SubTask(
        task_id="t1",
        agent=agent,
        route=route,
        focus_code=focus,
        evidence_required=True,
    )


class SymptomRiskAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        client = ModelClientStub("ok")
        self.registry = build_skill_registry(client)

    def test_01_risk_triage_uses_skill_answer(self) -> None:
        agent = SymptomRiskAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, FocusCode.RISK_TRIAGE),
            _request("我最近胸闷得厉害需要去医院吗？", RouteType.RISK_TRIAGE),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.OK)
        self.assertEqual(result.task.route, RouteType.RISK_TRIAGE)
        self.assertNotEqual(result.answer, "")

    def test_02_symptom_collection_uses_skill_answer(self) -> None:
        agent = SymptomRiskAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.SYMPTOM_RISK, RouteType.SYMPTOM_COLLECTION, FocusCode.SYMPTOM_ORGANISATION),
            _request("我最近头晕"),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.OK)

    def test_03_route_not_allowed_returns_failure(self) -> None:
        agent = SymptomRiskAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.SYMPTOM_RISK, RouteType.MEDICAL_QA),
            _request(),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.ROUTE_NOT_ALLOWED)

    def test_04_skill_raises_returns_failure(self) -> None:
        registry = SkillRegistry()
        registry.register(RouteType.RISK_TRIAGE, _BoomSkill())
        agent = SymptomRiskAgent(registry)
        result = agent.run_subtask(
            _subtask(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            _request(),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.SKILL_RAISED)

    def test_05_does_not_leak_user_text(self) -> None:
        agent = SymptomRiskAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE),
            _request("PRIVATE_USER_TOKEN_ABC"),
        )
        flat = str(result.__dict__)
        self.assertNotIn("PRIVATE_USER_TOKEN_ABC", flat)


class MedicalResearchAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        client = ModelClientStub("ok")
        self.registry = build_skill_registry(client)

    def test_06_icd10_lookup_returns_candidates(self) -> None:
        from pathlib import Path
        from tools.icd10.loader import load_icd10
        from tools.icd10.search import ICD10SearchIndex
        index = ICD10SearchIndex(load_icd10(Path("tests/fixtures/icd10_fixture.csv")))
        client = ModelClientStub("ok")
        registry = build_skill_registry(client, icd10_index=index)
        agent = MedicalResearchAgent(registry)
        result = agent.run_subtask(
            _subtask(AgentName.MEDICAL_RESEARCH, RouteType.ICD10_LOOKUP, FocusCode.CANDIDATE_QUERY),
            _request("高血压"),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.OK)
        self.assertGreaterEqual(result.evidence_count, 1)

    def test_07_route_not_allowed_returns_failure(self) -> None:
        agent = MedicalResearchAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.MEDICAL_RESEARCH, RouteType.MEDICAL_QA),
            _request(),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.ROUTE_NOT_ALLOWED)

    def test_08_missing_skill_returns_invalid_output(self) -> None:
        registry = SkillRegistry()
        agent = MedicalResearchAgent(registry)
        result = agent.run_subtask(
            _subtask(AgentName.MEDICAL_RESEARCH, RouteType.ICD10_LOOKUP),
            _request(),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.INVALID_OUTPUT)


class HealthConsultationAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        client = ModelClientStub("ok")
        self.registry = build_skill_registry(client)

    def test_09_medical_qa_legacy_skill_path(self) -> None:
        agent = HealthConsultationAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.HEALTH_CONSULTATION, RouteType.MEDICAL_QA, FocusCode.HEALTH_QA),
            _request("什么是高血压？"),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.OK)
        self.assertNotEqual(result.answer, "")

    def test_10_medication_info_uses_skill(self) -> None:
        agent = HealthConsultationAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.HEALTH_CONSULTATION, RouteType.MEDICATION_INFO, FocusCode.MEDICATION_CONTEXT),
            _request("布洛芬的副作用是什么？"),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.OK)

    def test_11_lifestyle_advice_uses_skill(self) -> None:
        agent = HealthConsultationAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.HEALTH_CONSULTATION, RouteType.LIFESTYLE_ADVICE, FocusCode.LIFESTYLE_CONTEXT),
            _request("如何通过饮食控制体重？"),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.OK)

    def test_12_route_not_allowed(self) -> None:
        agent = HealthConsultationAgent(self.registry)
        result = agent.run_subtask(
            _subtask(AgentName.HEALTH_CONSULTATION, RouteType.RISK_TRIAGE),
            _request(),
        )
        self.assertEqual(result.failure_code, AgentFailureCode.ROUTE_NOT_ALLOWED)


class BuildAgentFactoryTests(unittest.TestCase):
    def setUp(self) -> None:
        client = ModelClientStub("ok")
        self.registry = build_skill_registry(client)

    def test_13_factory_dispatches_by_name(self) -> None:
        self.assertIsInstance(
            build_agent(AgentName.SYMPTOM_RISK, self.registry), SymptomRiskAgent)
        self.assertIsInstance(
            build_agent(AgentName.MEDICAL_RESEARCH, self.registry), MedicalResearchAgent)
        self.assertIsInstance(
            build_agent(AgentName.HEALTH_CONSULTATION, self.registry), HealthConsultationAgent)

    def test_14_factory_rejects_unknown_name(self) -> None:
        with self.assertRaises(ValueError):
            build_agent("no_such_agent", self.registry)  # type: ignore[arg-type]


class ModelClientStub(ModelClient):
    def __init__(self, content: str) -> None:
        self.content = content

    def chat(self, messages, tools=None):
        return ModelReply(content=self.content)


class _BoomSkill:
    name = "boom_skill"

    def run(self, request: SkillRequest):
        raise RuntimeError("private failure inside skill")
