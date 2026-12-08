from __future__ import annotations

import unittest

from agent.orchestrator import MedicalAgentOrchestrator
from agent.safety import MedicalSafetyChecker
from agent.schemas import RiskLevel, RouteResult, RouteType, SkillResponse
from agent.session_store import InMemorySessionStore


class _FixedRouter:
    def route(self, user_message: str) -> RouteResult:
        return RouteResult(RouteType.MEDICAL_QA, 1.0, "test route")


class _FixedSkill:
    name = "medical_qa"

    def run(self, request: object) -> SkillResponse:
        return SkillResponse("测试回答", self.name, risk_level=RiskLevel.LOW)


def _build_orchestrator() -> MedicalAgentOrchestrator:
    return MedicalAgentOrchestrator(
        router=_FixedRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(),
        medical_qa_skill=_FixedSkill(),
    )


class RequestIdCompatibilityTests(unittest.TestCase):
    def test_omitted_request_id_keeps_internal_generation(self) -> None:
        response = _build_orchestrator().handle("user", "session", "什么是高血压？")

        self.assertTrue(response.trace.request_id)
        self.assertEqual(len(response.trace.request_id), 32)

    def test_explicit_request_id_is_preserved_in_trace(self) -> None:
        response = _build_orchestrator().handle(
            "user", "session", "什么是高血压？", request_id="http-request-123"
        )

        self.assertEqual(response.trace.request_id, "http-request-123")


if __name__ == "__main__":
    unittest.main()
