"""Regression tests for P0 fix: per-category memory consent consistency on read paths."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from agent.memory import MemoryCandidate, MemoryService, MemoryType, Sensitivity, SourceType
from agent.model_client import ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from app.main import create_app


class _CapturingModelClient:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, tools=None):
        self.calls.append(list(messages))
        return ModelReply(content="一般健康知识参考，请遵医嘱。")


class MemoryCategoryConsentReadConsistencyTests(unittest.TestCase):
    def test_revoking_category_consent_blocks_agent_retrieval_and_context(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent(
            "u_cat",
            memory_enabled=True,
            allow_profile=True,
            allow_health_context=True,
            allow_goals=True,
            allow_episodes=True,
        )
        svc.process_write_intent("u_cat", "请记住我对青霉素过敏。")
        svc.process_write_intent("u_cat", "请记住我的回答偏好是简洁。")
        svc.process_write_intent("u_cat", "请记住我的目标是减重5公斤。")

        # Baseline: all three categories readable by health_consultation.
        before_types = {r.memory_type for r in svc.retrieve_for_agent("u_cat", "health_consultation", "青霉素 偏好 目标")}
        self.assertIn(MemoryType.HEALTH_CONTEXT, before_types)
        self.assertIn(MemoryType.PROFILE, before_types)
        self.assertIn(MemoryType.GOAL, before_types)

        # Revoke only allow_health_context while keeping memory_enabled=True.
        svc.update_consent("u_cat", allow_health_context=False)
        after_hc = svc.retrieve_for_agent("u_cat", "health_consultation", "青霉素 过敏 偏好 目标")
        self.assertTrue(all(r.memory_type is not MemoryType.HEALTH_CONTEXT for r in after_hc))
        self.assertIn(MemoryType.PROFILE, {r.memory_type for r in after_hc})

        # medical_research only views HEALTH_CONTEXT -> must return empty.
        self.assertEqual(svc.retrieve_for_agent("u_cat", "medical_research", "青霉素"), [])
        ctx = svc.build_context("u_cat", "health_consultation", "青霉素")
        self.assertNotIn("青霉素", ctx)

        # Re-enabling restores visibility without data loss.
        svc.update_consent("u_cat", allow_health_context=True)
        restored = svc.retrieve_for_agent("u_cat", "medical_research", "青霉素")
        self.assertGreaterEqual(len(restored), 1)
        self.assertTrue(any("青霉素" in r.value for r in restored))

    def test_revoking_episodes_blocks_episodic_read_for_symptom_risk(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u_ep", memory_enabled=True, allow_episodes=True, allow_health_context=True)
        rec, status = svc.manager.write_candidate(
            "u_ep",
            MemoryCandidate(
                MemoryType.EPISODIC,
                "recent_followup",
                "上周复查血压偏高",
                SourceType.USER_REPORTED,
                Sensitivity.MEDIUM,
                0.8,
            ),
        )
        self.assertEqual(status, "ok")
        self.assertIsNotNone(rec)
        self.assertEqual(len(svc.retrieve_for_agent("u_ep", "symptom_risk", "血压")), 1)

        svc.disable_memory_type("u_ep", MemoryType.EPISODIC)
        self.assertEqual(svc.retrieve_for_agent("u_ep", "symptom_risk", "血压"), [])

    def test_rest_list_memories_enforces_per_category_consent(self) -> None:
        svc = MemoryService(db_path=":memory:")
        model = _CapturingModelClient()
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            medical_qa_skill=MedicalQASkill(model),
            memory_service=svc,
        )
        app = create_app(orchestrator=orch)
        with TestClient(app) as client:
            client.put(
                "/v1/memory/consent",
                json={
                    "user_id": "u_rest",
                    "memory_enabled": True,
                    "allow_profile": True,
                    "allow_health_context": True,
                    "allow_goals": True,
                },
            )
            svc.process_write_intent("u_rest", "请记住我对头孢过敏。")
            svc.process_write_intent("u_rest", "请记住我的回答偏好是简洁。")
            all_recs = client.get("/v1/memory", params={"user_id": "u_rest"}).json()["records"]
            self.assertIn("health_context", {r["memory_type"] for r in all_recs})
            self.assertIn("profile", {r["memory_type"] for r in all_recs})

            # Revoke health_context via API; REST list must not leak health_context.
            client.put(
                "/v1/memory/consent",
                json={"user_id": "u_rest", "allow_health_context": False},
            )
            filtered_recs = client.get("/v1/memory", params={"user_id": "u_rest"}).json()["records"]
            self.assertNotIn("health_context", {r["memory_type"] for r in filtered_recs})
            self.assertIn("profile", {r["memory_type"] for r in filtered_recs})

            # Orchestrator prompt must not receive revoked health_context either.
            orch.handle("u_rest", "s1", "高血压是什么？")
            self.assertTrue(model.calls)
            prompt_blob = "\n".join(m["content"] for m in model.calls[-1])
            self.assertNotIn("头孢过敏", prompt_blob)
            self.assertIn("简洁", prompt_blob)


if __name__ == "__main__":
    unittest.main()
