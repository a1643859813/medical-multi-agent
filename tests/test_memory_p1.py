"""Tests for Track B (Ticket P1): Structured Long-Term Memory, Conflict Overwrite, Isolation & REST API."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from agent.memory import MemoryService, build_context
from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from app.main import create_app


def _make_orchestrator_with_memory() -> tuple[MedicalAgentOrchestrator, MemoryService]:
    svc = MemoryService(db_path=":memory:")
    model = MockModelClient(ModelReply(content="好的，已收到。"))
    orch = MedicalAgentOrchestrator(
        router=RuleBasedMedicalRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(max_messages=20),
        medical_qa_skill=MedicalQASkill(model),
        memory_service=svc,
    )
    return orch, svc


class MemoryP1StructuredAndIsolationTests(unittest.TestCase):
    def test_structured_slots_overwrite_and_allergy_deletion(self) -> None:
        svc = MemoryService(db_path=":memory:")
        # Default opt-in: no write before consent.
        blocked = svc.process_write_intent("u1", "请记住我对青霉素过敏，有高血压病史5年，每天吃氨氯地平5mg。")
        self.assertFalse(blocked["written"])

        svc.update_consent("u1", memory_enabled=True, allow_health_context=True, allow_profile=True)
        res = svc.process_write_intent("u1", "请记住我对青霉素过敏，有高血压病史5年，每天吃氨氯地平5mg。")
        self.assertTrue(res["written"])
        records = {r.key: r.value for r in svc.list_memories("u1") if r.status.value == "active"}
        self.assertIn("allergy", records)
        self.assertIn("chronic_condition", records)
        self.assertIn("medication", records)
        self.assertIn("青霉素过敏", records["allergy"])
        self.assertIn("氨氯地平", records["medication"])

        # Conflict update: switch medication to valsartan.
        svc.process_write_intent("u1", "更新一下，我现在的降压药改成缬沙坦80mg了。")
        updated = {r.key: r.value for r in svc.list_memories("u1") if r.status.value == "active"}
        self.assertIn("缬沙坦", updated["medication"])
        self.assertNotIn("氨氯地平", updated["medication"])

        # Allergy negation / deletion: user states they are actually NOT allergic to penicillin.
        svc.process_write_intent("u1", "其实我对青霉素不过敏，帮我清除过敏记录。")
        after_del = {r.key: r.value for r in svc.list_memories("u1") if r.status.value == "active"}
        self.assertNotIn("allergy", after_del)
        # Other slots remain intact!
        self.assertIn("chronic_condition", after_del)

    def test_memory_context_sanitizes_citation_markers_for_rag_isolation(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u2", memory_enabled=True, allow_health_context=True)
        svc.process_write_intent("u2", "请记住医生确诊我需要每天吃[1]氨氯地平5mg[2]。")
        ctx = svc.build_context("u2", "health_consultation", "高血压")
        self.assertIn("非医学指南引用", ctx)
        self.assertNotIn("[1]", ctx)
        self.assertNotIn("[2]", ctx)
        self.assertIn("(1)", ctx)

    def test_memory_rest_api_consent_list_and_delete(self) -> None:
        orch, svc = _make_orchestrator_with_memory()
        app = create_app(orchestrator=orch)
        with TestClient(app) as client:
            r0 = client.get("/v1/memory/consent", params={"user_id": "u_api"})
            self.assertEqual(r0.status_code, 200)
            self.assertFalse(r0.json()["memory_enabled"])

            # Listing before opt-in returns empty list.
            r_list0 = client.get("/v1/memory", params={"user_id": "u_api"})
            self.assertEqual(r_list0.status_code, 200)
            self.assertEqual(r_list0.json()["records"], [])

            # Opt in via PUT.
            r_put = client.put(
                "/v1/memory/consent",
                json={"user_id": "u_api", "memory_enabled": True, "allow_health_context": True},
            )
            self.assertEqual(r_put.status_code, 200)
            self.assertTrue(r_put.json()["memory_enabled"])

            svc.process_write_intent("u_api", "请记住我对头孢过敏，每天吃二甲双胍0.5g。")
            r_list1 = client.get("/v1/memory", params={"user_id": "u_api"})
            self.assertEqual(r_list1.status_code, 200)
            recs = r_list1.json()["records"]
            self.assertGreaterEqual(len(recs), 2)

            # Delete single record.
            target_id = recs[0]["memory_id"]
            r_del1 = client.delete(f"/v1/memory/{target_id}", params={"user_id": "u_api"})
            self.assertEqual(r_del1.status_code, 200)
            self.assertEqual(len(client.get("/v1/memory", params={"user_id": "u_api"}).json()["records"]), len(recs) - 1)

            # Forget all.
            r_del_all = client.delete("/v1/memory", params={"user_id": "u_api"})
            self.assertEqual(r_del_all.status_code, 200)
            self.assertEqual(client.get("/v1/memory", params={"user_id": "u_api"}).json()["records"], [])


if __name__ == "__main__":
    unittest.main()
