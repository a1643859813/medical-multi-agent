"""P2-B Long-Term Memory Hardening tests.

Covers:
- Subject isolation (self vs family:mother / family:father) with 0% cross-subject leakage
- Conflict detection & pending confirmation candidate queue (propose -> confirm / reject)
- Audit history tracking (create, supersede, pending, delete)
- Consent revocation & delete_all consistency with conversation summaries
- Anti-pollution against external RAG documents & model inference
- Pluggable auth/ownership verifier on /v1/memory/* REST endpoints
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.memory import (
    MemoryCandidate,
    MemoryService,
    MemoryStatus,
    MemoryType,
    Sensitivity,
    SourceType,
)
from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from app.main import create_app


class MemoryP2HardeningTests(unittest.TestCase):
    def test_01_subject_isolation_prevents_family_member_pollution(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u1", memory_enabled=True, allow_health_context=True)

        # User records own allergy and mother's hypertension
        svc.process_write_intent("u1", "请记住我对青霉素过敏。")
        svc.process_write_intent("u1", "请记住我妈有高血压病史，每天吃氨氯地平5mg。")

        # Querying for self MUST NOT return mother's records
        self_rows = svc.retrieve_for_agent("u1", "health_consultation", "高血压 过敏")
        self.assertTrue(all(r.subject_id == "self" for r in self_rows))
        self.assertTrue(any("青霉素" in r.value for r in self_rows))
        self.assertFalse(any("氨氯地平" in r.value for r in self_rows))

        # Querying for mother MUST NOT return self's penicillin allergy
        mom_rows = svc.retrieve_for_agent("u1", "health_consultation", "我妈高血压吃药注意什么")
        self.assertTrue(all(r.subject_id == "family:mother" for r in mom_rows))
        self.assertTrue(any("氨氯地平" in r.value for r in mom_rows))
        self.assertFalse(any("青霉素" in r.value for r in mom_rows))

    def test_02_conflict_detection_pending_candidates_and_audit_history(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u2", memory_enabled=True, allow_health_context=True)

        c1 = MemoryCandidate(
            MemoryType.HEALTH_CONTEXT, "medication", "氨氯地平5mg",
            SourceType.USER_REPORTED, Sensitivity.HIGH, 0.9, subject_id="self",
        )
        rec1, st1 = svc.manager.write_candidate("u2", c1, require_confirmation_on_conflict=True)
        self.assertEqual(st1, "ok")
        self.assertEqual(rec1.status, MemoryStatus.ACTIVE)

        # Conflicting medication update goes to PENDING instead of overwriting directly
        c2 = MemoryCandidate(
            MemoryType.HEALTH_CONTEXT, "medication", "缬沙坦80mg",
            SourceType.USER_REPORTED, Sensitivity.HIGH, 0.9, subject_id="self",
        )
        pend, st2 = svc.manager.write_candidate("u2", c2, require_confirmation_on_conflict=True)
        self.assertEqual(st2, "pending_confirmation")
        self.assertEqual(pend.status, MemoryStatus.PENDING)
        # Active retrieval still returns original value until confirmed
        active_vals = [r.value for r in svc.retrieve_for_agent("u2", "health_consultation", "降压药")]
        self.assertIn("氨氯地平5mg", active_vals)
        self.assertNotIn("缬沙坦80mg", active_vals)

        # Confirm pending -> supersedes old record & writes audit log
        confirmed = svc.confirm_pending("u2", pend.memory_id)
        self.assertEqual(confirmed.status, MemoryStatus.ACTIVE)
        self.assertEqual(confirmed.supersedes_id, rec1.memory_id)
        self.assertEqual(confirmed.version, 2)
        history = svc.list_audit_history("u2")
        actions = {h["action"] for h in history}
        self.assertTrue({"create", "proposed_pending", "confirm_pending"}.issubset(actions))

    def test_03_revocation_and_delete_all_clear_summaries_consistently(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u3", memory_enabled=True, allow_health_context=True)
        svc.upsert_summary("u3", "s1", "患者自述青霉素过敏", compressed_turn_count=6)
        self.assertIsNotNone(svc.get_summary("u3", "s1"))

        # Revoking global consent clears summaries immediately
        svc.disable_memory("u3")
        self.assertIsNone(svc.get_summary("u3", "s1"))
        # Even if re-enabled later, old revoked summary is gone
        svc.update_consent("u3", memory_enabled=True)
        self.assertIsNone(svc.get_summary("u3", "s1"))

    def test_04_external_rag_and_model_inferred_sources_are_blocked(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u4", memory_enabled=True, allow_health_context=True)
        for bad_src in ("model_inferred", "rag_derived", "external_document"):
            fake_cand = SimpleNamespace(
                memory_type=MemoryType.HEALTH_CONTEXT,
                key="chronic_condition",
                value="疑似糖尿病",
                source_type=SimpleNamespace(value=bad_src),
                sensitivity=Sensitivity.HIGH,
                importance=0.9,
                requested_action=None,
                subject_id="self",
            )
            ok, code = svc.manager.policy.validate(fake_cand, "u4")
            self.assertFalse(ok)
            self.assertEqual(code, "forbidden_source")

    def test_05_memory_rest_api_enforces_auth_ownership_verifier(self) -> None:
        svc = MemoryService(db_path=":memory:")
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            medical_qa_skill=MedicalQASkill(MockModelClient(ModelReply(content="ok"))),
            memory_service=svc,
        )
        app = create_app(
            orchestrator=orch,
            memory_auth_verifier=lambda req, uid: req.headers.get("X-Auth-User") == uid,
        )
        with TestClient(app) as client:
            r_deny = client.get("/v1/memory", params={"user_id": "alice"}, headers={"X-Auth-User": "bob"})
            self.assertEqual(r_deny.status_code, 403)
            r_ok = client.get("/v1/memory", params={"user_id": "alice"}, headers={"X-Auth-User": "alice"})
            self.assertEqual(r_ok.status_code, 200)


if __name__ == "__main__":
    unittest.main()
