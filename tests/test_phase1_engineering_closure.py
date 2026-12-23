"""Phase 1 Engineering Closure Regression Tests.

Directly reproduces and verifies all 6 real-flow gaps identified during audit:
1. TaskStateManager formally wired into app/runtime.py with env toggle.
2. Multi-subject single sentence does not misattribute self allergy to mother.
3. Natural-language "清空所有记忆" & allow_health_context revocation clear summaries.
4. Memory conflict confirmation (PENDING) wired into real conversation write path.
5. Subject-omitted "继续刚才" after family member consultation resumes correctly.
6. Ownership auth verifier covers /v1/chat, /v1/chat/stream & /v1/memory/*,
   plus safe-closed require_auth_for_memory and RAG_RETRIEVAL_MODE config wiring.
"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from agent.memory import MemoryService, MemoryStatus
from agent.memory.summarizer import ConversationSummarizer
from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import RouteType
from agent.session_store import InMemorySessionStore
from agent.skills.factory import build_skill_registry
from agent.task_state import TaskAction, TaskState, TaskStateManager
from app.config import AppSettings, Settings
from app.main import create_app
from app.runtime import create_application_runtime


class Phase1EngineeringClosureTests(unittest.TestCase):
    def test_01_runtime_wires_task_state_manager_and_hybrid_rag_settings(self) -> None:
        # Default: task_state disabled, retrieval_mode=dense
        s_default = Settings.from_env({})
        self.assertFalse(s_default.task_state.enabled)
        self.assertEqual(s_default.rag.retrieval_mode, "dense")
        self.assertEqual(s_default.rag.rrf_k, 60)

        # Enabled via env: TaskStateManager is injected into orchestrator
        s_on = Settings.from_env({
            "TASK_STATE_ENABLED": "true",
            "TASK_STATE_DB_PATH": ":memory:",
            "TASK_STATE_TTL_SECONDS": "900",
            "RAG_RETRIEVAL_MODE": "hybrid",
            "RAG_RRF_K": "60",
        })
        self.assertTrue(s_on.task_state.enabled)
        self.assertEqual(s_on.rag.retrieval_mode, "hybrid")
        runtime = create_application_runtime(s_on)
        try:
            self.assertIsNotNone(runtime.orchestrator.task_state_manager)
            self.assertEqual(runtime.orchestrator.task_state_manager.default_ttl_seconds, 900)
        finally:
            if runtime.orchestrator.task_state_manager is not None:
                runtime.orchestrator.task_state_manager.close()

    def test_02_multi_subject_sentence_separates_self_and_mother_memories(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u_multi", memory_enabled=True, allow_health_context=True)

        svc.process_write_intent("u_multi", "请记住我对青霉素过敏，我妈有高血压病史。")

        self_recs = svc.retrieve_for_agent("u_multi", "health_consultation", "高血压 过敏", subject_id="self")
        mom_recs = svc.retrieve_for_agent("u_multi", "health_consultation", "高血压 过敏", subject_id="family:mother")

        self.assertTrue(any("青霉素" in r.value for r in self_recs))
        self.assertFalse(any("高血压" in r.value for r in self_recs))
        self.assertTrue(any("高血压" in r.value for r in mom_recs))
        self.assertFalse(any("青霉素" in r.value for r in mom_recs))

    def test_03_nl_forget_all_and_category_revocation_clear_summaries(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u_del", memory_enabled=True, allow_health_context=True)
        svc.process_write_intent("u_del", "请记住我对青霉素过敏。")
        svc.upsert_summary("u_del", "s1", "患者自述青霉素过敏", compressed_turn_count=6)

        model = MockModelClient(ModelReply(content="好的，已处理。"))
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            skill_registry=build_skill_registry(model),
            memory_service=svc,
            summarizer=ConversationSummarizer(recent_turns=4),
            summary_threshold_turns=6,
        )
        orch._session_summaries[("u_del", "s1")] = "内存摘要：青霉素过敏"

        # Natural-language "清空所有记忆" must purge BOTH SQLite and in-memory summaries!
        orch.handle("u_del", "s1", "请清空所有记忆")
        self.assertIsNone(svc.get_summary("u_del", "s1"))
        self.assertNotIn(("u_del", "s1"), orch._session_summaries)
        self.assertEqual(svc.list_memories("u_del"), [])

        # Category revocation (allow_health_context=False) must also purge summaries
        svc.upsert_summary("u_del", "s2", "患者有糖尿病史", compressed_turn_count=6)
        self.assertIsNotNone(svc.get_summary("u_del", "s2"))
        svc.update_consent("u_del", allow_health_context=False)
        self.assertIsNone(svc.get_summary("u_del", "s2"))

    def test_04_conversation_conflict_enters_pending_until_explicitly_confirmed(self) -> None:
        svc = MemoryService(db_path=":memory:", config={"require_confirmation_on_conflict": True})
        svc.update_consent("u_conf", memory_enabled=True, allow_health_context=True)
        model = MockModelClient(ModelReply(content="好的，已了解您的用药情况。"))
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            skill_registry=build_skill_registry(model),
            memory_service=svc,
        )

        orch.handle("u_conf", "s1", "请记住我每天吃氨氯地平5mg。")
        active1 = {r.key: r.value for r in svc.list_memories("u_conf")}
        self.assertIn("氨氯地平", active1["medication"])

        # Conflicting medication update in real conversation -> PENDING, not overwritten!
        resp_conflict = orch.handle("u_conf", "s1", "更新一下，我现在的降压药改成缬沙坦80mg了。")
        active2 = {r.key: r.value for r in svc.list_memories("u_conf")}
        self.assertIn("氨氯地平", active2["medication"])
        self.assertNotIn("缬沙坦", active2["medication"])
        pending = svc.list_pending_memories("u_conf")
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0].status, MemoryStatus.PENDING)
        self.assertTrue(any("确认更新记忆" in q for q in resp_conflict.follow_up_questions))

        # User confirms via natural language -> supersedes active memory!
        orch.handle("u_conf", "s1", "确认更新记忆")
        active3 = {r.key: r.value for r in svc.list_memories("u_conf")}
        self.assertIn("缬沙坦", active3["medication"])
        self.assertEqual(svc.list_pending_memories("u_conf"), [])

    def test_05_omitted_subject_resume_restores_family_member_task(self) -> None:
        mgr = TaskStateManager(":memory:")
        t0 = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

        # Turn 1: Start consulting for mother
        r1 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="我妈头晕3天了",
            route=RouteType.SYMPTOM_COLLECTION, request_id="r1", now=t0,
        )
        self.assertEqual(r1.record.subject_id, "family:mother")
        self.assertEqual(r1.record.state, TaskState.COLLECTING_SLOTS)

        # Turn 2: Side question omitting subject -> suspends mother's task cleanly
        r2 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="布洛芬副作用是什么？",
            route=RouteType.MEDICATION_INFO, request_id="r2", now=t0 + timedelta(minutes=1),
        )
        self.assertEqual(r2.action, TaskAction.INTERRUPT_SUSPEND)
        self.assertEqual(r2.record.subject_id, "family:mother")
        self.assertEqual(r2.record.state, TaskState.RESUMABLE)

        # Turn 3: "继续刚才" omitting subject -> restores mother's task!
        r3 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="继续刚才",
            route=RouteType.MEDICAL_QA, request_id="r3", now=t0 + timedelta(minutes=2),
        )
        self.assertEqual(r3.action, TaskAction.RESUME_CONFIRMED)
        self.assertEqual(r3.record.subject_id, "family:mother")
        self.assertEqual(r3.record.slots.get("symptom"), "头晕")

    def test_06_unified_auth_ownership_covers_chat_stream_and_memory_with_safe_closed_mode(self) -> None:
        svc = MemoryService(db_path=":memory:")
        model = MockModelClient(ModelReply(content="一般健康知识参考。"))
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            skill_registry=build_skill_registry(model),
            memory_service=svc,
        )
        # Case A: Unified auth_verifier rejects mismatched user across /v1/chat, /v1/chat/stream & /v1/memory
        app = create_app(
            orchestrator=orch,
            auth_verifier=lambda req, uid: req.headers.get("X-Auth-User") == uid,
        )
        with TestClient(app) as client:
            r_chat_403 = client.post(
                "/v1/chat",
                json={"message": "高血压是什么", "user_id": "alice", "session_id": "s1"},
                headers={"X-Auth-User": "bob"},
            )
            self.assertEqual(r_chat_403.status_code, 403)
            r_stream_403 = client.post(
                "/v1/chat/stream",
                json={"message": "高血压是什么", "user_id": "alice", "session_id": "s1"},
                headers={"X-Auth-User": "bob"},
            )
            self.assertEqual(r_stream_403.status_code, 403)
            r_mem_403 = client.get("/v1/memory", params={"user_id": "alice"}, headers={"X-Auth-User": "bob"})
            self.assertEqual(r_mem_403.status_code, 403)
            r_chat_200 = client.post(
                "/v1/chat",
                json={"message": "高血压是什么", "user_id": "alice", "session_id": "s1"},
                headers={"X-Auth-User": "alice"},
            )
            self.assertEqual(r_chat_200.status_code, 200)

        # Case B: require_auth_for_memory=True without verifier fails closed with 403
        app_closed = create_app(orchestrator=orch, require_auth_for_memory=True)
        with TestClient(app_closed) as client:
            r_closed = client.get("/v1/memory", params={"user_id": "alice"})
            self.assertEqual(r_closed.status_code, 403)

    def test_07_negated_confirmation_and_multi_subject_pending_isolation(self) -> None:
        svc = MemoryService(db_path=":memory:", config={"require_confirmation_on_conflict": True})
        svc.update_consent("u_neg", memory_enabled=True, allow_health_context=True)

        svc.process_write_intent("u_neg", "请记住我每天吃氨氯地平5mg，我妈每天吃二甲双胍0.5g。")
        # Trigger pending conflicts for BOTH self and mother
        svc.process_write_intent("u_neg", "更新一下，我改成缬沙坦80mg了。")
        svc.process_write_intent("u_neg", "更新一下，我妈改成达格列净10mg了。")
        self.assertEqual(len(svc.list_pending_memories("u_neg")), 2)

        # Negated confirmation MUST NOT confirm!
        res_neg = svc.process_write_intent("u_neg", "不要确认更新我自己的记忆")
        self.assertFalse(res_neg["written"])
        self.assertEqual(len(svc.list_pending_memories("u_neg", subject_id="self")), 0)
        # Mother's pending item remains untouched!
        self.assertEqual(len(svc.list_pending_memories("u_neg", subject_id="family:mother")), 1)

        # Re-add self pending so BOTH subjects are pending again; generic "确认更新" must NOT bulk-confirm both!
        svc.process_write_intent("u_neg", "更新一下，我改成硝苯地平30mg了。")
        res_ambig = svc.process_write_intent("u_neg", "确认更新记忆")
        self.assertFalse(res_ambig["written"])
        self.assertEqual(res_ambig.get("ambiguous_subjects"), ["family:mother", "self"])
        self.assertEqual(len(svc.list_pending_memories("u_neg")), 2)

        # Explicit subject confirmation confirms ONLY mother!
        res_mom = svc.process_write_intent("u_neg", "确认更新我妈的记忆")
        self.assertTrue(res_mom["written"])
        self.assertEqual(len(svc.list_pending_memories("u_neg", subject_id="family:mother")), 0)
        self.assertEqual(len(svc.list_pending_memories("u_neg", subject_id="self")), 1)

    def test_08_family_task_resume_aligns_memory_retrieval_subject(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u_align", memory_enabled=True, allow_health_context=True)
        svc.process_write_intent("u_align", "请记住我对青霉素过敏，我妈有高血压每天吃氨氯地平5mg。")

        captured: list[list[dict[str, str]]] = []

        class _CaptureClient:
            def chat(self, messages, tools=None):
                captured.append(list(messages))
                return ModelReply(content="已记录症状并整理。")

        mgr = TaskStateManager(":memory:")
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            skill_registry=build_skill_registry(_CaptureClient()),
            memory_service=svc,
            task_state_manager=mgr,
        )
        orch.handle("u_align", "s1", "我妈头晕3天了", request_id="r1")
        orch.handle("u_align", "s1", "布洛芬副作用是什么？", request_id="r2")
        orch.handle("u_align", "s1", "继续刚才", request_id="r3")

        # Resumed turn prompt MUST contain mother's memory and MUST NOT contain self's penicillin allergy!
        resumed_prompt = "\n".join(m["content"] for m in captured[-1])
        self.assertIn("氨氯地平", resumed_prompt)
        self.assertNotIn("青霉素过敏", resumed_prompt)

    def test_09_deleted_or_revoked_facts_never_resurrect_in_subsequent_rolling_summary(self) -> None:
        svc = MemoryService(db_path=":memory:")
        svc.update_consent("u_resurrect", memory_enabled=True, allow_health_context=True)
        captured: list[list[dict[str, str]]] = []

        class _CaptureClient:
            def chat(self, messages, tools=None):
                captured.append(list(messages))
                return ModelReply(content="一般健康知识参考。")

        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=30),
            skill_registry=build_skill_registry(_CaptureClient()),
            memory_service=svc,
            summarizer=ConversationSummarizer(recent_turns=2),
            summary_threshold_turns=2,
        )
        # Seed allergy + enough turns to trigger summarization
        orch.handle("u_resurrect", "s1", "请记住我对青霉素过敏。")
        orch.handle("u_resurrect", "s1", "高血压是什么？")
        orch.handle("u_resurrect", "s1", "请清空所有记忆")
        # Next turns exceed threshold again -> must NOT resurrect penicillin allergy!
        orch.handle("u_resurrect", "s1", "糖尿病是什么？")
        orch.handle("u_resurrect", "s1", "血脂异常是什么？")
        orch.handle("u_resurrect", "s1", "饮食怎么注意？")
        last_prompt = "\n".join(m["content"] for m in captured[-1])
        self.assertNotIn("青霉素", last_prompt)
        post_del_summary = (svc.get_summary("u_resurrect", "s1") or {}).get("summary", "")
        self.assertNotIn("青霉素", post_del_summary)

        # Category revocation test: add allergy, revoke allow_health_context -> next turn must NOT regenerate summary!
        orch.handle("u_resurrect", "s2", "请记住我对头孢过敏。")
        orch.handle("u_resurrect", "s2", "高血压是什么？")
        orch.handle("u_resurrect", "s2", "糖尿病是什么？")
        svc.update_consent("u_resurrect", allow_health_context=False)
        orch.handle("u_resurrect", "s2", "血脂异常是什么？")
        self.assertIsNone(svc.get_summary("u_resurrect", "s2"))
        system_prompt2 = "\n".join(m["content"] for m in captured[-1] if m["role"] == "system")
        self.assertNotIn("头孢过敏", system_prompt2)


if __name__ == "__main__":
    unittest.main()
