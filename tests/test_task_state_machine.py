"""Multi-turn replay tests for P2-A Task State Machine."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import RiskLevel, RouteType
from agent.session_store import InMemorySessionStore
from agent.skills.factory import build_skill_registry
from agent.task_state import (
    TaskAction,
    TaskState,
    TaskStateManager,
    detect_health_subject,
)


class TaskStateMachineReplayTests(unittest.TestCase):
    def test_01_normal_slot_collection_and_completion(self) -> None:
        mgr = TaskStateManager(":memory:")
        t0 = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)
        r1 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="我最近头痛得厉害",
            route=RouteType.SYMPTOM_COLLECTION, request_id="r1", now=t0,
        )
        self.assertEqual(r1.record.state, TaskState.COLLECTING_SLOTS)
        self.assertEqual(r1.record.version, 1)
        self.assertEqual(r1.record.slots.get("symptom"), "头痛")

        r2 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="已经持续3天了，而且越来越重",
            route=RouteType.SYMPTOM_COLLECTION, request_id="r2", now=t0 + timedelta(minutes=1),
        )
        self.assertEqual(r2.action, TaskAction.COMPLETED)
        self.assertEqual(r2.record.state, TaskState.COMPLETED)
        self.assertEqual(r2.record.version, 2)
        self.assertIn("3天", r2.record.slots["duration"])
        self.assertEqual(r2.record.slots["severity"], "越来越重")

    def test_02_single_and_consecutive_interruptions_then_confirmed_resume(self) -> None:
        mgr = TaskStateManager(":memory:")
        t0 = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)
        # Turn 1: Start collecting slots
        mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="我咳嗽3天了",
            route=RouteType.SYMPTOM_COLLECTION, request_id="r1", now=t0,
        )
        # Turn 2: First interruption (medication question)
        r2 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="阿莫西林能空腹吃吗？",
            route=RouteType.MEDICATION_INFO, request_id="r2", now=t0 + timedelta(minutes=1),
        )
        self.assertEqual(r2.action, TaskAction.INTERRUPT_SUSPEND)
        self.assertEqual(r2.record.state, TaskState.RESUMABLE)
        self.assertEqual(len(r2.record.pending_stack), 1)
        self.assertIsNotNone(r2.resume_prompt)

        # Turn 3: Consecutive interruption (lifestyle question) must NOT clobber original pending stack
        r3 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="咳嗽期间饮食要注意什么？",
            route=RouteType.LIFESTYLE_ADVICE, request_id="r3", now=t0 + timedelta(minutes=2),
        )
        self.assertEqual(r3.record.state, TaskState.RESUMABLE)
        self.assertEqual(len(r3.record.pending_stack), 1)
        self.assertEqual(r3.record.pending_stack[0]["slots"]["symptom"], "咳嗽")

        # Turn 4: Explicit user confirmation to resume
        r4 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="继续刚才",
            route=RouteType.MEDICAL_QA, request_id="r4", now=t0 + timedelta(minutes=3),
        )
        self.assertEqual(r4.action, TaskAction.RESUME_CONFIRMED)
        self.assertEqual(r4.record.state, TaskState.COLLECTING_SLOTS)
        self.assertEqual(r4.record.slots["symptom"], "咳嗽")
        self.assertEqual(r4.record.slots["duration"], "3天")
        self.assertEqual(len(r4.record.pending_stack), 0)

    def test_03_cross_subject_and_session_isolation(self) -> None:
        mgr = TaskStateManager(":memory:")
        self.assertEqual(detect_health_subject("我妈最近头晕3天"), "family:mother")
        self.assertEqual(detect_health_subject("我自己发烧2天"), "self")

        mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="我妈头晕3天了",
            route=RouteType.SYMPTOM_COLLECTION, request_id="r1",
        )
        mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="我自己发热2天了",
            route=RouteType.SYMPTOM_COLLECTION, request_id="r2",
        )
        mom = mgr.get("u1", "s1", "family:mother")
        self_rec = mgr.get("u1", "s1", "self")
        other_user = mgr.get("u2", "s1", "self")
        self.assertEqual(mom.slots.get("symptom"), "头晕")
        self.assertEqual(self_rec.slots.get("symptom"), "发热")
        self.assertEqual(other_user.state, TaskState.IDLE)

    def test_04_expiry_and_user_cancel_never_auto_resume(self) -> None:
        mgr = TaskStateManager(":memory:", default_ttl_seconds=600)
        t0 = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)
        mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="我头痛2天",
            route=RouteType.SYMPTOM_COLLECTION, request_id="r1", now=t0,
        )
        # Interrupt to RESUMABLE
        mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="布洛芬副作用是什么",
            route=RouteType.MEDICATION_INFO, request_id="r2", now=t0 + timedelta(minutes=1),
        )
        # After TTL expires (>10 min), saying "继续" must NOT restore expired task!
        expired_res = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="继续",
            route=RouteType.MEDICAL_QA, request_id="r3", now=t0 + timedelta(minutes=20),
        )
        self.assertEqual(expired_res.record.state, TaskState.IDLE)
        self.assertEqual(expired_res.record.slots, {})
        self.assertNotEqual(expired_res.action, TaskAction.RESUME_CONFIRMED)

        # User explicit cancel -> CANCELLED; later "继续" must NOT restore!
        mgr.process_turn(
            user_id="u1", session_id="s2",
            user_message="我腹痛1天",
            route=RouteType.SYMPTOM_COLLECTION, request_id="r4", now=t0,
        )
        c_res = mgr.process_turn(
            user_id="u1", session_id="s2",
            user_message="取消",
            route=RouteType.MEDICAL_QA, request_id="r5", now=t0 + timedelta(minutes=1),
        )
        self.assertEqual(c_res.action, TaskAction.CANCELLED_BY_USER)
        self.assertEqual(c_res.record.state, TaskState.CANCELLED)

        after_cancel = mgr.process_turn(
            user_id="u1", session_id="s2",
            user_message="继续",
            route=RouteType.MEDICAL_QA, request_id="r6", now=t0 + timedelta(minutes=2),
        )
        self.assertEqual(after_cancel.record.state, TaskState.CANCELLED)
        self.assertNotEqual(after_cancel.action, TaskAction.RESUME_CONFIRMED)

    def test_05_duplicate_request_id_is_idempotent(self) -> None:
        mgr = TaskStateManager(":memory:")
        r1 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="我头痛2天",
            route=RouteType.SYMPTOM_COLLECTION, request_id="dup_req_1",
        )
        mgr.record_response("u1", "s1", "self", "dup_req_1", "已记录您的头痛情况")
        v1 = r1.record.version

        r2 = mgr.process_turn(
            user_id="u1", session_id="s1",
            user_message="我头痛2天",
            route=RouteType.SYMPTOM_COLLECTION, request_id="dup_req_1",
        )
        self.assertEqual(r2.action, TaskAction.IDEMPOTENT_REPLAY)
        self.assertEqual(r2.record.version, v1)
        self.assertEqual(r2.idempotent_answer, "已记录您的头痛情况")

    def test_06_emergency_risk_always_preempts_suspended_task_in_orchestrator(self) -> None:
        mgr = TaskStateManager(":memory:")
        model = MockModelClient(ModelReply(content="一般健康知识参考，请及时关注症状变化。"))
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            skill_registry=build_skill_registry(model),
            task_state_manager=mgr,
        )
        # Start collecting slots (missing severity -> COLLECTING_SLOTS)
        orch.handle("u_em", "s_em", "我最近咳嗽3天了", request_id="req_1")
        self.assertEqual(mgr.get("u_em", "s_em", "self").state, TaskState.COLLECTING_SLOTS)

        # Emergency symptom arrives -> SafetyChecker MUST preempt immediately!
        em_resp = orch.handle("u_em", "s_em", "突然剧烈胸痛伴呼吸困难", request_id="req_2")
        self.assertEqual(em_resp.risk_level, RiskLevel.EMERGENCY)
        self.assertEqual(em_resp.skill_name, "safety_precheck")
        self.assertIn("急诊", em_resp.answer)


if __name__ == "__main__":
    unittest.main()
