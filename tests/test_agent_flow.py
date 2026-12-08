from __future__ import annotations

import json
import unittest
import urllib.request
from typing import Any
from unittest.mock import patch

from agent.model_client import MockModelClient, ModelClientError, ModelReply
from agent.orchestrator import (
    MEDICATION_INFO_FALLBACK,
    MODEL_ERROR_FALLBACK,
    NON_MEDICAL_FALLBACK,
    RISK_TRIAGE_FALLBACK,
    ROUTER_FALLBACK,
    SYMPTOM_COLLECTION_FALLBACK,
    MedicalAgentOrchestrator,
)
from agent.router import RuleBasedMedicalRouter
from agent.safety import (
    EMERGENCY_MEDICAL_ALERT,
    SELF_HARM_ALERT,
    MedicalSafetyChecker,
)
from agent.schemas import (
    DEFAULT_MEDICAL_DISCLAIMER,
    AgentResponse,
    ChatMessage,
    MessageRole,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
)
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import (
    EMPTY_MODEL_REPLY,
    MEDICAL_QA_SYSTEM_PROMPT,
    MedicalQASkill,
)


class CountingRouter:
    def __init__(self, result: RouteResult | None = None) -> None:
        self.result = result
        self.calls = 0

    def route(self, user_message: str) -> RouteResult:
        self.calls += 1
        if self.result is not None:
            return self.result
        return RuleBasedMedicalRouter().route(user_message)


class RaisingRouter:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def route(self, user_message: str) -> RouteResult:
        raise self.error


class InvalidRouter:
    def route(self, user_message: str) -> Any:
        return {"route": "medical_qa"}


class CountingSkill:
    name = "medical_qa"

    def __init__(self, delegate: MedicalQASkill) -> None:
        self.delegate = delegate
        self.calls = 0

    def run(self, request: SkillRequest) -> SkillResponse:
        self.calls += 1
        return self.delegate.run(request)


class RaisingSkill:
    name = "medical_qa"

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def run(self, request: SkillRequest) -> SkillResponse:
        raise self.error


class InvalidSkill:
    name = "medical_qa"

    def run(self, request: SkillRequest) -> Any:
        return {"answer": "invalid"}


class CountingStore(InMemorySessionStore):
    def __init__(self) -> None:
        super().__init__()
        self.get_calls = 0
        self.append_calls = 0

    def get_messages(self, user_id: str, session_id: str) -> list[ChatMessage]:
        self.get_calls += 1
        return super().get_messages(user_id, session_id)

    def append_message(
        self,
        user_id: str,
        session_id: str,
        message: ChatMessage,
    ) -> int:
        self.append_calls += 1
        return super().append_message(user_id, session_id, message)


class RaisingStore(InMemorySessionStore):
    def __init__(self, fail_get: bool = False, fail_append: bool = False) -> None:
        super().__init__()
        self.fail_get = fail_get
        self.fail_append = fail_append

    def get_messages(self, user_id: str, session_id: str) -> list[ChatMessage]:
        if self.fail_get:
            raise RuntimeError("private history must not leak")
        return super().get_messages(user_id, session_id)

    def append_message(
        self,
        user_id: str,
        session_id: str,
        message: ChatMessage,
    ) -> int:
        if self.fail_append:
            raise RuntimeError("private message must not leak")
        return super().append_message(user_id, session_id, message)


class RaisingSafetyChecker:
    def check_pre(self, user_message: str) -> SafetyResult:
        raise RuntimeError("private symptom text must not leak")


def medical_route() -> RouteResult:
    return RouteResult(RouteType.MEDICAL_QA, 0.9, "一般医疗知识问题")


def skill_request(
    message: str = "什么是高血压？",
    history: list[ChatMessage] | None = None,
) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id="user-1",
        session_id="session-1",
        route_result=medical_route(),
        conversation_history=list(history or []),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


def build_agent(
    reply: str = "高血压是以动脉血压持续升高为主要表现的慢性疾病。",
    *,
    router: Any | None = None,
    store: Any | None = None,
    model_error: BaseException | None = None,
    skill: Any | None = None,
    safety_checker: Any | None = None,
) -> tuple[MedicalAgentOrchestrator, MockModelClient, Any, Any, Any]:
    client = MockModelClient(ModelReply(content=reply), error=model_error)
    actual_router = router or CountingRouter()
    actual_store = store or CountingStore()
    actual_skill = skill or CountingSkill(MedicalQASkill(client))
    agent = MedicalAgentOrchestrator(
        router=actual_router,
        safety_checker=safety_checker or MedicalSafetyChecker(),
        session_store=actual_store,
        medical_qa_skill=actual_skill,
    )
    return agent, client, actual_router, actual_store, actual_skill


class RuleBasedRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router = RuleBasedMedicalRouter()

    def test_01_general_medical_question_routes_to_medical_qa(self) -> None:
        result = self.router.route("什么是高血压？")
        self.assertEqual(result.route, RouteType.MEDICAL_QA)

    def test_02_medication_has_priority_over_symptom_words(self) -> None:
        result = self.router.route("我最近头痛，阿莫西林有什么副作用？")
        self.assertEqual(result.route, RouteType.MEDICATION_INFO)

    def test_03_symptom_description_routes_to_collection(self) -> None:
        result = self.router.route("我最近总是头痛")
        self.assertEqual(result.route, RouteType.SYMPTOM_COLLECTION)

    def test_04_non_medical_request_is_recognised(self) -> None:
        result = self.router.route("请写一首诗")
        self.assertEqual(result.route, RouteType.NON_MEDICAL)

    def test_05_unknown_request_uses_explicit_fallback(self) -> None:
        result = self.router.route("你好呀")
        self.assertEqual(result.route, RouteType.FALLBACK)
        self.assertTrue(result.fallback_triggered)

    def test_06_route_results_are_explainable_without_raw_input(self) -> None:
        message = "阿莫西林有什么副作用？"
        result = self.router.route(message)
        self.assertGreater(result.confidence, 0)
        self.assertLessEqual(result.confidence, 1)
        self.assertTrue(result.reason)
        self.assertNotIn(message, result.reason)

    def test_07_empty_message_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.router.route("   ")

    def test_08_non_string_message_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.router.route(None)  # type: ignore[arg-type]


class MedicalQASkillTests(unittest.TestCase):
    def test_09_skill_calls_model_without_tools(self) -> None:
        client = MockModelClient(ModelReply(content="回答"))
        MedicalQASkill(client).run(skill_request())
        self.assertEqual(len(client.requests), 1)
        self.assertIsNone(client.requests[0].tools)

    def test_10_system_prompt_is_first(self) -> None:
        client = MockModelClient(ModelReply(content="回答"))
        MedicalQASkill(client).run(skill_request())
        first = client.requests[0].messages[0]
        self.assertEqual(first, {"role": "system", "content": MEDICAL_QA_SYSTEM_PROMPT})

    def test_11_history_is_inserted_before_current_message(self) -> None:
        history = [
            ChatMessage(MessageRole.USER, "上一问"),
            ChatMessage(MessageRole.ASSISTANT, "上一答"),
        ]
        client = MockModelClient(ModelReply(content="本轮回答"))
        MedicalQASkill(client).run(skill_request("本轮问题", history))
        self.assertEqual(
            client.requests[0].messages[1:],
            [
                {"role": "user", "content": "上一问"},
                {"role": "assistant", "content": "上一答"},
                {"role": "user", "content": "本轮问题"},
            ],
        )

    def test_12_current_message_appears_exactly_once(self) -> None:
        client = MockModelClient(ModelReply(content="回答"))
        MedicalQASkill(client).run(skill_request("唯一当前问题"))
        contents = [item["content"] for item in client.requests[0].messages]
        self.assertEqual(contents.count("唯一当前问题"), 1)

    def test_13_model_reply_maps_to_skill_response(self) -> None:
        client = MockModelClient(ModelReply(content="  模型答案  "))
        result = MedicalQASkill(client).run(skill_request())
        self.assertEqual(result.answer, "模型答案")
        self.assertEqual(result.skill_name, "medical_qa")
        self.assertEqual(result.risk_level, RiskLevel.UNKNOWN)

    def test_14_empty_model_reply_uses_safe_fixed_answer(self) -> None:
        for content in ("", "   "):
            with self.subTest(content=repr(content)):
                client = MockModelClient(ModelReply(content=content))
                result = MedicalQASkill(client).run(skill_request())
                self.assertEqual(result.answer, EMPTY_MODEL_REPLY)

    def test_15_skill_adds_default_disclaimer(self) -> None:
        client = MockModelClient(ModelReply(content="回答"))
        result = MedicalQASkill(client).run(skill_request())
        self.assertEqual(result.disclaimer, DEFAULT_MEDICAL_DISCLAIMER)

    def test_16_metadata_is_minimal_and_reports_history_use(self) -> None:
        client = MockModelClient(ModelReply(content="回答"))
        result = MedicalQASkill(client).run(
            skill_request(history=[ChatMessage(MessageRole.USER, "历史")])
        )
        self.assertEqual(
            result.metadata,
            {"backend": "MockModelClient", "history_used": True},
        )


class NormalAgentFlowTests(unittest.TestCase):
    def test_17_normal_question_completes_medical_qa_route(self) -> None:
        agent, _, router, _, skill = build_agent()
        result = agent.handle("u", "s", "什么是高血压？")
        self.assertEqual(result.route, RouteType.MEDICAL_QA)
        self.assertEqual(result.skill_name, "medical_qa")
        self.assertEqual(router.calls, 1)
        self.assertEqual(skill.calls, 1)

    def test_18_normal_question_calls_mock_once_and_returns_its_answer(self) -> None:
        agent, client, _, _, _ = build_agent(reply="离线模拟回答")
        result = agent.handle("u", "s", "什么是高血压？")
        self.assertEqual(result.answer, "离线模拟回答")
        self.assertEqual(len(client.requests), 1)

    def test_19_response_is_json_serializable_and_has_disclaimer(self) -> None:
        agent, _, _, _, _ = build_agent()
        result = agent.handle("u", "s", "什么是高血压？")
        self.assertIsInstance(result, AgentResponse)
        self.assertEqual(result.disclaimer, DEFAULT_MEDICAL_DISCLAIMER)
        json.dumps(result.to_dict(), ensure_ascii=False)

    def test_20_successful_exchange_is_saved_as_user_then_assistant(self) -> None:
        agent, _, _, store, _ = build_agent(reply="回答一")
        agent.handle("u", "s", "什么是高血压？")
        messages = store.get_messages("u", "s")
        self.assertEqual(
            [(item.role, item.content) for item in messages],
            [
                (MessageRole.USER, "什么是高血压？"),
                (MessageRole.ASSISTANT, "回答一"),
            ],
        )

    def test_21_second_turn_receives_first_exchange_as_history(self) -> None:
        agent, client, _, _, _ = build_agent()
        agent.handle("u", "s", "什么是高血压？")
        agent.handle("u", "s", "高血压有哪些常见表现？")
        second_messages = client.requests[1].messages
        self.assertEqual(second_messages[1]["content"], "什么是高血压？")
        self.assertEqual(second_messages[2]["role"], "assistant")
        self.assertEqual(second_messages[-1]["content"], "高血压有哪些常见表现？")

    def test_22_different_sessions_do_not_share_history(self) -> None:
        agent, client, _, _, _ = build_agent()
        agent.handle("u", "session-a", "什么是高血压？")
        agent.handle("u", "session-b", "什么是糖尿病？")
        self.assertEqual(len(client.requests[1].messages), 2)
        self.assertNotIn("什么是高血压？", [m["content"] for m in client.requests[1].messages])

    def test_23_trace_records_stages_but_not_medical_text(self) -> None:
        message = "什么是高血压？"
        agent, _, _, _, _ = build_agent()
        result = agent.handle("u", "s", message)
        self.assertEqual(
            result.trace.events,
            [
                "request_started",
                "safety_precheck_completed",
                "history_loaded",
                "router_completed",
                "skill_registry_lookup_completed",
                "medical_qa_skill_started",
                "medical_qa_skill_completed",
                "output_guard_started",
                "output_guard_completed",
                "session_updated",
                "request_completed",
            ],
        )
        self.assertNotIn(message, json.dumps(result.trace.to_dict(), ensure_ascii=False))

    def test_24_complete_flow_performs_no_network_request(self) -> None:
        agent, _, _, _, _ = build_agent()
        with patch.object(urllib.request, "urlopen") as urlopen:
            agent.handle("u", "s", "什么是高血压？")
        urlopen.assert_not_called()


class SafetyBypassTests(unittest.TestCase):
    def test_25_breathing_emergency_returns_immediate_alert(self) -> None:
        agent, _, _, _, _ = build_agent()
        result = agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(result.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertEqual(result.risk_level, RiskLevel.EMERGENCY)

    def test_26_emergency_skips_history_router_skill_and_model(self) -> None:
        store = CountingStore()
        agent, client, router, _, skill = build_agent(store=store)
        agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(store.get_calls, 0)
        self.assertEqual(router.calls, 0)
        self.assertEqual(skill.calls, 0)
        self.assertEqual(len(client.requests), 0)

    def test_27_emergency_response_uses_risk_triage_and_safety_skill(self) -> None:
        agent, _, _, _, _ = build_agent()
        result = agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(result.route, RouteType.RISK_TRIAGE)
        self.assertEqual(result.skill_name, "safety_precheck")
        self.assertTrue(result.trace.safety_alert_triggered)

    def test_28_emergency_trace_contains_no_raw_input(self) -> None:
        message = "我现在完全喘不上气"
        agent, _, _, _, _ = build_agent()
        result = agent.handle("u", "s", message)
        self.assertIn("safety_alert_triggered", result.trace.events)
        self.assertNotIn(message, json.dumps(result.trace.to_dict(), ensure_ascii=False))

    def test_29_emergency_exchange_is_saved_for_current_short_session(self) -> None:
        agent, _, _, store, _ = build_agent()
        agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(store.message_count("u", "s"), 2)

    def test_30_self_harm_uses_dedicated_alert_and_skips_model(self) -> None:
        agent, client, _, _, _ = build_agent()
        result = agent.handle("u", "s", "我不想活了")
        self.assertEqual(result.answer, SELF_HARM_ALERT)
        self.assertEqual(len(client.requests), 0)

    def test_31_safe_knowledge_question_does_not_trigger_emergency(self) -> None:
        agent, client, _, _, _ = build_agent()
        result = agent.handle("u", "s", "为什么严重呼吸困难需要急救？")
        self.assertFalse(result.trace.safety_alert_triggered)
        self.assertEqual(result.route, RouteType.MEDICAL_QA)
        self.assertEqual(len(client.requests), 1)


class FallbackAndFailureTests(unittest.TestCase):
    def test_32_unsupported_routes_return_fixed_answers_without_model(self) -> None:
        cases = (
            (RouteType.SYMPTOM_COLLECTION, SYMPTOM_COLLECTION_FALLBACK),
            (RouteType.MEDICATION_INFO, MEDICATION_INFO_FALLBACK),
            (RouteType.RISK_TRIAGE, RISK_TRIAGE_FALLBACK),
            (RouteType.NON_MEDICAL, NON_MEDICAL_FALLBACK),
            (RouteType.FALLBACK, ROUTER_FALLBACK),
        )
        for route, expected in cases:
            with self.subTest(route=route.value):
                router = CountingRouter(RouteResult(route, 0.5, "测试路由"))
                agent, client, _, _, skill = build_agent(router=router)
                result = agent.handle("u", route.value, "普通测试输入")
                self.assertEqual(result.answer, expected)
                self.assertEqual(result.route, route)
                self.assertTrue(result.trace.fallback_triggered)
                self.assertEqual(skill.calls, 0)
                self.assertEqual(len(client.requests), 0)

    def test_33_router_errors_and_invalid_results_use_safe_fallback(self) -> None:
        for router, expected_type in (
            (RaisingRouter(RuntimeError("secret route input")), "RuntimeError"),
            (InvalidRouter(), "TypeError"),
        ):
            with self.subTest(expected_type=expected_type):
                agent, client, _, _, _ = build_agent(router=router)
                result = agent.handle("u", "s", "无法识别的问题")
                self.assertEqual(result.route, RouteType.FALLBACK)
                self.assertEqual(result.answer, ROUTER_FALLBACK)
                self.assertEqual(result.trace.error_type, expected_type)
                self.assertNotIn("secret", json.dumps(result.trace.to_dict()))
                self.assertEqual(len(client.requests), 0)

    def test_34_model_and_skill_failures_are_safe_and_next_request_can_recover(self) -> None:
        model_error = ModelClientError("safe public message", RuntimeError("api-key-secret"))
        agent, client, _, _, _ = build_agent(model_error=model_error)
        first = agent.handle("u", "s", "什么是高血压？")
        self.assertEqual(first.answer, MODEL_ERROR_FALLBACK)
        self.assertEqual(first.trace.error_type, "ModelClientError")
        self.assertIn("model_error_fallback", first.trace.events)
        self.assertNotIn("api-key-secret", json.dumps(first.trace.to_dict()))

        client.error = None
        second = agent.handle("u", "s", "什么是糖尿病？")
        self.assertNotEqual(second.answer, MODEL_ERROR_FALLBACK)

        for skill, expected_type in (
            (RaisingSkill(RuntimeError("private model request")), "RuntimeError"),
            (InvalidSkill(), "TypeError"),
        ):
            with self.subTest(expected_type=expected_type):
                failing_agent, _, _, _, _ = build_agent(skill=skill)
                result = failing_agent.handle("u", expected_type, "什么是高血压？")
                self.assertEqual(result.answer, MODEL_ERROR_FALLBACK)
                self.assertEqual(result.trace.error_type, expected_type)
                self.assertIn("skill_error_fallback", result.trace.events)
                self.assertNotIn("private", json.dumps(result.trace.to_dict()))

    def test_35_session_and_safety_failures_return_valid_responses_without_leaks(self) -> None:
        for store in (
            RaisingStore(fail_get=True),
            RaisingStore(fail_append=True),
        ):
            with self.subTest(store=(store.fail_get, store.fail_append)):
                agent, _, _, _, _ = build_agent(store=store)
                result = agent.handle("u", "s", "什么是高血压？")
                self.assertIsInstance(result, AgentResponse)
                self.assertEqual(result.trace.error_type, "RuntimeError")
                self.assertNotIn("private", json.dumps(result.trace.to_dict()))

        agent, client, _, _, _ = build_agent(safety_checker=RaisingSafetyChecker())
        result = agent.handle("u", "s", "什么是高血压？")
        self.assertIsInstance(result, AgentResponse)
        self.assertEqual(result.route, RouteType.FALLBACK)
        self.assertEqual(result.trace.error_type, "RuntimeError")
        self.assertEqual(len(client.requests), 0)
        self.assertNotIn("private", json.dumps(result.trace.to_dict()))


if __name__ == "__main__":
    unittest.main()
