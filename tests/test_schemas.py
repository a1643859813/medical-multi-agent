from __future__ import annotations

import json
import unittest
from enum import Enum

from agent.schemas import (
    AgentResponse,
    ChatMessage,
    MessageRole,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
    TraceInfo,
    to_serializable,
)


def assert_no_enum(test_case: unittest.TestCase, value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            assert_no_enum(test_case, key)
            assert_no_enum(test_case, item)
    elif isinstance(value, list):
        for item in value:
            assert_no_enum(test_case, item)
    else:
        test_case.assertNotIsInstance(value, Enum)


def route_result() -> RouteResult:
    return RouteResult(RouteType.MEDICAL_QA, 0.8, "一般健康知识问题")


class EnumAndValidationTests(unittest.TestCase):
    def test_01_message_role_values(self) -> None:
        self.assertEqual(
            {item.value for item in MessageRole},
            {"user", "assistant", "system"},
        )

    def test_02_route_type_values(self) -> None:
        self.assertEqual(
            {item.value for item in RouteType},
            {
                "medical_qa",
                "symptom_collection",
                "risk_triage",
                "medication_info",
                "clinical_guideline",
                "lifestyle_advice",
                "icd10_lookup",
                "non_medical",
                "fallback",
            },
        )

    def test_03_risk_level_values(self) -> None:
        self.assertEqual(
            {item.value for item in RiskLevel},
            {"unknown", "low", "medium", "high", "emergency"},
        )

    def test_04_chat_message_rejects_empty_content(self) -> None:
        with self.assertRaises(ValueError):
            ChatMessage(MessageRole.USER, "")

    def test_05_chat_message_rejects_whitespace_content(self) -> None:
        with self.assertRaises(ValueError):
            ChatMessage(MessageRole.USER, "   ")

    def test_06_valid_route_result(self) -> None:
        result = route_result()
        self.assertEqual(result.route, RouteType.MEDICAL_QA)

    def test_07_confidence_below_zero_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RouteResult(RouteType.FALLBACK, -0.01, "无结果")

    def test_08_confidence_above_one_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RouteResult(RouteType.MEDICAL_QA, 1.01, "有结果")

    def test_09_empty_route_reason_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RouteResult(RouteType.MEDICAL_QA, 0.5, " ")

    def test_10_fallback_factory_fields(self) -> None:
        result = RouteResult.fallback("路由结果无法确定")
        self.assertEqual(result.route, RouteType.FALLBACK)
        self.assertEqual(result.confidence, 0)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.reason, "路由结果无法确定")


class SafetyAndSkillRequestTests(unittest.TestCase):
    def test_11_safety_result_accepts_force_route(self) -> None:
        result = SafetyResult(
            allowed=False,
            risk_level=RiskLevel.EMERGENCY,
            force_route=RouteType.RISK_TRIAGE,
            alert_triggered=True,
        )
        self.assertEqual(result.force_route, RouteType.RISK_TRIAGE)

    def test_12_skill_request_rejects_empty_user_message(self) -> None:
        with self.assertRaises(ValueError):
            SkillRequest("", "user", "session", route_result())

    def test_13_skill_request_rejects_empty_user_id(self) -> None:
        with self.assertRaises(ValueError):
            SkillRequest("问题", " ", "session", route_result())

    def test_14_skill_request_rejects_empty_session_id(self) -> None:
        with self.assertRaises(ValueError):
            SkillRequest("问题", "user", "", route_result())

    def test_15_skill_request_rejects_wrong_route_result_type(self) -> None:
        with self.assertRaises(TypeError):
            SkillRequest("问题", "user", "session", "medical_qa")  # type: ignore[arg-type]

    def test_16_skill_requests_do_not_share_history(self) -> None:
        first = SkillRequest("问题一", "user", "one", route_result())
        second = SkillRequest("问题二", "user", "two", route_result())
        first.conversation_history.append(ChatMessage(MessageRole.USER, "历史消息"))
        self.assertEqual(second.conversation_history, [])

    def test_17_history_message_serializes_correctly(self) -> None:
        request = SkillRequest(
            "问题",
            "user",
            "session",
            route_result(),
            [ChatMessage(MessageRole.ASSISTANT, "历史回答")],
        )
        self.assertEqual(
            request.to_dict()["conversation_history"],
            [{"role": "assistant", "content": "历史回答"}],
        )


class SkillResponseTests(unittest.TestCase):
    def test_18_skill_response_rejects_empty_answer(self) -> None:
        with self.assertRaises(ValueError):
            SkillResponse("", "medical_qa")

    def test_19_skill_response_rejects_empty_skill_name(self) -> None:
        with self.assertRaises(ValueError):
            SkillResponse("回答", " ")

    def test_20_default_disclaimer_exists(self) -> None:
        disclaimer = SkillResponse("回答", "medical_qa").disclaimer
        self.assertIn("健康知识参考", disclaimer)
        self.assertIn("不能替代医生", disclaimer)
        self.assertIn("诊断", disclaimer)
        self.assertIn("检查", disclaimer)
        self.assertIn("治疗", disclaimer)

    def test_21_skill_responses_do_not_share_follow_up_questions(self) -> None:
        first = SkillResponse("回答一", "medical_qa")
        second = SkillResponse("回答二", "medical_qa")
        first.follow_up_questions.append("症状持续多久？")
        self.assertEqual(second.follow_up_questions, [])

    def test_22_skill_responses_do_not_share_metadata(self) -> None:
        first = SkillResponse("回答一", "medical_qa")
        second = SkillResponse("回答二", "medical_qa")
        first.metadata["source"] = "test"
        self.assertEqual(second.metadata, {})

    def test_23_risk_level_serializes_to_string(self) -> None:
        result = SkillResponse("回答", "risk_triage", RiskLevel.HIGH).to_dict()
        self.assertEqual(result["risk_level"], "high")


class TraceInfoTests(unittest.TestCase):
    def test_24_trace_request_ids_are_unique(self) -> None:
        self.assertNotEqual(TraceInfo().request_id, TraceInfo().request_id)

    def test_25_traces_do_not_share_events(self) -> None:
        first, second = TraceInfo(), TraceInfo()
        first.add_event("router_completed")
        self.assertEqual(second.events, [])

    def test_26_add_event_accepts_non_empty_event(self) -> None:
        trace = TraceInfo()
        trace.add_event(" safety_precheck_completed ")
        self.assertEqual(trace.events, ["safety_precheck_completed"])

    def test_27_add_event_rejects_empty_event(self) -> None:
        with self.assertRaises(ValueError):
            TraceInfo().add_event("   ")

    def test_28_trace_has_no_raw_medical_text_fields(self) -> None:
        forbidden = {
            "user_message",
            "model_answer",
            "symptom_text",
            "medical_history",
            "api_key",
            "base_url",
            "authorization",
            "http_response_body",
        }
        self.assertTrue(forbidden.isdisjoint(vars(TraceInfo())))

    def test_29_trace_serialization_contains_no_enum(self) -> None:
        result = TraceInfo(
            route=RouteType.RISK_TRIAGE,
            risk_level=RiskLevel.HIGH,
        ).to_dict()
        assert_no_enum(self, result)


class AgentResponseAndSerializationTests(unittest.TestCase):
    def test_30_agent_responses_do_not_share_trace(self) -> None:
        first = AgentResponse("回答一", "one", RouteType.MEDICAL_QA)
        second = AgentResponse("回答二", "two", RouteType.MEDICAL_QA)
        self.assertIsNot(first.trace, second.trace)

    def test_31_agent_responses_do_not_share_follow_up_questions(self) -> None:
        first = AgentResponse("回答一", "one", RouteType.MEDICAL_QA)
        second = AgentResponse("回答二", "two", RouteType.MEDICAL_QA)
        first.follow_up_questions.append("是否还有其他症状？")
        self.assertEqual(second.follow_up_questions, [])

    def test_32_nested_agent_response_can_be_json_encoded(self) -> None:
        response = AgentResponse(
            answer="健康知识回答",
            session_id="session",
            route=RouteType.MEDICAL_QA,
            risk_level=RiskLevel.LOW,
            skill_name="medical_qa",
            trace=TraceInfo(route=RouteType.MEDICAL_QA, risk_level=RiskLevel.LOW),
        )
        json.dumps(response.to_dict(), ensure_ascii=False)

    def test_33_route_serializes_to_string(self) -> None:
        result = AgentResponse("回答", "session", RouteType.MEDICATION_INFO).to_dict()
        self.assertEqual(result["route"], "medication_info")

    def test_34_agent_risk_level_serializes_to_string(self) -> None:
        result = AgentResponse(
            "回答",
            "session",
            RouteType.RISK_TRIAGE,
            RiskLevel.EMERGENCY,
        ).to_dict()
        self.assertEqual(result["risk_level"], "emergency")

    def test_35_safety_force_route_serializes_to_string(self) -> None:
        result = SafetyResult(
            allowed=False,
            risk_level=RiskLevel.HIGH,
            force_route=RouteType.RISK_TRIAGE,
        ).to_dict()
        self.assertEqual(result["force_route"], "risk_triage")

    def test_36_serialization_does_not_modify_original_object(self) -> None:
        response = AgentResponse(
            "回答",
            "session",
            RouteType.MEDICAL_QA,
            RiskLevel.LOW,
        )
        response.to_dict()
        self.assertIs(response.route, RouteType.MEDICAL_QA)
        self.assertIs(response.risk_level, RiskLevel.LOW)
        self.assertIsInstance(response.trace, TraceInfo)

    def test_37_recursive_serialization_has_no_enum_and_keeps_none(self) -> None:
        value = {
            RouteType.MEDICAL_QA: [
                AgentResponse("回答", "session", RouteType.MEDICAL_QA),
                SafetyResult(True, RiskLevel.UNKNOWN, force_route=None),
            ]
        }
        result = to_serializable(value)
        self.assertIn("medical_qa", result)
        self.assertIsNone(result["medical_qa"][1]["force_route"])
        assert_no_enum(self, result)
        json.dumps(result, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
