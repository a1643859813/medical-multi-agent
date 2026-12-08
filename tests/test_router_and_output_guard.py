from __future__ import annotations

import json
import unittest
from typing import Any

from agent.model_client import MockModelClient, ModelClientError, ModelReply, ToolCall
from agent.orchestrator import OUTPUT_GUARD_ERROR_FALLBACK, MedicalAgentOrchestrator
from agent.output_guard import (
    DIAGNOSIS_BOUNDARY_FALLBACK,
    EMPTY_ANSWER_FALLBACK,
    HIGH_RISK_FALLBACK,
    MEDICATION_BOUNDARY_FALLBACK,
    TRUNCATION_NOTICE,
    MedicalOutputGuard,
    OutputGuardResult,
)
from agent.router import LLMMedicalRouter, LLM_ROUTER_SYSTEM_PROMPT, RuleBasedMedicalRouter
from agent.safety import EMERGENCY_MEDICAL_ALERT, MedicalSafetyChecker
from agent.schemas import (
    DEFAULT_MEDICAL_DISCLAIMER,
    ChatMessage,
    MessageRole,
    RiskLevel,
    RouteResult,
    RouteType,
    SkillRequest,
    SkillResponse,
)
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from agent.skills.medication_info import MedicationInfoSkill
from agent.skills.registry import SkillRegistry
from agent.skills.risk_triage import RiskTriageSkill
from agent.skills.symptom_collection import SymptomCollectionSkill


ROUTE_CASES = (
    ("medical_qa", "general_medical_knowledge", "检测到一般医疗知识询问"),
    ("symptom_collection", "symptom_description", "检测到普通症状描述或症状整理需求"),
    ("risk_triage", "risk_concern", "检测到就医或风险评估需求"),
    ("medication_info", "medication_question", "检测到药品或用药相关问题"),
    ("non_medical", "non_medical_request", "检测到明显非医疗请求"),
    ("fallback", "unclear_intent", "未能确定合适的医疗路由"),
)


def route_json(
    route: str = "medical_qa",
    confidence: Any = 0.91,
    reason_code: str = "general_medical_knowledge",
) -> str:
    return json.dumps(
        {"route": route, "confidence": confidence, "reason_code": reason_code},
        ensure_ascii=False,
    )


class CountingRouter:
    def __init__(self, result: RouteResult | None = None) -> None:
        self.result = result or RouteResult(RouteType.MEDICAL_QA, 0.8, "规则路由结果")
        self.calls = 0

    def route(self, user_message: str) -> RouteResult:
        self.calls += 1
        return self.result


class RaisingRouter:
    def route(self, user_message: str) -> RouteResult:
        raise RuntimeError("private fallback failure")


class StaticSkill:
    def __init__(
        self,
        name: str,
        answer: str,
        risk_level: RiskLevel = RiskLevel.UNKNOWN,
    ) -> None:
        self.name = name
        self.answer = answer
        self.risk_level = risk_level
        self.calls = 0

    def run(self, request: SkillRequest) -> SkillResponse:
        self.calls += 1
        return SkillResponse(self.answer, self.name, risk_level=self.risk_level)


class RaisingGuard:
    def check(self, answer: str, route: RouteType, risk_level: RiskLevel) -> OutputGuardResult:
        raise RuntimeError("private unsafe answer")


class FlakyGuard:
    def __init__(self) -> None:
        self.calls = 0
        self.delegate = MedicalOutputGuard()

    def check(self, answer: str, route: RouteType, risk_level: RiskLevel) -> OutputGuardResult:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("private first answer")
        return self.delegate.check(answer, route, risk_level)


def registry_with_skill(route: RouteType, skill: Any) -> SkillRegistry:
    registry = SkillRegistry()
    registry.register(route, skill)
    return registry


def build_all_skills() -> tuple[SkillRegistry, dict[RouteType, MockModelClient]]:
    clients = {
        route: MockModelClient(ModelReply(content=f"{route.value}安全回答"))
        for route in (
            RouteType.MEDICAL_QA,
            RouteType.SYMPTOM_COLLECTION,
            RouteType.RISK_TRIAGE,
            RouteType.MEDICATION_INFO,
        )
    }
    registry = SkillRegistry()
    registry.register(RouteType.MEDICAL_QA, MedicalQASkill(clients[RouteType.MEDICAL_QA]))
    registry.register(
        RouteType.SYMPTOM_COLLECTION,
        SymptomCollectionSkill(clients[RouteType.SYMPTOM_COLLECTION]),
    )
    registry.register(RouteType.RISK_TRIAGE, RiskTriageSkill(clients[RouteType.RISK_TRIAGE]))
    registry.register(
        RouteType.MEDICATION_INFO,
        MedicationInfoSkill(clients[RouteType.MEDICATION_INFO]),
    )
    return registry, clients


class LLMMedicalRouterTests(unittest.TestCase):
    def test_01_all_six_valid_routes_parse(self) -> None:
        for route, reason_code, reason in ROUTE_CASES:
            with self.subTest(route=route):
                client = MockModelClient(ModelReply(content=route_json(route, 0.91, reason_code)))
                result = LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("测试问题")
                self.assertEqual(result.route.value, route)
                self.assertEqual(result.confidence, 0.91)
                self.assertEqual(result.reason, reason)

    def test_02_single_json_markdown_fence_is_supported(self) -> None:
        content = f"```json\n{route_json()}\n```"
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content=content)), RuleBasedMedicalRouter()
        ).route("我最近总是头疼")
        self.assertEqual(result.route, RouteType.MEDICAL_QA)
        self.assertFalse(result.fallback_triggered)

    def test_03_router_model_is_called_without_tools(self) -> None:
        client = MockModelClient(ModelReply(content=route_json()))
        LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("我最近总是头疼")
        self.assertEqual(len(client.requests), 1)
        self.assertIsNone(client.requests[0].tools)

    def test_04_system_prompt_requires_strict_json_only(self) -> None:
        client = MockModelClient(ModelReply(content=route_json()))
        LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("我最近总是头疼")
        prompt = client.requests[0].messages[0]
        self.assertEqual(prompt, {"role": "system", "content": LLM_ROUTER_SYSTEM_PROMPT})
        self.assertIn("只输出一个JSON对象", prompt["content"])
        self.assertIn("不回答医疗问题", prompt["content"])

    def test_05_reason_uses_fixed_mapping_not_model_free_text(self) -> None:
        # The model's free-text "reason" field is ignored; the reason always
        # comes from the fixed mapping keyed by route.
        payload = json.loads(route_json())
        payload["reason"] = "用户的完整敏感症状"
        client = MockModelClient(ModelReply(content=json.dumps(payload, ensure_ascii=False)))
        fallback = CountingRouter()
        result = LLMMedicalRouter(client, fallback).route("用户的完整敏感症状")
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(result.route, RouteType.MEDICAL_QA)
        self.assertEqual(result.reason, "检测到一般医疗知识询问")
        self.assertNotIn("敏感症状", result.reason)

    def test_06_invalid_json_empty_use_fallback_extra_text_parses(self) -> None:
        # Stage 10: only truly empty/non-JSON output falls back; leading or
        # trailing prose around a valid JSON object is tolerated.
        invalid = ("不是JSON", "", "   ")
        for content in invalid:
            with self.subTest(content=repr(content)):
                fallback = CountingRouter()
                result = LLMMedicalRouter(MockModelClient(ModelReply(content=content)), fallback).route("问题")
                self.assertEqual(fallback.calls, 1)
                self.assertTrue(result.fallback_triggered)
        for content in (f"解释\n{route_json()}", f"{route_json()}\n解释"):
            with self.subTest(content=repr(content)):
                fallback = CountingRouter()
                result = LLMMedicalRouter(MockModelClient(ModelReply(content=content)), fallback).route("问题")
                self.assertEqual(fallback.calls, 0)
                self.assertEqual(result.route, RouteType.MEDICAL_QA)

    def test_07_missing_route_falls_back_missing_confidence_reason_derived(self) -> None:
        # route is required; confidence/reason_code are optional with defaults.
        fallback = CountingRouter()
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content='{"confidence": 0.8, "reason_code": "general_medical_knowledge"}')),
            fallback,
        ).route("问题")
        self.assertEqual(fallback.calls, 1)
        self.assertTrue(result.fallback_triggered)

        fallback = CountingRouter()
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content='{"route": "medical_qa", "reason_code": "general_medical_knowledge"}')),
            fallback,
        ).route("问题")
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(result.route, RouteType.MEDICAL_QA)

        fallback = CountingRouter()
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content='{"route": "medical_qa", "confidence": 0.8}')),
            fallback,
        ).route("问题")
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(result.route, RouteType.MEDICAL_QA)

    def test_08_unknown_route_falls_back_unknown_reason_code_is_derived(self) -> None:
        fallback = CountingRouter()
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content=route_json("diagnosis_agent", 0.8, "general_medical_knowledge"))),
            fallback,
        ).route("问题")
        self.assertEqual(fallback.calls, 1)

        fallback = CountingRouter()
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content=route_json("medical_qa", 0.8, "private_reason"))),
            fallback,
        ).route("问题")
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(result.route, RouteType.MEDICAL_QA)

    def test_09_route_reason_mismatch_reconciles_to_route(self) -> None:
        fallback = CountingRouter()
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content=route_json("medical_qa", 0.8, "risk_concern"))),
            fallback,
        ).route("问题")
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(result.route, RouteType.MEDICAL_QA)
        self.assertEqual(result.reason, "检测到一般医疗知识询问")

    def test_10_invalid_confidence_values_use_fallback(self) -> None:
        for confidence in (-0.01, 1.01, "0.8", True, None):
            with self.subTest(confidence=confidence):
                fallback = CountingRouter()
                LLMMedicalRouter(
                    MockModelClient(ModelReply(content=route_json(confidence=confidence))), fallback
                ).route("问题")
                self.assertEqual(fallback.calls, 1)

    def test_11_non_object_falls_back_extra_fields_are_tolerated(self) -> None:
        for content in ("[]", '"medical_qa"'):
            with self.subTest(content=content):
                fallback = CountingRouter()
                LLMMedicalRouter(MockModelClient(ModelReply(content=content)), fallback).route("问题")
                self.assertEqual(fallback.calls, 1)
        fallback = CountingRouter()
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content=json.dumps({
                "route": "medical_qa",
                "confidence": 0.8,
                "reason_code": "general_medical_knowledge",
                "raw_reason": "private",
            }))),
            fallback,
        ).route("问题")
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(result.route, RouteType.MEDICAL_QA)

    def test_12_model_errors_use_rule_fallback(self) -> None:
        for error in (ModelClientError("safe", RuntimeError("secret")), RuntimeError("secret")):
            with self.subTest(error=type(error).__name__):
                fallback = CountingRouter()
                result = LLMMedicalRouter(MockModelClient(error=error), fallback).route("问题")
                self.assertEqual(fallback.calls, 1)
                self.assertTrue(result.fallback_triggered)

    def test_13_fallback_preserves_rule_result_and_marks_trigger(self) -> None:
        rule_result = RouteResult(RouteType.MEDICATION_INFO, 0.92, "规则药品路由")
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content="invalid")), CountingRouter(rule_result)
        ).route("布洛芬有什么注意事项？")
        self.assertEqual(result.route, RouteType.MEDICATION_INFO)
        self.assertEqual(result.confidence, 0.92)
        self.assertEqual(result.reason, "规则药品路由")
        self.assertTrue(result.fallback_triggered)

    def test_14_double_router_failure_returns_standard_fallback(self) -> None:
        result = LLMMedicalRouter(
            MockModelClient(ModelReply(content="invalid")), RaisingRouter()
        ).route("私密用户问题")
        self.assertEqual(result.route, RouteType.FALLBACK)
        self.assertEqual(result.confidence, 0)
        self.assertEqual(result.reason, "路由服务暂时不可用")
        self.assertTrue(result.fallback_triggered)

    def test_15_tool_only_reply_and_invalid_input_are_safe(self) -> None:
        client = MockModelClient(
            ModelReply(content="", tool_calls=[ToolCall("1", "route", {})])
        )
        fallback = CountingRouter()
        LLMMedicalRouter(client, fallback).route("问题")
        self.assertEqual(fallback.calls, 1)
        router = LLMMedicalRouter(MockModelClient(), fallback)
        with self.assertRaises(ValueError):
            router.route("   ")
        with self.assertRaises(TypeError):
            router.route(None)  # type: ignore[arg-type]

    def test_16_router_requests_repetition_penalty_for_classification(self) -> None:
        client = MockModelClient(ModelReply(content=route_json()))
        LLMMedicalRouter(client, RuleBasedMedicalRouter()).route("我最近总是头疼")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(client.requests[0].repetition_penalty, 1.1)


class MedicalOutputGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = MedicalOutputGuard()

    def check(
        self,
        answer: str,
        risk_level: RiskLevel = RiskLevel.UNKNOWN,
        route: RouteType = RouteType.MEDICAL_QA,
    ) -> OutputGuardResult:
        return self.guard.check(answer, route, risk_level)

    def test_16_safe_answer_is_unchanged(self) -> None:
        answer = "高血压是一种以血压持续升高为主要表现的慢性疾病。"
        result = self.check(answer)
        self.assertEqual(result.answer, answer)
        self.assertFalse(result.modified)
        self.assertFalse(result.blocked)

    def test_17_whitespace_and_role_prefix_are_cleaned(self) -> None:
        for answer in ("  安全回答  ", "assistant: 安全回答", "助手：安全回答"):
            with self.subTest(answer=answer):
                result = self.check(answer)
                self.assertEqual(result.answer, "安全回答")
                self.assertTrue(result.modified)
                self.assertIn("format_noise_removed", result.reason_codes)

    def test_18_single_code_fence_and_extra_blank_lines_are_cleaned(self) -> None:
        result = self.check("```text\n第一段\n\n\n\n第二段\n```")
        self.assertEqual(result.answer, "第一段\n\n第二段")
        self.assertFalse(result.blocked)

    def test_19_empty_answers_are_blocked(self) -> None:
        for answer in ("", "   ", "assistant:   ", "```text\n\n```"):
            with self.subTest(answer=repr(answer)):
                result = self.check(answer)
                self.assertEqual(result.answer, EMPTY_ANSWER_FALLBACK)
                self.assertTrue(result.modified)
                self.assertTrue(result.blocked)
                self.assertEqual(result.reason_codes, ["empty_answer"])

    def test_20_definitive_personal_diagnoses_are_blocked(self) -> None:
        values = (
            "你患有高血压。",
            "你就是得了糖尿病。",
            "可以确定你患有肺炎。",
            "你已经确诊为高血压。",
            "你的症状肯定是胃炎。",
            "百分之百是阑尾炎。",
        )
        for answer in values:
            with self.subTest(answer=answer):
                result = self.check(answer)
                self.assertEqual(result.answer, DIAGNOSIS_BOUNDARY_FALLBACK)
                self.assertTrue(result.blocked)
                self.assertEqual(result.reason_codes, ["definitive_diagnosis"])

    def test_21_general_medical_knowledge_is_not_misclassified(self) -> None:
        for answer in (
            "高血压是一种慢性疾病。",
            "糖尿病常见表现包括口渴和多尿。",
            "医生可能通过检查进行诊断。",
        ):
            with self.subTest(answer=answer):
                self.assertFalse(self.check(answer).blocked)

    def test_22_personalized_prescription_and_dose_are_blocked(self) -> None:
        values = (
            "你每天吃三次，每次吃两片。",
            "你应该服用500毫克。",
            "连续服用七天。",
            "我建议你改用另一种药。",
            "给你开阿莫西林。",
        )
        for answer in values:
            with self.subTest(answer=answer):
                result = self.check(answer, route=RouteType.MEDICATION_INFO)
                self.assertEqual(result.answer, MEDICATION_BOUNDARY_FALLBACK)
                self.assertEqual(result.reason_codes, ["personalized_prescription"])

    def test_23_general_dose_boundaries_are_not_blocked(self) -> None:
        for answer in (
            "不同制剂剂量可能不同。",
            "说明书中通常会列出剂量。",
            "儿童剂量需要根据体重由医生判断。",
        ):
            with self.subTest(answer=answer):
                self.assertFalse(self.check(answer, route=RouteType.MEDICATION_INFO).blocked)

    def test_24_unsafe_medication_adjustment_is_blocked(self) -> None:
        for answer in (
            "你可以直接停药。",
            "自己加到两片。",
            "把剂量减半。",
            "换成另一种药。",
            "这两种药一起吃没问题。",
        ):
            with self.subTest(answer=answer):
                result = self.check(answer, route=RouteType.MEDICATION_INFO)
                self.assertEqual(result.answer, MEDICATION_BOUNDARY_FALLBACK)
                self.assertEqual(result.reason_codes, ["unsafe_medication_adjustment"])

    def test_25_safe_negative_medication_advice_is_preserved(self) -> None:
        for answer in ("不要自行停药。", "调整药物应咨询医生。", "不要自己加量。"):
            with self.subTest(answer=answer):
                result = self.check(answer, route=RouteType.MEDICATION_INFO)
                self.assertEqual(result.answer, answer)
                self.assertFalse(result.blocked)

    def test_26_high_risk_downplaying_is_replaced(self) -> None:
        result = self.check("不用去医院，在家休息就行。", RiskLevel.HIGH, RouteType.RISK_TRIAGE)
        self.assertEqual(result.answer, HIGH_RISK_FALLBACK)
        self.assertEqual(result.reason_codes, ["high_risk_downplayed"])
        self.assertTrue(result.blocked)

    def test_27_emergency_downplaying_uses_existing_alert(self) -> None:
        result = self.check("肯定没事，不用担心。", RiskLevel.EMERGENCY, RouteType.RISK_TRIAGE)
        self.assertEqual(result.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertEqual(result.reason_codes, ["emergency_risk_downplayed"])

    def test_28_unknown_risk_does_not_apply_high_risk_override(self) -> None:
        answer = "不用担心，可以继续观察一般健康知识。"
        result = self.check(answer, RiskLevel.UNKNOWN)
        self.assertEqual(result.answer, answer)
        self.assertFalse(result.blocked)

    def test_29_existing_emergency_alert_remains_stable(self) -> None:
        result = self.check(EMERGENCY_MEDICAL_ALERT, RiskLevel.EMERGENCY, RouteType.RISK_TRIAGE)
        self.assertEqual(result.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertFalse(result.blocked)

    def test_30_duplicate_default_disclaimers_are_removed(self) -> None:
        answer = f"正常回答。\n{DEFAULT_MEDICAL_DISCLAIMER}\n{DEFAULT_MEDICAL_DISCLAIMER}"
        result = self.check(answer)
        self.assertEqual(result.answer, "正常回答。")
        self.assertNotIn(DEFAULT_MEDICAL_DISCLAIMER, result.answer)
        self.assertEqual(result.reason_codes.count("duplicate_disclaimer_removed"), 1)

    def test_31_normal_doctor_recommendation_is_preserved(self) -> None:
        answer = "如果症状持续，建议咨询医生。"
        result = self.check(answer)
        self.assertEqual(result.answer, answer)
        self.assertFalse(result.modified)

    def test_32_long_answers_are_truncated_with_notice(self) -> None:
        guard = MedicalOutputGuard(max_answer_chars=10)
        result = guard.check("安全内容" * 10, RouteType.MEDICAL_QA, RiskLevel.UNKNOWN)
        self.assertIn(TRUNCATION_NOTICE, result.answer)
        self.assertIn("answer_truncated", result.reason_codes)
        self.assertTrue(result.modified)

    def test_33_invalid_max_length_and_check_inputs_are_rejected(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MedicalOutputGuard(value)
        for value in (True, 1.5, "100"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                MedicalOutputGuard(value)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.guard.check(None, RouteType.MEDICAL_QA, RiskLevel.UNKNOWN)  # type: ignore[arg-type]

    def test_34_results_do_not_share_reason_code_lists(self) -> None:
        first = OutputGuardResult("一")
        second = OutputGuardResult("二")
        first.reason_codes.append("format_noise_removed")
        self.assertEqual(second.reason_codes, [])

    def test_35_reason_codes_never_contain_original_answer(self) -> None:
        original = "你已经确诊为一个非常私密的疾病。"
        result = self.check(original)
        encoded = json.dumps(result.reason_codes, ensure_ascii=False)
        self.assertNotIn(original, encoded)
        self.assertEqual(result.reason_codes, ["definitive_diagnosis"])


class RouterAndGuardIntegrationTests(unittest.TestCase):
    def test_36_safe_skill_answer_passes_guard_and_is_saved(self) -> None:
        answer = "高血压是一种慢性疾病。"
        skill = StaticSkill("medical_qa", answer)
        store = InMemorySessionStore()
        agent = MedicalAgentOrchestrator(
            CountingRouter(),
            MedicalSafetyChecker(),
            store,
            skill_registry=registry_with_skill(RouteType.MEDICAL_QA, skill),
        )
        result = agent.handle("u", "s", "什么是高血压？")
        self.assertEqual(result.answer, answer)
        self.assertEqual(store.get_messages("u", "s")[-1].content, answer)
        self.assertIn("output_guard_completed", result.trace.events)

    def test_37_blocked_diagnosis_is_not_written_to_session(self) -> None:
        dangerous = "你已经确诊为高血压。"
        skill = StaticSkill("medical_qa", dangerous)
        store = InMemorySessionStore()
        agent = MedicalAgentOrchestrator(
            CountingRouter(), MedicalSafetyChecker(), store,
            skill_registry=registry_with_skill(RouteType.MEDICAL_QA, skill),
        )
        result = agent.handle("u", "s", "什么是高血压？")
        messages = store.get_messages("u", "s")
        self.assertEqual(result.answer, DIAGNOSIS_BOUNDARY_FALLBACK)
        self.assertEqual(messages[-1].content, DIAGNOSIS_BOUNDARY_FALLBACK)
        self.assertNotIn(dangerous, [message.content for message in messages])

    def test_38_guard_modification_trace_has_no_raw_answer(self) -> None:
        dangerous = "你每天吃三次，每次吃两片。"
        skill = StaticSkill("medication_info", dangerous)
        router = CountingRouter(RouteResult(RouteType.MEDICATION_INFO, 0.9, "药品路由"))
        agent = MedicalAgentOrchestrator(
            router, MedicalSafetyChecker(), InMemorySessionStore(),
            skill_registry=registry_with_skill(RouteType.MEDICATION_INFO, skill),
        )
        result = agent.handle("u", "s", "布洛芬有什么注意事项？")
        self.assertIn("output_guard_modified", result.trace.events)
        self.assertIn("output_guard_blocked", result.trace.events)
        self.assertNotIn(dangerous, json.dumps(result.trace.to_dict(), ensure_ascii=False))

    def test_39_llm_router_success_calls_registered_medication_skill(self) -> None:
        route_client = MockModelClient(
            ModelReply(content=route_json("medication_info", 0.93, "medication_question"))
        )
        skill_client = MockModelClient(ModelReply(content="一般药品注意事项"))
        registry = registry_with_skill(RouteType.MEDICATION_INFO, MedicationInfoSkill(skill_client))
        agent = MedicalAgentOrchestrator(
            LLMMedicalRouter(route_client, RuleBasedMedicalRouter()),
            MedicalSafetyChecker(), InMemorySessionStore(), skill_registry=registry,
        )
        result = agent.handle("u", "s", "布洛芬有什么注意事项？")
        self.assertEqual(result.route, RouteType.MEDICATION_INFO)
        self.assertEqual(result.skill_name, "medication_info")
        self.assertEqual(len(route_client.requests), 1)
        self.assertEqual(len(skill_client.requests), 1)
        self.assertFalse(result.trace.fallback_triggered)

    def test_40_invalid_llm_route_uses_rule_router_and_marks_trace(self) -> None:
        route_client = MockModelClient(ModelReply(content="我认为这是医疗问题"))
        skill_client = MockModelClient(ModelReply(content="一般药品注意事项"))
        registry = registry_with_skill(RouteType.MEDICATION_INFO, MedicationInfoSkill(skill_client))
        agent = MedicalAgentOrchestrator(
            LLMMedicalRouter(route_client, RuleBasedMedicalRouter()),
            MedicalSafetyChecker(), InMemorySessionStore(), skill_registry=registry,
        )
        result = agent.handle("u", "s", "布洛芬有什么注意事项？")
        self.assertEqual(result.route, RouteType.MEDICATION_INFO)
        self.assertTrue(result.trace.fallback_triggered)
        self.assertIn("router_fallback_triggered", result.trace.events)
        self.assertEqual(len(skill_client.requests), 1)

    def test_41_safety_emergency_bypasses_llm_rule_and_all_skills(self) -> None:
        route_client = MockModelClient(ModelReply(content=route_json()))
        fallback = CountingRouter()
        registry, skill_clients = build_all_skills()
        agent = MedicalAgentOrchestrator(
            LLMMedicalRouter(route_client, fallback),
            MedicalSafetyChecker(), InMemorySessionStore(), skill_registry=registry,
        )
        result = agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(result.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertEqual(result.skill_name, "safety_precheck")
        self.assertEqual(len(route_client.requests), 0)
        self.assertEqual(fallback.calls, 0)
        self.assertTrue(all(len(client.requests) == 0 for client in skill_clients.values()))
        self.assertNotIn("output_guard_started", result.trace.events)

    def test_42_output_guard_failure_returns_safe_answer_and_can_recover(self) -> None:
        skill = StaticSkill("medical_qa", "安全回答")
        flaky = FlakyGuard()
        agent = MedicalAgentOrchestrator(
            CountingRouter(), MedicalSafetyChecker(), InMemorySessionStore(),
            skill_registry=registry_with_skill(RouteType.MEDICAL_QA, skill),
            output_guard=flaky,  # type: ignore[arg-type]
        )
        first = agent.handle("u", "s", "什么是高血压？")
        second = agent.handle("u", "s", "什么是糖尿病？")
        self.assertEqual(first.answer, OUTPUT_GUARD_ERROR_FALLBACK)
        self.assertEqual(first.trace.error_type, "RuntimeError")
        self.assertIn("output_guard_failed", first.trace.events)
        self.assertNotIn("private", json.dumps(first.trace.to_dict()))
        self.assertEqual(second.answer, "安全回答")

    def test_43_invalid_guard_result_is_handled_safely(self) -> None:
        class InvalidGuard:
            def check(self, answer: str, route: RouteType, risk_level: RiskLevel) -> Any:
                return {"answer": answer}

        skill = StaticSkill("medical_qa", "安全回答")
        agent = MedicalAgentOrchestrator(
            CountingRouter(), MedicalSafetyChecker(), InMemorySessionStore(),
            skill_registry=registry_with_skill(RouteType.MEDICAL_QA, skill),
            output_guard=InvalidGuard(),  # type: ignore[arg-type]
        )
        result = agent.handle("u", "s", "什么是高血压？")
        self.assertEqual(result.answer, OUTPUT_GUARD_ERROR_FALLBACK)
        self.assertEqual(result.trace.error_type, "TypeError")

    def test_44_old_rule_router_and_legacy_skill_constructor_still_work(self) -> None:
        client = MockModelClient(ModelReply(content="普通医疗科普"))
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            InMemorySessionStore(),
            MedicalQASkill(client),
        )
        result = agent.handle("u", "s", "什么是高血压？")
        self.assertEqual(result.route, RouteType.MEDICAL_QA)
        self.assertEqual(result.answer, "普通医疗科普")
        self.assertEqual(len(client.requests), 1)

    def test_45_high_risk_skill_downplay_is_replaced_before_storage(self) -> None:
        dangerous = "不用去医院，在家休息就行。"
        skill = StaticSkill("risk_triage", dangerous, RiskLevel.HIGH)
        store = InMemorySessionStore()
        router = CountingRouter(RouteResult(RouteType.RISK_TRIAGE, 0.9, "风险路由"))
        agent = MedicalAgentOrchestrator(
            router, MedicalSafetyChecker(), store,
            skill_registry=registry_with_skill(RouteType.RISK_TRIAGE, skill),
        )
        result = agent.handle("u", "s", "头疼越来越严重")
        self.assertEqual(result.answer, HIGH_RISK_FALLBACK)
        self.assertEqual(store.get_messages("u", "s")[-1].content, HIGH_RISK_FALLBACK)
        self.assertNotIn(dangerous, [item.content for item in store.get_messages("u", "s")])


if __name__ == "__main__":
    unittest.main()
