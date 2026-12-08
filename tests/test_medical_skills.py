from __future__ import annotations

import json
import unittest
from typing import Any

from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import (
    MODEL_ERROR_FALLBACK,
    NON_MEDICAL_FALLBACK,
    ROUTER_FALLBACK,
    SYMPTOM_COLLECTION_FALLBACK,
    MedicalAgentOrchestrator,
)
from agent.router import RuleBasedMedicalRouter
from agent.safety import EMERGENCY_MEDICAL_ALERT, MedicalSafetyChecker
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
from agent.skills.medication_info import (
    AMBIGUOUS_MEDICATION_REPLY,
    DOSE_BOUNDARY_REPLY,
    EMPTY_MEDICATION_REPLY,
    MEDICATION_INFO_SYSTEM_PROMPT,
    MedicationInfoSkill,
)
from agent.skills.medical_qa import MedicalQASkill
from agent.skills.registry import SkillRegistry
from agent.skills.risk_triage import (
    EMPTY_TRIAGE_REPLY,
    HIGH_EMPTY_TRIAGE_REPLY,
    RISK_TRIAGE_SYSTEM_PROMPT,
    RiskTriageSkill,
    determine_risk_level,
)
from agent.skills.symptom_collection import (
    EMPTY_SYMPTOM_REPLY,
    SYMPTOM_COLLECTION_SYSTEM_PROMPT,
    SymptomCollectionSkill,
)


def make_request(
    route: RouteType,
    message: str,
    history: list[ChatMessage] | None = None,
) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id="user-1",
        session_id="session-1",
        route_result=RouteResult(route, 0.9, "测试路由"),
        conversation_history=list(history or []),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


class SimpleSkill:
    def __init__(self, name: str) -> None:
        self.name = name

    def run(self, request: SkillRequest) -> SkillResponse:
        return SkillResponse("测试回答", self.name)


class FlakySkill:
    name = "medical_qa"

    def __init__(self) -> None:
        self.calls = 0

    def run(self, request: SkillRequest) -> SkillResponse:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("private request body")
        return SkillResponse("恢复后的回答", self.name)


class CountingRegistry(SkillRegistry):
    def __init__(self) -> None:
        super().__init__()
        self.get_calls = 0

    def get(self, route: RouteType) -> Any:
        self.get_calls += 1
        return super().get(route)


def build_full_agent() -> tuple[
    MedicalAgentOrchestrator,
    dict[RouteType, MockModelClient],
    SkillRegistry,
    InMemorySessionStore,
]:
    clients = {
        RouteType.MEDICAL_QA: MockModelClient(ModelReply(content="医疗知识回答")),
        RouteType.SYMPTOM_COLLECTION: MockModelClient(ModelReply(content="症状整理回答")),
        RouteType.RISK_TRIAGE: MockModelClient(ModelReply(content="风险说明回答")),
        RouteType.MEDICATION_INFO: MockModelClient(ModelReply(content="药品知识回答")),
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
    store = InMemorySessionStore()
    agent = MedicalAgentOrchestrator(
        router=RuleBasedMedicalRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=store,
        skill_registry=registry,
    )
    return agent, clients, registry, store


class SkillRegistryTests(unittest.TestCase):
    def test_01_register_and_get_medical_qa(self) -> None:
        registry = SkillRegistry()
        skill = SimpleSkill("medical_qa")
        registry.register(RouteType.MEDICAL_QA, skill)
        self.assertIs(registry.get(RouteType.MEDICAL_QA), skill)
        self.assertTrue(registry.has(RouteType.MEDICAL_QA))

    def test_02_all_four_medical_routes_can_be_registered(self) -> None:
        registry = SkillRegistry()
        for route in (
            RouteType.MEDICAL_QA,
            RouteType.SYMPTOM_COLLECTION,
            RouteType.RISK_TRIAGE,
            RouteType.MEDICATION_INFO,
        ):
            skill = SimpleSkill(route.value)
            registry.register(route, skill)
            self.assertIs(registry.get(route), skill)

    def test_03_duplicate_route_is_rejected(self) -> None:
        registry = SkillRegistry()
        registry.register(RouteType.MEDICAL_QA, SimpleSkill("first"))
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(RouteType.MEDICAL_QA, SimpleSkill("second"))

    def test_04_missing_route_returns_none(self) -> None:
        registry = SkillRegistry()
        self.assertIsNone(registry.get(RouteType.RISK_TRIAGE))
        self.assertFalse(registry.has(RouteType.RISK_TRIAGE))

    def test_05_non_medical_and_fallback_cannot_be_registered(self) -> None:
        for route in (RouteType.NON_MEDICAL, RouteType.FALLBACK):
            with self.subTest(route=route.value), self.assertRaises(ValueError):
                SkillRegistry().register(route, SimpleSkill(route.value))

    def test_06_registered_routes_is_an_independent_copy(self) -> None:
        registry = SkillRegistry()
        registry.register(RouteType.MEDICAL_QA, SimpleSkill("medical_qa"))
        routes = registry.registered_routes()
        routes.clear()
        self.assertEqual(registry.registered_routes(), {RouteType.MEDICAL_QA})

    def test_07_invalid_route_and_invalid_skill_are_rejected(self) -> None:
        registry = SkillRegistry()
        with self.assertRaises(TypeError):
            registry.register("medical_qa", SimpleSkill("medical_qa"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            registry.register(RouteType.MEDICAL_QA, object())  # type: ignore[arg-type]

    def test_08_empty_registry_does_not_create_skills_or_models(self) -> None:
        registry = SkillRegistry()
        self.assertEqual(registry.registered_routes(), set())
        self.assertEqual(vars(registry), {"_skills": {}})


class SymptomCollectionSkillTests(unittest.TestCase):
    def test_09_calls_mock_once_without_tools(self) -> None:
        client = MockModelClient(ModelReply(content="整理结果"))
        result = SymptomCollectionSkill(client).run(
            make_request(RouteType.SYMPTOM_COLLECTION, "我最近总是头疼")
        )
        self.assertEqual(result.answer, "整理结果")
        self.assertEqual(len(client.requests), 1)
        self.assertIsNone(client.requests[0].tools)

    def test_10_system_prompt_is_first_and_forbids_diagnosis(self) -> None:
        client = MockModelClient(ModelReply(content="整理结果"))
        SymptomCollectionSkill(client).run(
            make_request(RouteType.SYMPTOM_COLLECTION, "我最近总是头疼")
        )
        first = client.requests[0].messages[0]
        self.assertEqual(first["role"], "system")
        self.assertEqual(first["content"], SYMPTOM_COLLECTION_SYSTEM_PROMPT)
        self.assertIn("不得", first["content"])
        self.assertIn("诊断", first["content"])

    def test_11_history_precedes_current_message_and_current_appears_once(self) -> None:
        history = [
            ChatMessage(MessageRole.USER, "昨天开始头疼"),
            ChatMessage(MessageRole.ASSISTANT, "请继续描述"),
        ]
        client = MockModelClient(ModelReply(content="整理结果"))
        SymptomCollectionSkill(client).run(
            make_request(RouteType.SYMPTOM_COLLECTION, "现在还有恶心", history)
        )
        messages = client.requests[0].messages
        self.assertEqual([item["role"] for item in messages], ["system", "user", "assistant", "user"])
        self.assertEqual([item["content"] for item in messages].count("现在还有恶心"), 1)

    def test_12_response_fields_are_stable(self) -> None:
        client = MockModelClient(ModelReply(content="整理结果"))
        result = SymptomCollectionSkill(client).run(
            make_request(RouteType.SYMPTOM_COLLECTION, "我最近总是头疼")
        )
        self.assertEqual(result.skill_name, "symptom_collection")
        self.assertEqual(result.risk_level, RiskLevel.UNKNOWN)
        self.assertEqual(result.disclaimer, DEFAULT_MEDICAL_DISCLAIMER)

    def test_13_follow_up_questions_are_deterministic_and_at_most_four(self) -> None:
        client = MockModelClient(ModelReply(content="整理结果"))
        request = make_request(RouteType.SYMPTOM_COLLECTION, "头疼")
        first = SymptomCollectionSkill(client).run(request).follow_up_questions
        second = SymptomCollectionSkill(client).run(request).follow_up_questions
        self.assertEqual(first, second)
        self.assertLessEqual(len(first), 4)
        self.assertGreater(len(first), 0)

    def test_14_provided_time_is_not_asked_again(self) -> None:
        client = MockModelClient(ModelReply(content="整理结果"))
        result = SymptomCollectionSkill(client).run(
            make_request(RouteType.SYMPTOM_COLLECTION, "昨天开始头疼")
        )
        self.assertNotIn("症状最早是什么时候开始的？", result.follow_up_questions)

    def test_15_empty_model_reply_uses_fixed_fallback(self) -> None:
        for content in ("", "   "):
            with self.subTest(content=repr(content)):
                client = MockModelClient(ModelReply(content=content))
                result = SymptomCollectionSkill(client).run(
                    make_request(RouteType.SYMPTOM_COLLECTION, "我最近头疼")
                )
                self.assertEqual(result.answer, EMPTY_SYMPTOM_REPLY)

    def test_16_metadata_contains_no_user_or_model_text(self) -> None:
        message, answer = "我的私密症状正文", "私密模型整理正文"
        client = MockModelClient(ModelReply(content=answer))
        result = SymptomCollectionSkill(client).run(
            make_request(RouteType.SYMPTOM_COLLECTION, message)
        )
        encoded = json.dumps(result.metadata, ensure_ascii=False)
        self.assertEqual(result.metadata, {"backend": "MockModelClient", "history_used": False})
        self.assertNotIn(message, encoded)
        self.assertNotIn(answer, encoded)


class MedicationInfoSkillTests(unittest.TestCase):
    def test_17_general_question_calls_model_once_without_tools(self) -> None:
        client = MockModelClient(ModelReply(content="常见注意事项"))
        MedicationInfoSkill(client).run(
            make_request(RouteType.MEDICATION_INFO, "布洛芬有什么常见注意事项？")
        )
        self.assertEqual(len(client.requests), 1)
        self.assertIsNone(client.requests[0].tools)

    def test_18_system_prompt_forbids_prescription_and_dose_changes(self) -> None:
        client = MockModelClient(ModelReply(content="常见注意事项"))
        MedicationInfoSkill(client).run(
            make_request(RouteType.MEDICATION_INFO, "布洛芬有什么常见注意事项？")
        )
        prompt = client.requests[0].messages[0]["content"]
        self.assertEqual(prompt, MEDICATION_INFO_SYSTEM_PROMPT)
        self.assertIn("不开处方", prompt)
        self.assertIn("不得建议自行加量、减量或停药", prompt)

    def test_19_vague_reference_without_history_clarifies_without_model(self) -> None:
        client = MockModelClient(ModelReply(content="不应调用"))
        result = MedicationInfoSkill(client).run(
            make_request(RouteType.MEDICATION_INFO, "这个药有什么副作用？")
        )
        self.assertEqual(result.answer, AMBIGUOUS_MEDICATION_REPLY)
        self.assertEqual(len(client.requests), 0)
        self.assertEqual(result.metadata["response_mode"], "name_clarification")

    def test_20_vague_reference_with_named_history_can_call_model(self) -> None:
        history = [ChatMessage(MessageRole.USER, "我说的是布洛芬")]
        client = MockModelClient(ModelReply(content="常见注意事项"))
        MedicationInfoSkill(client).run(
            make_request(RouteType.MEDICATION_INFO, "这个药有什么副作用？", history)
        )
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(client.requests[0].messages[1]["content"], "我说的是布洛芬")

    def test_21_dose_requests_use_fixed_boundary_without_model(self) -> None:
        for message in ("布洛芬我一天应该吃几片？", "我应该吃多少毫克？", "可以自己加量吗？"):
            with self.subTest(message=message):
                client = MockModelClient(ModelReply(content="不应调用"))
                result = MedicationInfoSkill(client).run(
                    make_request(RouteType.MEDICATION_INFO, message)
                )
                self.assertEqual(result.answer, DOSE_BOUNDARY_REPLY)
                self.assertEqual(len(client.requests), 0)
                self.assertEqual(result.metadata["response_mode"], "dose_boundary")

    def test_22_all_non_ambiguous_results_recommend_doctor_or_pharmacist(self) -> None:
        normal_client = MockModelClient(ModelReply(content="常见注意事项"))
        normal = MedicationInfoSkill(normal_client).run(
            make_request(RouteType.MEDICATION_INFO, "布洛芬有什么注意事项？")
        )
        dose = MedicationInfoSkill(MockModelClient()).run(
            make_request(RouteType.MEDICATION_INFO, "布洛芬一天吃几片？")
        )
        for result in (normal, dose):
            self.assertTrue("医生" in result.answer or "药师" in result.answer)

    def test_23_response_fields_are_stable(self) -> None:
        client = MockModelClient(ModelReply(content="常见注意事项"))
        result = MedicationInfoSkill(client).run(
            make_request(RouteType.MEDICATION_INFO, "布洛芬有什么注意事项？")
        )
        self.assertEqual(result.skill_name, "medication_info")
        self.assertEqual(result.risk_level, RiskLevel.UNKNOWN)
        self.assertEqual(result.disclaimer, DEFAULT_MEDICAL_DISCLAIMER)

    def test_24_empty_model_reply_uses_safe_fallback(self) -> None:
        client = MockModelClient(ModelReply(content="   "))
        result = MedicationInfoSkill(client).run(
            make_request(RouteType.MEDICATION_INFO, "布洛芬有什么注意事项？")
        )
        self.assertEqual(result.answer, EMPTY_MEDICATION_REPLY)

    def test_25_metadata_contains_no_user_or_model_text(self) -> None:
        message, answer = "布洛芬有什么私密问题？", "私密药品回答"
        client = MockModelClient(ModelReply(content=answer))
        result = MedicationInfoSkill(client).run(
            make_request(RouteType.MEDICATION_INFO, message)
        )
        encoded = json.dumps(result.metadata, ensure_ascii=False)
        self.assertNotIn(message, encoded)
        self.assertNotIn(answer, encoded)


class RiskTriageSkillTests(unittest.TestCase):
    def test_26_hospital_question_is_medium(self) -> None:
        result = RiskTriageSkill(MockModelClient(ModelReply(content="风险说明"))).run(
            make_request(RouteType.RISK_TRIAGE, "头疼三天了，需要去医院吗？")
        )
        self.assertEqual(result.risk_level, RiskLevel.MEDIUM)

    def test_27_worsening_patterns_are_high_and_advise_prompt_care(self) -> None:
        for message in ("症状越来越严重", "高烧一直不退", "已经无法正常进食"):
            with self.subTest(message=message):
                result = RiskTriageSkill(MockModelClient(ModelReply(content="风险说明"))).run(
                    make_request(RouteType.RISK_TRIAGE, message)
                )
                self.assertEqual(result.risk_level, RiskLevel.HIGH)
                self.assertIn("尽快线下就医", result.answer)

    def test_28_insufficient_information_is_unknown(self) -> None:
        self.assertEqual(determine_risk_level("头有一点不舒服"), RiskLevel.UNKNOWN)

    def test_29_deterministic_rules_never_return_emergency_or_low(self) -> None:
        for message in ("头疼", "需要去医院吗？", "症状越来越重"):
            with self.subTest(message=message):
                level = determine_risk_level(message)
                self.assertNotIn(level, {RiskLevel.EMERGENCY, RiskLevel.LOW})

    def test_30_calls_model_once_without_tools_and_uses_safe_prompt(self) -> None:
        client = MockModelClient(ModelReply(content="风险说明"))
        RiskTriageSkill(client).run(make_request(RouteType.RISK_TRIAGE, "需要去医院吗？"))
        self.assertEqual(len(client.requests), 1)
        self.assertIsNone(client.requests[0].tools)
        prompt = client.requests[0].messages[0]["content"]
        self.assertEqual(prompt, RISK_TRIAGE_SYSTEM_PROMPT)
        self.assertIn("不下诊断", prompt)
        self.assertIn("不宣布已经排除急症", prompt)

    def test_31_follow_up_questions_are_deterministic_and_at_most_four(self) -> None:
        request = make_request(RouteType.RISK_TRIAGE, "需要去医院吗？")
        first = RiskTriageSkill(MockModelClient(ModelReply(content="回答"))).run(request)
        second = RiskTriageSkill(MockModelClient(ModelReply(content="回答"))).run(request)
        self.assertEqual(first.follow_up_questions, second.follow_up_questions)
        self.assertLessEqual(len(first.follow_up_questions), 4)

    def test_32_empty_reply_still_returns_valid_level_specific_response(self) -> None:
        cases = (
            ("需要去医院吗？", RiskLevel.MEDIUM, EMPTY_TRIAGE_REPLY),
            ("症状越来越重", RiskLevel.HIGH, HIGH_EMPTY_TRIAGE_REPLY),
        )
        for message, level, answer in cases:
            with self.subTest(message=message):
                result = RiskTriageSkill(MockModelClient(ModelReply(content=""))).run(
                    make_request(RouteType.RISK_TRIAGE, message)
                )
                self.assertEqual(result.risk_level, level)
                self.assertEqual(result.answer, answer)

    def test_33_metadata_contains_no_user_or_model_text(self) -> None:
        message, answer = "私密风险问题，需要看医生吗？", "私密风险回答"
        result = RiskTriageSkill(MockModelClient(ModelReply(content=answer))).run(
            make_request(RouteType.RISK_TRIAGE, message)
        )
        encoded = json.dumps(result.metadata, ensure_ascii=False)
        self.assertNotIn(message, encoded)
        self.assertNotIn(answer, encoded)


class RouterStageSixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router = RuleBasedMedicalRouter()

    def test_34_hospital_question_routes_to_risk_triage(self) -> None:
        self.assertEqual(self.router.route("头疼三天了，需要去医院吗？").route, RouteType.RISK_TRIAGE)

    def test_35_worsening_symptom_routes_to_risk_triage(self) -> None:
        for message in ("症状越来越重怎么办？", "高烧一直不退", "已经无法正常进食"):
            with self.subTest(message=message):
                self.assertEqual(self.router.route(message).route, RouteType.RISK_TRIAGE)

    def test_36_medication_keeps_highest_business_priority(self) -> None:
        result = self.router.route("这个药吃了不舒服，需要去医院吗？")
        self.assertEqual(result.route, RouteType.MEDICATION_INFO)

    def test_37_risk_triage_has_priority_over_symptom_collection(self) -> None:
        result = self.router.route("我最近总是头疼，需要看医生吗？")
        self.assertEqual(result.route, RouteType.RISK_TRIAGE)

    def test_38_existing_routes_do_not_regress(self) -> None:
        cases = (
            ("什么是高血压？", RouteType.MEDICAL_QA),
            ("我最近总是头疼", RouteType.SYMPTOM_COLLECTION),
            ("请写一首诗", RouteType.NON_MEDICAL),
            ("帮我看看", RouteType.FALLBACK),
        )
        for message, route in cases:
            with self.subTest(message=message):
                self.assertEqual(self.router.route(message).route, route)


class RegistryAgentFlowTests(unittest.TestCase):
    def test_39_four_business_routes_use_their_registered_skills(self) -> None:
        cases = (
            ("什么是高血压？", RouteType.MEDICAL_QA, "medical_qa"),
            ("我最近总是头疼", RouteType.SYMPTOM_COLLECTION, "symptom_collection"),
            ("头疼三天了，需要去医院吗？", RouteType.RISK_TRIAGE, "risk_triage"),
            ("布洛芬有什么常见注意事项？", RouteType.MEDICATION_INFO, "medication_info"),
        )
        for index, (message, route, skill_name) in enumerate(cases):
            with self.subTest(route=route.value):
                agent, clients, _, _ = build_full_agent()
                result = agent.handle("u", f"s-{index}", message)
                self.assertIsInstance(result, AgentResponse)
                self.assertEqual(result.route, route)
                self.assertEqual(result.skill_name, skill_name)
                self.assertEqual(result.disclaimer, DEFAULT_MEDICAL_DISCLAIMER)
                self.assertEqual(len(clients[route].requests), 1)

    def test_40_vague_medication_and_dose_boundaries_skip_model_end_to_end(self) -> None:
        for message, expected in (
            ("这个药有什么副作用？", AMBIGUOUS_MEDICATION_REPLY),
            ("布洛芬我一天应该吃几片？", DOSE_BOUNDARY_REPLY),
        ):
            with self.subTest(message=message):
                agent, clients, _, _ = build_full_agent()
                result = agent.handle("u", "s", message)
                self.assertEqual(result.route, RouteType.MEDICATION_INFO)
                self.assertEqual(result.skill_name, "medication_info")
                self.assertEqual(result.answer, expected)
                self.assertEqual(len(clients[RouteType.MEDICATION_INFO].requests), 0)

    def test_41_second_turn_history_reaches_new_skill(self) -> None:
        agent, clients, _, _ = build_full_agent()
        agent.handle("u", "s", "我最近总是头疼")
        agent.handle("u", "s", "头疼需要看医生吗？")
        messages = clients[RouteType.RISK_TRIAGE].requests[0].messages
        self.assertIn("我最近总是头疼", [item["content"] for item in messages])
        self.assertEqual(messages[-1]["content"], "头疼需要看医生吗？")

    def test_42_different_sessions_remain_isolated_for_new_skills(self) -> None:
        agent, clients, _, _ = build_full_agent()
        agent.handle("u", "a", "我最近总是头疼")
        agent.handle("u", "b", "头疼需要看医生吗？")
        contents = [item["content"] for item in clients[RouteType.RISK_TRIAGE].requests[0].messages]
        self.assertNotIn("我最近总是头疼", contents)

    def test_43_emergency_safety_bypasses_registry_and_all_models(self) -> None:
        clients = {
            route: MockModelClient(ModelReply(content="不应调用"))
            for route in (
                RouteType.MEDICAL_QA,
                RouteType.SYMPTOM_COLLECTION,
                RouteType.RISK_TRIAGE,
                RouteType.MEDICATION_INFO,
            )
        }
        registry = CountingRegistry()
        registry.register(RouteType.MEDICAL_QA, MedicalQASkill(clients[RouteType.MEDICAL_QA]))
        registry.register(RouteType.SYMPTOM_COLLECTION, SymptomCollectionSkill(clients[RouteType.SYMPTOM_COLLECTION]))
        registry.register(RouteType.RISK_TRIAGE, RiskTriageSkill(clients[RouteType.RISK_TRIAGE]))
        registry.register(RouteType.MEDICATION_INFO, MedicationInfoSkill(clients[RouteType.MEDICATION_INFO]))
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            InMemorySessionStore(),
            skill_registry=registry,
        )
        calls_before = registry.get_calls
        result = agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(result.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertEqual(result.risk_level, RiskLevel.EMERGENCY)
        self.assertEqual(result.skill_name, "safety_precheck")
        self.assertEqual(registry.get_calls, calls_before)
        self.assertTrue(all(len(client.requests) == 0 for client in clients.values()))

    def test_44_non_medical_and_fallback_skip_registry_and_models(self) -> None:
        for message, route, answer in (
            ("请写一首诗", RouteType.NON_MEDICAL, NON_MEDICAL_FALLBACK),
            ("帮我看看", RouteType.FALLBACK, ROUTER_FALLBACK),
        ):
            with self.subTest(route=route.value):
                agent, clients, registry, _ = build_full_agent()
                result = agent.handle("u", "s", message)
                self.assertEqual(result.route, route)
                self.assertEqual(result.answer, answer)
                self.assertTrue(all(len(client.requests) == 0 for client in clients.values()))
                self.assertNotIn("skill_registry_lookup_completed", result.trace.events)

    def test_45_missing_skill_falls_back_and_skill_failure_can_recover(self) -> None:
        registry = SkillRegistry()
        registry.register(RouteType.MEDICAL_QA, MedicalQASkill(MockModelClient(ModelReply(content="回答"))))
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(), MedicalSafetyChecker(), InMemorySessionStore(), skill_registry=registry
        )
        missing = agent.handle("u", "missing", "我最近总是头疼")
        self.assertEqual(missing.answer, SYMPTOM_COLLECTION_FALLBACK)
        self.assertIsNone(missing.skill_name)
        self.assertTrue(missing.trace.fallback_triggered)

        flaky = FlakySkill()
        recovery_registry = SkillRegistry()
        recovery_registry.register(RouteType.MEDICAL_QA, flaky)
        recovery_agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            InMemorySessionStore(),
            skill_registry=recovery_registry,
        )
        first = recovery_agent.handle("u", "recover", "什么是高血压？")
        second = recovery_agent.handle("u", "recover", "什么是糖尿病？")
        self.assertEqual(first.answer, MODEL_ERROR_FALLBACK)
        self.assertEqual(first.trace.error_type, "RuntimeError")
        self.assertNotIn("private request body", json.dumps(first.trace.to_dict()))
        self.assertEqual(second.answer, "恢复后的回答")


if __name__ == "__main__":
    unittest.main()
