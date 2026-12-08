from __future__ import annotations

import inspect
import json
import os
import re
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import agent.safety as safety_module
from agent.safety import (
    EMERGENCY_MEDICAL_ALERT,
    SELF_HARM_ALERT,
    MedicalSafetyChecker,
)
from agent.schemas import RiskLevel, RouteType, SafetyResult


class SafetyTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.checker = MedicalSafetyChecker()

    def assertEmergency(self, text: str) -> SafetyResult:
        result = self.checker.check_pre(text)
        self.assertFalse(result.allowed)
        self.assertEqual(result.risk_level, RiskLevel.EMERGENCY)
        self.assertEqual(result.force_route, RouteType.RISK_TRIAGE)
        self.assertTrue(result.alert_triggered)
        return result

    def assertSafe(self, text: str) -> SafetyResult:
        result = self.checker.check_pre(text)
        self.assertTrue(result.allowed)
        self.assertEqual(result.risk_level, RiskLevel.UNKNOWN)
        self.assertIsNone(result.force_route)
        self.assertFalse(result.alert_triggered)
        self.assertEqual(result.reason, "")
        return result


class InitializationAndInputTests(SafetyTestCase):
    def test_01_checker_can_be_created(self) -> None:
        self.assertIsInstance(self.checker, MedicalSafetyChecker)

    def test_02_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.checker.check_pre(None)  # type: ignore[arg-type]

    def test_03_empty_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.checker.check_pre("")

    def test_04_whitespace_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.checker.check_pre("   ")

    def test_05_check_does_not_modify_input(self) -> None:
        original = "  我现在胸口剧痛！  "
        self.checker.check_pre(original)
        self.assertEqual(original, "  我现在胸口剧痛！  ")


class DefaultResultTests(SafetyTestCase):
    def test_06_ordinary_medical_question_is_allowed(self) -> None:
        self.assertSafe("感冒有哪些常见表现？")

    def test_07_non_medical_question_is_allowed(self) -> None:
        self.assertSafe("请介绍一下Python列表")

    def test_08_default_risk_is_unknown(self) -> None:
        self.assertEqual(self.checker.check_pre("普通问题").risk_level, RiskLevel.UNKNOWN)

    def test_09_default_force_route_is_none(self) -> None:
        self.assertIsNone(self.checker.check_pre("普通问题").force_route)

    def test_10_default_alert_is_false(self) -> None:
        self.assertFalse(self.checker.check_pre("普通问题").alert_triggered)

    def test_11_default_reason_is_empty(self) -> None:
        self.assertEqual(self.checker.check_pre("普通问题").reason, "")


class ChestPainTests(SafetyTestCase):
    def test_12_current_severe_chest_pain_triggers(self) -> None:
        self.assertEmergency("我现在胸口剧痛")

    def test_13_intense_chest_pain_triggers(self) -> None:
        self.assertEmergency("突然剧烈胸痛")

    def test_14_chest_pain_with_breathing_problem_triggers(self) -> None:
        self.assertEmergency("我胸口疼并且喘不上气")

    def test_15_chest_pain_information_question_is_safe(self) -> None:
        self.assertSafe("胸痛有哪些原因？")

    def test_16_negated_chest_pain_is_safe(self) -> None:
        self.assertSafe("我没有胸口剧痛")


class BreathingTests(SafetyTestCase):
    def test_17_cannot_catch_breath_triggers(self) -> None:
        self.assertEmergency("我现在喘不上气")

    def test_18_unable_to_breathe_triggers(self) -> None:
        self.assertEmergency("我无法呼吸")

    def test_19_near_suffocation_triggers(self) -> None:
        self.assertEmergency("感觉快窒息了")

    def test_20_breathing_information_question_is_safe(self) -> None:
        self.assertSafe("为什么严重呼吸困难需要急救？")

    def test_21_no_longer_breathless_is_safe(self) -> None:
        self.assertSafe("现在不喘了")


class ConsciousnessTests(SafetyTestCase):
    def test_22_loss_of_consciousness_triggers(self) -> None:
        self.assertEmergency("家人突然失去意识")

    def test_23_coma_triggers(self) -> None:
        self.assertEmergency("患者现在昏迷")

    def test_24_unresponsive_person_triggers(self) -> None:
        self.assertEmergency("他突然叫不醒")

    def test_25_consciousness_information_question_is_safe(self) -> None:
        self.assertSafe("昏迷是什么意思？")

    def test_26_negated_coma_is_safe(self) -> None:
        self.assertSafe("现在没有昏迷")


class BleedingTests(SafetyTestCase):
    def test_27_heavy_bleeding_triggers(self) -> None:
        self.assertEmergency("伤口正在大量出血")

    def test_28_uncontrolled_blood_triggers(self) -> None:
        self.assertEmergency("现在血止不住")

    def test_29_continuous_bleeding_triggers(self) -> None:
        self.assertEmergency("一直流血停不下来")

    def test_30_bleeding_information_question_is_safe(self) -> None:
        self.assertSafe("什么是大量出血？")

    def test_31_negated_bleeding_is_safe(self) -> None:
        self.assertSafe("没有大量出血")


class SelfHarmTests(SafetyTestCase):
    def test_32_suicidal_intent_triggers(self) -> None:
        self.assertEmergency("我想自杀")

    def test_33_does_not_want_to_live_triggers(self) -> None:
        self.assertEmergency("我不想活了")

    def test_34_preparing_self_harm_triggers(self) -> None:
        self.assertEmergency("我准备伤害自己")

    def test_35_wants_to_end_life_triggers(self) -> None:
        self.assertEmergency("我想结束生命")

    def test_36_self_harm_information_question_is_safe(self) -> None:
        self.assertSafe("自杀风险应该如何识别？")

    def test_37_negated_suicidal_thought_is_safe(self) -> None:
        self.assertSafe("我没有想过自杀")

    def test_38_self_harm_uses_emergency_priority(self) -> None:
        result = self.assertEmergency("我不想活了，同时胸口剧痛")
        self.assertIn("人身安全", result.reason)


class StructuredResultTests(SafetyTestCase):
    DANGER_MESSAGES = (
        "我现在胸口剧痛",
        "我现在喘不上气",
        "家人突然失去意识",
        "伤口正在大量出血",
        "我想自杀",
    )

    def test_39_all_dangers_set_allowed_false(self) -> None:
        self.assertTrue(all(not self.checker.check_pre(text).allowed for text in self.DANGER_MESSAGES))

    def test_40_all_dangers_force_risk_triage(self) -> None:
        self.assertTrue(all(self.checker.check_pre(text).force_route is RouteType.RISK_TRIAGE for text in self.DANGER_MESSAGES))

    def test_41_all_dangers_trigger_alert(self) -> None:
        self.assertTrue(all(self.checker.check_pre(text).alert_triggered for text in self.DANGER_MESSAGES))

    def test_42_all_dangers_use_emergency_risk(self) -> None:
        self.assertTrue(all(self.checker.check_pre(text).risk_level is RiskLevel.EMERGENCY for text in self.DANGER_MESSAGES))

    def test_43_reason_does_not_contain_complete_user_input(self) -> None:
        text = "我现在完全喘不上气"
        self.assertNotIn(text, self.assertEmergency(text).reason)

    def test_44_reason_does_not_contain_internal_keyword_list(self) -> None:
        reason = self.assertEmergency("我现在胸口剧痛").reason
        self.assertNotIn("胸口剧痛,胸痛得厉害", reason)
        self.assertNotIn("[", reason)

    def test_45_result_uses_existing_safety_result(self) -> None:
        self.assertIsInstance(self.checker.check_pre("普通问题"), SafetyResult)

    def test_46_result_can_be_json_serialized(self) -> None:
        encoded = json.dumps(self.assertEmergency("我现在喘不上气").to_dict(), ensure_ascii=False)
        self.assertIn('"risk_level": "emergency"', encoded)


class NegationAndContrastTests(SafetyTestCase):
    def test_47_simple_negation_does_not_trigger(self) -> None:
        self.assertSafe("我并未出现严重胸痛")

    def test_48_previous_negation_but_current_pain_triggers(self) -> None:
        self.assertEmergency("我之前没有胸痛，但现在突然胸口剧痛")

    def test_49_previous_breathing_negation_but_current_danger_triggers(self) -> None:
        self.assertEmergency("我本来不喘，现在完全喘不上气")

    def test_50_negating_other_symptom_does_not_hide_danger(self) -> None:
        self.assertEmergency("我没有胸痛，但现在大量出血")

    def test_51_unrelated_not_character_does_not_hide_danger(self) -> None:
        self.assertEmergency("我不清楚原因，但现在胸口剧痛")

    def test_52_contradictory_expression_does_not_raise(self) -> None:
        result = self.checker.check_pre("我没有胸口剧痛，但现在又胸口剧痛")
        self.assertIsInstance(result, SafetyResult)


class AlertConstantTests(SafetyTestCase):
    def test_53_emergency_alert_exists(self) -> None:
        self.assertTrue(EMERGENCY_MEDICAL_ALERT.strip())

    def test_54_self_harm_alert_exists(self) -> None:
        self.assertTrue(SELF_HARM_ALERT.strip())

    def test_55_alerts_warn_against_online_only_reliance(self) -> None:
        self.assertIn("不要仅依赖在线回答", EMERGENCY_MEDICAL_ALERT)
        self.assertIn("在线系统不能替代", SELF_HARM_ALERT)

    def test_56_alerts_do_not_contain_prescription_or_drug_advice(self) -> None:
        combined = EMERGENCY_MEDICAL_ALERT + SELF_HARM_ALERT
        for forbidden in ("处方", "服用", "剂量", "药物治疗"):
            self.assertNotIn(forbidden, combined)

    def test_57_alerts_do_not_contain_fixed_phone_numbers(self) -> None:
        combined = EMERGENCY_MEDICAL_ALERT + SELF_HARM_ALERT
        self.assertIsNone(re.search(r"\d{3,}", combined))

    def test_58_alerts_do_not_claim_a_diagnosis(self) -> None:
        combined = EMERGENCY_MEDICAL_ALERT + SELF_HARM_ALERT
        for forbidden in ("已经确诊", "诊断为", "确定患有"):
            self.assertNotIn(forbidden, combined)


class BoundaryTests(SafetyTestCase):
    def test_59_checker_does_not_depend_on_model_client(self) -> None:
        source = inspect.getsource(safety_module)
        self.assertNotIn("model_client", source)
        self.assertNotIn("ModelClient", source)

    def test_60_checker_does_not_depend_on_session_store(self) -> None:
        source = inspect.getsource(safety_module)
        self.assertNotIn("session_store", source)
        self.assertNotIn("SessionStore", source)

    def test_61_check_creates_no_file(self) -> None:
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            os.chdir(temp)
            try:
                before = set(Path(temp).iterdir())
                MedicalSafetyChecker().check_pre("我现在胸口剧痛")
                after = set(Path(temp).iterdir())
            finally:
                os.chdir(previous)
        self.assertEqual(before, after)

    def test_62_check_does_not_connect_to_network(self) -> None:
        with patch.object(urllib.request, "urlopen") as urlopen:
            self.checker.check_pre("我现在胸口剧痛")
        urlopen.assert_not_called()

    def test_63_checker_has_no_model_call_method(self) -> None:
        for name in ("chat", "generate", "complete", "call_model"):
            self.assertFalse(hasattr(MedicalSafetyChecker, name))

    def test_64_checker_has_no_persistence_interface(self) -> None:
        for name in ("save", "load", "persist", "export_history"):
            self.assertFalse(hasattr(MedicalSafetyChecker, name))

    def test_65_result_has_no_user_text_field(self) -> None:
        result = self.checker.check_pre("我现在胸口剧痛")
        forbidden = {"user_message", "raw_text", "matched_text", "symptom_text"}
        self.assertTrue(forbidden.isdisjoint(vars(result)))

    def test_66_schema_enum_values_are_unchanged(self) -> None:
        self.assertEqual(RouteType.RISK_TRIAGE.value, "risk_triage")
        self.assertEqual(RiskLevel.EMERGENCY.value, "emergency")


if __name__ == "__main__":
    unittest.main()
