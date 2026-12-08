"""Tests for SupervisorPlanner strict-JSON contract."""

from __future__ import annotations

import json
import unittest

from agent.model_client import ModelReply, ToolCall
from agent.schemas import RouteType
from agent.supervisor.complexity_gate import ComplexityDecision
from agent.supervisor.contracts import (
    AgentName,
    FocusCode,
    SupervisorMode,
    SupervisorPlan,
)
from agent.supervisor.planner import SupervisorPlanner, _SUPERVISOR_PLANNER_SYSTEM_PROMPT


class _SequencedModelClient:
    def __init__(self, replies: list[ModelReply]) -> None:
        self.replies = list(replies)
        self.requests: list = []
        self._index = 0

    def chat(self, messages, tools=None):
        from copy import deepcopy
        self.requests.append({"messages": deepcopy(messages), "tools": deepcopy(tools)})
        idx = min(self._index, len(self.replies) - 1)
        self._index += 1
        return self.replies[idx]


def _decision() -> ComplexityDecision:
    return ComplexityDecision(
        is_complex=True,
        matched_rule="symptom+risk+research",
        required_agents=(AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH, AgentName.HEALTH_CONSULTATION),
    )


def _two_agent_decision() -> ComplexityDecision:
    return ComplexityDecision(
        is_complex=True,
        matched_rule="single_domain",
        required_agents=(AgentName.MEDICAL_RESEARCH, AgentName.HEALTH_CONSULTATION),
        required_routes=(RouteType.CLINICAL_GUIDELINE, RouteType.LIFESTYLE_ADVICE),
    )


def _valid_payload() -> dict:
    return {
        "mode": "multi",
        "primary_route": RouteType.RISK_TRIAGE.value,
        "subtasks": [
            {
                "task_id": "t1",
                "agent": AgentName.SYMPTOM_RISK.value,
                "route": RouteType.RISK_TRIAGE.value,
                "focus_code": FocusCode.RISK_TRIAGE.value,
                "evidence_required": True,
            },
            {
                "task_id": "t2",
                "agent": AgentName.MEDICAL_RESEARCH.value,
                "route": RouteType.CLINICAL_GUIDELINE.value,
                "focus_code": FocusCode.EVIDENCE_SUMMARY.value,
                "evidence_required": True,
            },
            {
                "task_id": "t3",
                "agent": AgentName.HEALTH_CONSULTATION.value,
                "route": RouteType.MEDICAL_QA.value,
                "focus_code": FocusCode.HEALTH_QA.value,
                "evidence_required": False,
            },
        ],
    }


class SupervisorPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.decision = _decision()

    def _plan(self, replies: list[ModelReply]) -> SupervisorPlan | None:
        client = _SequencedModelClient(replies)
        planner = SupervisorPlanner(client)
        return planner.plan("我最近胸闷得厉害需要去医院吗？", self.decision)

    def test_01_happy_path_returns_plan(self) -> None:
        plan = self._plan([ModelReply(content=json.dumps(_valid_payload(), ensure_ascii=False))])
        self.assertIsNotNone(plan)
        self.assertEqual(plan.mode, SupervisorMode.MULTI)
        self.assertEqual(plan.primary_route, RouteType.RISK_TRIAGE)
        self.assertEqual(len(plan.subtasks), 3)
        self.assertEqual(plan.subtasks[0].agent, AgentName.SYMPTOM_RISK)

    def test_02_markdown_fenced_json_parses(self) -> None:
        text = "```json\n" + json.dumps(_valid_payload(), ensure_ascii=False) + "\n```"
        plan = self._plan([ModelReply(content=text)])
        self.assertIsNotNone(plan)

    def test_03_wrong_mode_returns_none(self) -> None:
        payload = _valid_payload()
        payload["mode"] = "single"
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_04_missing_top_level_field_returns_none(self) -> None:
        payload = _valid_payload()
        payload.pop("primary_route")
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_05_extra_top_level_field_returns_none(self) -> None:
        payload = _valid_payload()
        payload["extra"] = 1
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_06_subtasks_length_zero_returns_none(self) -> None:
        payload = _valid_payload()
        payload["subtasks"] = []
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_07_subtasks_length_four_returns_none(self) -> None:
        payload = _valid_payload()
        payload["subtasks"].append({
            "task_id": "t4",
            "agent": AgentName.HEALTH_CONSULTATION.value,
            "route": RouteType.MEDICATION_INFO.value,
            "focus_code": FocusCode.MEDICATION_CONTEXT.value,
            "evidence_required": False,
        })
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_08_duplicate_agent_returns_none(self) -> None:
        payload = _valid_payload()
        payload["subtasks"][1]["agent"] = AgentName.SYMPTOM_RISK.value
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_09_duplicate_task_id_returns_none(self) -> None:
        payload = _valid_payload()
        payload["subtasks"][1]["task_id"] = "t1"
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_10_route_not_in_agent_allowlist_returns_none(self) -> None:
        payload = _valid_payload()
        payload["subtasks"][0]["route"] = RouteType.MEDICAL_QA.value
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_11_unknown_enum_returns_none(self) -> None:
        payload = _valid_payload()
        payload["subtasks"][0]["focus_code"] = "totally_made_up"
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_12_non_bool_evidence_required_returns_none(self) -> None:
        payload = _valid_payload()
        payload["subtasks"][0]["evidence_required"] = "true"
        self.assertIsNone(self._plan([ModelReply(content=json.dumps(payload, ensure_ascii=False))]))

    def test_13_non_object_payload_returns_none(self) -> None:
        self.assertIsNone(self._plan([ModelReply(content=json.dumps([1, 2, 3]))]))

    def test_14_malformed_json_returns_none(self) -> None:
        self.assertIsNone(self._plan([ModelReply(content="not json at all")]))

    def test_15_empty_model_content_returns_none(self) -> None:
        self.assertIsNone(self._plan([ModelReply(content="")]))

    def test_16_planner_does_not_raise_on_model_error(self) -> None:
        class _Boom:
            def chat(self, messages, tools=None):
                raise RuntimeError("model is down")

        planner = SupervisorPlanner(_Boom())
        self.assertIsNone(planner.plan("我最近胸闷得厉害需要去医院吗？", self.decision))

    def test_17_simple_decision_skips_model_call(self) -> None:
        decision = ComplexityDecision(is_complex=False, matched_rule="single_domain")
        client = _SequencedModelClient([ModelReply(content="should not be called")])
        planner = SupervisorPlanner(client)
        self.assertIsNone(planner.plan("什么是高血压？", decision))
        self.assertEqual(client.requests, [])

    def test_18_planner_does_not_store_user_or_payload(self) -> None:
        plan = self._plan([ModelReply(content=json.dumps(_valid_payload(), ensure_ascii=False))])
        self.assertIsNotNone(plan)
        flat = str(plan.__dict__)
        self.assertNotIn("我最近", flat)
        self.assertNotIn("risk_triage_required", flat)

    def test_19_tool_calls_in_reply_are_ignored(self) -> None:
        reply = ModelReply(
            content=json.dumps(_valid_payload(), ensure_ascii=False),
            tool_calls=[ToolCall("c1", "no_tool", {})],
        )
        plan = self._plan([reply])
        self.assertIsNotNone(plan)

    def test_20_risk_required_plan_without_symptom_risk_is_rejected(self) -> None:
        decision = ComplexityDecision(
            is_complex=True,
            matched_rule="symptom+risk+research",
            required_agents=(AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH),
            required_routes=(RouteType.RISK_TRIAGE, RouteType.CLINICAL_GUIDELINE),
            risk_required=True,
        )
        payload = {
            "mode": "multi",
            "primary_route": RouteType.CLINICAL_GUIDELINE.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.CLINICAL_GUIDELINE.value,
                    "focus_code": FocusCode.EVIDENCE_SUMMARY.value,
                    "evidence_required": True,
                },
            ],
        }
        client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        planner = SupervisorPlanner(client)
        self.assertIsNone(planner.plan("我最近胸闷得厉害需要去医院指南建议怎么处理？", decision))

    def test_21_risk_required_plan_without_risk_triage_route_is_rejected(self) -> None:
        decision = ComplexityDecision(
            is_complex=True,
            matched_rule="symptom+risk",
            required_agents=(AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH),
            required_routes=(RouteType.RISK_TRIAGE, RouteType.CLINICAL_GUIDELINE),
            risk_required=True,
        )
        payload = {
            "mode": "multi",
            "primary_route": RouteType.CLINICAL_GUIDELINE.value,
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": AgentName.SYMPTOM_RISK.value,
                    "route": RouteType.SYMPTOM_COLLECTION.value,
                    "focus_code": FocusCode.SYMPTOM_ORGANISATION.value,
                    "evidence_required": False,
                },
                {
                    "task_id": "t2",
                    "agent": AgentName.MEDICAL_RESEARCH.value,
                    "route": RouteType.CLINICAL_GUIDELINE.value,
                    "focus_code": FocusCode.EVIDENCE_SUMMARY.value,
                    "evidence_required": True,
                },
            ],
        }
        client = _SequencedModelClient([ModelReply(content=json.dumps(payload, ensure_ascii=False))])
        planner = SupervisorPlanner(client)
        self.assertIsNone(planner.plan("我最近胸闷得厉害需要去医院指南建议怎么处理？", decision))

    def test_22_risk_required_plan_forces_primary_route_to_risk_triage(self) -> None:
        decision = ComplexityDecision(
            is_complex=True,
            matched_rule="symptom+risk+research",
            required_agents=(AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH),
            required_routes=(RouteType.RISK_TRIAGE, RouteType.CLINICAL_GUIDELINE),
            risk_required=True,
        )
        plan = self._plan([ModelReply(content=json.dumps(_valid_payload(), ensure_ascii=False))])
        self.assertIsNotNone(plan)
        self.assertEqual(plan.primary_route, RouteType.RISK_TRIAGE)

    def test_23_prompt_lists_all_real_enum_values(self) -> None:
        prompt = _SUPERVISOR_PLANNER_SYSTEM_PROMPT
        for route in RouteType:
            if route in {RouteType.NON_MEDICAL, RouteType.FALLBACK}:
                continue
            self.assertIn(route.value, prompt)
        for agent in AgentName:
            self.assertIn(agent.value, prompt)
        for focus in FocusCode:
            self.assertIn(focus.value, prompt)
        self.assertIn("只能输出枚举的实际 value", prompt)
        self.assertIn("RouteType.Clinical", prompt)
        self.assertNotIn("non_medical", prompt)
        self.assertNotIn("fallback", prompt)

    def test_24_python_style_enum_names_are_rejected(self) -> None:
        payload = {
            "mode": "multi",
            "primary_route": "RouteType.Clinical",
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": "Agent.Clinical",
                    "route": "RouteType.Clinical",
                    "focus_code": "FocusCode.Hyper",
                    "evidence_required": True,
                },
            ],
        }
        self.assertIsNone(SupervisorPlanner._validate_plan(payload, self.decision))

    def test_25_schema_invalid_output_uses_deterministic_fallback(self) -> None:
        payload = {
            "mode": "multi",
            "primary_route": "RouteType.Clinical",
            "subtasks": [
                {
                    "task_id": "t1",
                    "agent": "Agent.Clinical",
                    "route": "RouteType.Clinical",
                    "focus_code": "FocusCode.Hyper",
                    "evidence_required": True,
                },
            ],
        }
        client = _SequencedModelClient([
            ModelReply(content=json.dumps(payload, ensure_ascii=False))
        ])
        plan = SupervisorPlanner(client).plan(
            "高血压患者血压管理的临床指南推荐是什么？日常饮食需要注意什么？",
            _two_agent_decision(),
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.mode, SupervisorMode.MULTI)
        self.assertEqual(plan.source, "deterministic_fallback")
        self.assertEqual(plan.primary_route, RouteType.CLINICAL_GUIDELINE)
        agents = {task.agent for task in plan.subtasks}
        routes = {task.route for task in plan.subtasks}
        self.assertEqual(
            agents, {AgentName.MEDICAL_RESEARCH, AgentName.HEALTH_CONSULTATION}
        )
        self.assertEqual(
            routes, {RouteType.CLINICAL_GUIDELINE, RouteType.LIFESTYLE_ADVICE}
        )
        for task in plan.subtasks:
            self.assertIsInstance(task.focus_code, FocusCode)
            self.assertIsInstance(task.agent, AgentName)
            self.assertIsInstance(task.route, RouteType)
        by_agent = {task.agent: task for task in plan.subtasks}
        self.assertTrue(by_agent[AgentName.MEDICAL_RESEARCH].evidence_required)
        self.assertTrue(by_agent[AgentName.HEALTH_CONSULTATION].evidence_required)

    def test_26_markdown_fenced_real_values_parse_from_model(self) -> None:
        text = "```json\n" + json.dumps(_valid_payload(), ensure_ascii=False) + "\n```"
        plan = self._plan([ModelReply(content=text)])
        self.assertIsNotNone(plan)
        self.assertEqual(plan.source, "llm")

    def test_27_model_error_uses_deterministic_fallback_when_coverable(self) -> None:
        class _Boom:
            def chat(self, messages, tools=None):
                raise RuntimeError("model is down")

        plan = SupervisorPlanner(_Boom()).plan("问题", _two_agent_decision())
        self.assertIsNotNone(plan)
        self.assertEqual(plan.source, "deterministic_fallback")

    def test_28_deterministic_fallback_returns_none_for_uncoverable_shape(self) -> None:
        decision = ComplexityDecision(
            is_complex=True,
            matched_rule="symptom+risk+research",
            required_agents=(AgentName.SYMPTOM_RISK, AgentName.MEDICAL_RESEARCH),
            required_routes=(
                RouteType.SYMPTOM_COLLECTION,
                RouteType.RISK_TRIAGE,
                RouteType.CLINICAL_GUIDELINE,
            ),
        )

        class _Boom:
            def chat(self, messages, tools=None):
                raise RuntimeError("model is down")

        self.assertIsNone(SupervisorPlanner(_Boom()).plan("问题", decision))


if __name__ == "__main__":
    unittest.main()
