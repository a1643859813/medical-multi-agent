"""Single-call JSON planner for the supervisor.

The planner is the only supervisor component that ever talks to the
model. The contract is intentionally tight so any deviation degrades
into ``None`` and the orchestrator falls back to the existing single-
Agent path:

* The model is told to return a single JSON object whose schema is
  documented below.
* ``SupervisorPlanner.plan`` never raises; any exception, malformed
  JSON, schema violation, or model error is converted to a ``None``
  return.
* The planner does not store the user message, the raw model content,
  or the parsed JSON anywhere; only the validated ``SupervisorPlan`` is
  returned.

JSON schema (must match exactly; ``additionalProperties = false``
enforced manually):

.. code-block:: json

    {
      "mode": "multi",
      "primary_route": "<RouteType.value>",
      "subtasks": [
        {
          "task_id": "t1",
          "agent": "<AgentName.value>",
          "route": "<RouteType.value>",
          "focus_code": "<FocusCode.value>",
          "evidence_required": true
        }
      ]
    }

Constraints enforced:

* ``mode == "multi"``.
* ``primary_route`` is a valid ``RouteType.value`` AND in the
  orchestrator's registry-handled set.
* ``subtasks`` is a non-empty list of length 1..3.
* Each entry has exactly the five fields above; types match.
* ``task_id`` is a non-empty unique string.
* ``agent`` is a valid ``AgentName.value``; the agent appears at most
  once.
* ``route`` is a valid ``RouteType.value`` AND ``route in
  ALLOWED_ROUTES[agent]``.
* ``focus_code`` is a valid ``FocusCode.value``.
* ``evidence_required`` is a boolean.

If any rule fails, ``plan`` returns ``None``.
"""

from __future__ import annotations

import json
from typing import Any

from ..model_client import ModelClient, ModelClientError
from ..schemas import RouteType
from .complexity_gate import ComplexityDecision
from .contracts import (
    ALLOWED_ROUTES,
    AgentName,
    FocusCode,
    SubTask,
    SupervisorMode,
    SupervisorPlan,
)


_PLANNER_ROUTE_VALUES = ", ".join(
    route.value
    for route in RouteType
    if route not in {RouteType.NON_MEDICAL, RouteType.FALLBACK}
)
_AGENT_VALUES = ", ".join(agent.value for agent in AgentName)
_FOCUS_VALUES = ", ".join(focus.value for focus in FocusCode)
_AGENT_ROUTE_MAP = "; ".join(
    f"{agent.value}: {', '.join(sorted(route.value for route in ALLOWED_ROUTES[agent]))}"
    for agent in AgentName
)

_SUPERVISOR_PLANNER_SYSTEM_PROMPT = (
    "你是医疗 Agent 的任务规划器。你的唯一职责是把一个用户问题拆成最多3个子任务，"
    "并以严格 JSON 返回。\n"
    "规则：\n"
    "1) mode 必须是字符串 \"multi\"。\n"
    f"2) primary_route 必须严格是以下字符串之一：{_PLANNER_ROUTE_VALUES}。\n"
    "3) subtasks 长度 1..3。\n"
    "4) 每个子任务必须包含且只包含以下五个字段："
    "task_id (非空字符串), agent, route, focus_code, evidence_required (布尔)。\n"
    f"5) agent 必须严格是以下字符串之一：{_AGENT_VALUES}；每个 agent 只能出现一次。\n"
    f"6) route 必须严格是以下字符串之一：{_PLANNER_ROUTE_VALUES}；"
    f"且必须属于该 agent 允许的 route 集合：{_AGENT_ROUTE_MAP}。\n"
    f"7) focus_code 必须严格是以下字符串之一：{_FOCUS_VALUES}。\n"
    "8) 只能输出枚举的实际 value 字符串，例如 clinical_guideline、medical_research、evidence_summary；"
    "禁止输出 RouteType.Clinical、Agent.Clinical、FocusCode.Hyper 这类 Python 类名或成员表达式。\n"
    "9) 不得输出 Markdown 代码块、解释、推理或任何额外文字。\n"
    "10) 你不做医学结论，不开处方，不做诊断。\n"
    "合法示例（仅示意格式，实际子任务必须匹配用户问题）：\n"
    '{"mode":"multi","primary_route":"clinical_guideline","subtasks":['
    '{"task_id":"t1","agent":"medical_research","route":"clinical_guideline",'
    '"focus_code":"evidence_summary","evidence_required":true},'
    '{"task_id":"t2","agent":"health_consultation","route":"lifestyle_advice",'
    '"focus_code":"lifestyle_context","evidence_required":true}]}'
)

_ROUTE_FOCUS_CODES: dict[RouteType, FocusCode] = {
    RouteType.MEDICAL_QA: FocusCode.HEALTH_QA,
    RouteType.SYMPTOM_COLLECTION: FocusCode.SYMPTOM_ORGANISATION,
    RouteType.RISK_TRIAGE: FocusCode.RISK_TRIAGE,
    RouteType.MEDICATION_INFO: FocusCode.MEDICATION_CONTEXT,
    RouteType.CLINICAL_GUIDELINE: FocusCode.EVIDENCE_SUMMARY,
    RouteType.LIFESTYLE_ADVICE: FocusCode.LIFESTYLE_CONTEXT,
    RouteType.ICD10_LOOKUP: FocusCode.CANDIDATE_QUERY,
}
_EVIDENCE_REQUIRED_ROUTES = frozenset({
    RouteType.CLINICAL_GUIDELINE,
    RouteType.LIFESTYLE_ADVICE,
    RouteType.ICD10_LOOKUP,
})
_PLAN_ERROR_SCHEMA = "schema"
_PLAN_ERROR_COVERAGE = "coverage"
_PLAN_ERROR_RISK = "risk_coverage"


class SupervisorPlanner:
    """JSON-only planner; never raises."""

    def __init__(self, model_client: ModelClient) -> None:
        if model_client is None:
            raise ValueError("model_client must not be None")
        self.model_client = model_client

    def plan(
        self,
        user_message: str,
        gate_decision: ComplexityDecision,
    ) -> SupervisorPlan | None:
        if not isinstance(user_message, str) or not user_message.strip():
            return None
        if not isinstance(gate_decision, ComplexityDecision):
            return None
        if not gate_decision.is_complex:
            return None
        try:
            reply = self.model_client.chat([
                {"role": "system", "content": _SUPERVISOR_PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ])
        except ModelClientError:
            return self._deterministic_plan(gate_decision)
        except Exception:
            return self._deterministic_plan(gate_decision)
        text = self._extract_text(reply)
        if text is None:
            return self._deterministic_plan(gate_decision)
        candidate = self._extract_json_object(text)
        try:
            payload = json.loads(candidate)
        except (TypeError, ValueError):
            return self._deterministic_plan(gate_decision)
        if not isinstance(payload, dict):
            return self._deterministic_plan(gate_decision)
        plan, error_kind = self._validate_plan_detailed(payload, gate_decision)
        if plan is not None:
            return plan
        if error_kind in (_PLAN_ERROR_SCHEMA, _PLAN_ERROR_COVERAGE):
            # A schema-invalid or (non-risk) coverage-incomplete plan is safely
            # repaired from the deterministic gate decision when possible.
            return self._deterministic_plan(gate_decision)
        return None

    @staticmethod
    def _extract_text(reply: Any) -> str | None:
        if reply is None:
            return None
        content = getattr(reply, "content", None)
        if not isinstance(content, str):
            return None
        text = content.strip()
        if not text:
            return None
        return SupervisorPlanner._strip_fence(text)

    @staticmethod
    def _strip_fence(text: str) -> str:
        if text.startswith("```"):
            stripped = text[3:].lstrip()
            if stripped.startswith(("json", "JSON")):
                stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
            if stripped.endswith("```"):
                stripped = stripped[: -3]
            return stripped.strip()
        return text

    @staticmethod
    def _extract_json_object(text: str) -> str:
        """Return the first balanced {...} object found in text.

        Tolerates leading/trailing prose around an otherwise valid JSON object
        (Stage 14 planner reliability). Never invents braces; if no balanced
        object is found the original text is returned so json.loads fails
        cleanly and the deterministic fallback applies.
        """

        if not text:
            return text
        if text.startswith("{") and text.endswith("}"):
            return text
        start = text.find("{")
        if start < 0:
            return text
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            ch = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == chr(92):
                    escaped = True
                elif ch == chr(34):
                    in_string = False
                continue
            if ch == chr(34):
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        return text

    @staticmethod
    def _coerce_bool(value: Any) -> bool | None:
        if isinstance(value, bool):
            return value
        return None

    @classmethod
    def _validate_plan(
        cls,
        payload: dict[str, Any],
        gate_decision: ComplexityDecision,
    ) -> SupervisorPlan | None:
        plan, _ = cls._validate_plan_detailed(payload, gate_decision)
        return plan

    @classmethod
    def _validate_plan_detailed(
        cls,
        payload: dict[str, Any],
        gate_decision: ComplexityDecision,
    ) -> tuple[SupervisorPlan | None, str | None]:
        """Validate a model plan and classify any failure.

        ``schema`` failures are safe to repair with the deterministic
        gate-derived fallback: the model stayed inside the JSON shape but
        invented enum names or used invalid types. ``coverage`` failures
        mean the model produced a schema-valid plan that omitted a required
        Agent; they are also repaired from the gate (Stage 14). ``risk``
        failures (a plan missing the mandatory RISK_TRIAGE path) are never
        repaired here and keep the strict single-agent fallback.
        """

        allowed_top = {"mode", "primary_route", "subtasks"}
        if set(payload.keys()) != allowed_top:
            return None, _PLAN_ERROR_SCHEMA
        mode = payload.get("mode")
        if mode != SupervisorMode.MULTI.value:
            return None, _PLAN_ERROR_SCHEMA
        primary_route = payload.get("primary_route")
        if not isinstance(primary_route, str):
            return None, _PLAN_ERROR_SCHEMA
        try:
            primary_route_type = RouteType(primary_route)
        except (ValueError, TypeError):
            return None, _PLAN_ERROR_SCHEMA
        if primary_route_type not in _REGISTRY_HANDLED_ROUTES:
            return None, _PLAN_ERROR_SCHEMA
        if gate_decision.risk_required and primary_route_type != RouteType.RISK_TRIAGE:
            primary_route_type = RouteType.RISK_TRIAGE
        subtasks_payload = payload.get("subtasks")
        if not isinstance(subtasks_payload, list) or not subtasks_payload:
            return None, _PLAN_ERROR_SCHEMA
        if len(subtasks_payload) > 3:
            return None, _PLAN_ERROR_SCHEMA
        seen_task_ids: set[str] = set()
        seen_agents: set[AgentName] = set()
        subtasks: list[SubTask] = []
        allowed_keys = {"task_id", "agent", "route", "focus_code", "evidence_required"}
        for item in subtasks_payload:
            if not isinstance(item, dict):
                return None, _PLAN_ERROR_SCHEMA
            if set(item.keys()) != allowed_keys:
                return None, _PLAN_ERROR_SCHEMA
            task_id = item.get("task_id")
            if not isinstance(task_id, str) or not task_id.strip() or task_id in seen_task_ids:
                return None, _PLAN_ERROR_SCHEMA
            seen_task_ids.add(task_id)
            agent_value = item.get("agent")
            try:
                agent = AgentName(agent_value)
            except (ValueError, TypeError):
                return None, _PLAN_ERROR_SCHEMA
            if agent in seen_agents:
                return None, _PLAN_ERROR_SCHEMA
            seen_agents.add(agent)
            route_value = item.get("route")
            if not isinstance(route_value, str):
                return None, _PLAN_ERROR_SCHEMA
            try:
                route = RouteType(route_value)
            except (ValueError, TypeError):
                return None, _PLAN_ERROR_SCHEMA
            if route not in ALLOWED_ROUTES[agent]:
                return None, _PLAN_ERROR_SCHEMA
            focus_value = item.get("focus_code")
            try:
                focus_code = FocusCode(focus_value)
            except (ValueError, TypeError):
                return None, _PLAN_ERROR_SCHEMA
            evidence_required = cls._coerce_bool(item.get("evidence_required"))
            if evidence_required is None:
                return None, _PLAN_ERROR_SCHEMA
            subtasks.append(
                SubTask(
                    task_id=task_id,
                    agent=agent,
                    route=route,
                    focus_code=focus_code,
                    evidence_required=evidence_required,
                )
            )
        if not subtasks:
            return None, _PLAN_ERROR_SCHEMA
        if gate_decision.risk_required:
            if (
                AgentName.SYMPTOM_RISK not in seen_agents
                or RouteType.RISK_TRIAGE not in {t.route for t in subtasks}
            ):
                # A plan missing the mandatory risk path is NEVER repaired by
                # this planner; keep the strict rejection.
                return None, _PLAN_ERROR_RISK
        required_routes = set(gate_decision.required_routes)
        if required_routes:
            # Stage 14: when the gate pinned specific routes, require every
            # Agent those routes belong to (the model may choose which
            # whitelisted route represents each Agent). A plan that misses a
            # required Agent is repaired from the gate by the caller. When the
            # gate pinned no routes (explicit multi-domain), keep the legacy
            # accept-any-shape behaviour so budget/agent-cap handling is
            # unchanged.
            required_agents = set(gate_decision.required_agents)
            if required_agents and not required_agents.issubset(seen_agents):
                return None, _PLAN_ERROR_COVERAGE
        return SupervisorPlan(
            mode=SupervisorMode.MULTI,
            primary_route=primary_route_type,
            subtasks=tuple(subtasks),
            source="llm",
        ), None

    def _deterministic_plan(
        self, gate_decision: ComplexityDecision
    ) -> SupervisorPlan | None:
        """Build a schema-valid plan from the deterministic gate decision.

        This is the safety net for the observed LoRA failure mode where the
        model invents enum names (``RouteType.Clinical`` etc.). It never
        calls the model and never weakens validation: the resulting plan is
        a normal ``SupervisorPlan`` and the executor still applies its
        agent-count, model-call and deadline budgets.

        The current ``SubTask`` contract allows one route per agent. Gate
        decisions that require two routes for the same agent remain on the
        existing single-agent fallback path.
        """

        if not isinstance(gate_decision, ComplexityDecision) or not gate_decision.is_complex:
            return None
        required_agents = tuple(gate_decision.required_agents)
        required_routes = tuple(gate_decision.required_routes)
        if not required_agents or not required_routes:
            return None

        routes_by_agent: dict[AgentName, list[RouteType]] = {}
        for route in required_routes:
            owners = [
                agent
                for agent, allowed in ALLOWED_ROUTES.items()
                if route in allowed
            ]
            if len(owners) != 1:
                return None
            routes_by_agent.setdefault(owners[0], []).append(route)

        if any(len(routes) != 1 for routes in routes_by_agent.values()):
            return None
        if set(routes_by_agent) != set(required_agents):
            return None
        if len(routes_by_agent) > 3:
            return None

        subtasks: list[SubTask] = []
        task_index = 0
        for agent in AgentName:
            routes = routes_by_agent.get(agent)
            if not routes:
                continue
            route = routes[0]
            task_index += 1
            subtasks.append(
                SubTask(
                    task_id=f"t{task_index}",
                    agent=agent,
                    route=route,
                    focus_code=_ROUTE_FOCUS_CODES[route],
                    evidence_required=route in _EVIDENCE_REQUIRED_ROUTES,
                )
            )
        if len(subtasks) != len(required_agents):
            return None

        primary_route = next(
            (route for route in required_routes if route in _REGISTRY_HANDLED_ROUTES),
            None,
        )
        if primary_route is None:
            return None
        return SupervisorPlan(
            mode=SupervisorMode.MULTI,
            primary_route=primary_route,
            subtasks=tuple(subtasks),
            source="deterministic_fallback",
        )


_REGISTRY_HANDLED_ROUTES: frozenset[RouteType] = frozenset({
    RouteType.MEDICAL_QA,
    RouteType.SYMPTOM_COLLECTION,
    RouteType.RISK_TRIAGE,
    RouteType.MEDICATION_INFO,
    RouteType.CLINICAL_GUIDELINE,
    RouteType.LIFESTYLE_ADVICE,
    RouteType.ICD10_LOOKUP,
})
