"""Serial executor that ties the supervisor components together.

The ``Supervisor`` runtime is what the orchestrator calls. It is the
only place where the four supervisor components actually run, and it
enforces the hard rules the user asked for:

* The serial order is fixed (SymptomRisk → MedicalResearch →
  HealthConsultation). The planner's order is informational only; the
  executor re-orders.
* If a SubTask with ``agent == SYMPTOM_RISK and route == RISK_TRIAGE``
  fails, the executor stops iterating, marks the rest as
  ``RISK_TRIAGE_REQUIRED_FAILED`` and returns ``mode=FALLBACK`` with
  ``risk_failure=True`` so the orchestrator uses the fixed
  ``CONSERVATIVE_RISK_FALLBACK`` text. The orchestrator MUST NOT
  retry the risk_triage skill or fall back to medical_qa in this
  case.
* If every SubTask failed, the executor returns
  ``AGGREGATION_ALL_FAILED_FALLBACK`` with ``mode=FALLBACK``.
* A shared ``SupervisorBudget`` (max_agents, max_model_calls,
  planner_model_calls, total_deadline_seconds) caps the work. The
  executor stops and returns a safe fallback as soon as any limit is
  exceeded. In multi-agent mode the HealthConsultationAgent may
  receive a ``legacy_medical_qa_skill`` that disables the two-round
  ReAct controller for medical_qa.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any

from ..schemas import (
    ChatMessage,
    RiskLevel,
    RouteType,
    SafetyResult,
    SkillRequest,
)
from ..skills.registry import SkillRegistry
from .aggregator import AGGREGATION_ALL_FAILED_FALLBACK, Aggregator
from .complexity_gate import ComplexityDecision, ComplexityGate
from .contracts import (
    AGENT_RUN_ORDER,
    CONSERVATIVE_RISK_FALLBACK,
    AgentFailureCode,
    AgentName,
    ConflictCode,
    DEFAULT_SUPERVISOR_BUDGET,
    ExecutionMode,
    SubTask,
    SubTaskResult,
    SupervisorBudget,
    SupervisorMode,
    SupervisorOutcome,
    SupervisorPlan,
)
from .parallel_executor import ParallelExecutor
from .planner import SupervisorPlanner
from .professional_agents import build_agent
from .request_budget import RequestBudget
from ..schemas import SupervisorEvent
from ..stage_trace import submit_with_trace_context


def _run_agent_with_timeout(agent: Any, subtask: SubTask, base_request: SkillRequest, timeout_seconds: float | None) -> Any:
    if timeout_seconds is None:
        return agent.run_subtask(subtask, base_request)
    pool = ThreadPoolExecutor(max_workers=1)
    future = submit_with_trace_context(pool, agent.run_subtask, subtask, base_request)
    try:
        return future.result(timeout=max(0.001, float(timeout_seconds)))
    except FutureTimeout:
        future.cancel()
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


class Supervisor:
    """Serial supervisor runtime with deterministic ordering, budget and hard-fail rules."""

    def __init__(
        self,
        complexity_gate: ComplexityGate,
        planner: SupervisorPlanner,
        skill_registry: SkillRegistry,
        aggregator: Aggregator | None = None,
        budget: SupervisorBudget | None = None,
        legacy_medical_qa_skill: Any = None,
        execution_mode: ExecutionMode | str = ExecutionMode.SERIAL,
        model_client: Any | None = None,
        shared_model_client: Any | None = None,
        retriever: Any = None,
        icd10_index: Any = None,
        model_client_factory: Any = None,
        policy: Any = None,
    ) -> None:
        if complexity_gate is None:
            raise ValueError("complexity_gate must not be None")
        if planner is None:
            raise ValueError("planner must not be None")
        if skill_registry is None:
            raise ValueError("skill_registry must not be None")
        self.complexity_gate = complexity_gate
        self.planner = planner
        self.skill_registry = skill_registry
        self.aggregator = aggregator or Aggregator()
        self.budget = budget or DEFAULT_SUPERVISOR_BUDGET
        self.legacy_medical_qa_skill = legacy_medical_qa_skill
        if isinstance(execution_mode, ExecutionMode):
            self.execution_mode = execution_mode
        elif isinstance(execution_mode, str):
            self.execution_mode = ExecutionMode(execution_mode)
        else:
            raise TypeError("execution_mode must be ExecutionMode or str")
        self.model_client = model_client if model_client is not None else shared_model_client
        self.retriever = retriever
        self.icd10_index = icd10_index
        self._model_client_factory = model_client_factory
        self.policy = policy
        self._parallel_executor: ParallelExecutor | None = None
        if self.execution_mode is ExecutionMode.PARALLEL:
            self._parallel_executor = self._build_parallel_executor()

    def run(
        self,
        user_message: str,
        route_hint: RouteType,
        base_request: SkillRequest,
        safety_result: SafetyResult,
        history: list[ChatMessage],
    ) -> SupervisorOutcome:
        if self.execution_mode is ExecutionMode.PARALLEL and self._parallel_executor is not None:
            return self._run_parallel(
                user_message=user_message,
                route_hint=route_hint,
                base_request=base_request,
                safety_result=safety_result,
                history=history,
            )
        return self._run_serial(
            user_message=user_message,
            route_hint=route_hint,
            base_request=base_request,
            safety_result=safety_result,
            history=history,
        )

    def _run_parallel(
        self,
        user_message: str,
        route_hint: RouteType,
        base_request: SkillRequest,
        safety_result: SafetyResult,
        history: list[ChatMessage],
    ) -> SupervisorOutcome:
        events: list[SupervisorEvent] = []
        started = perf_counter()
        decision: ComplexityDecision = self.complexity_gate.decide(user_message, route_hint)
        if not decision.is_complex:
            events.append(SupervisorEvent(
                mode=SupervisorMode.SINGLE.value,
                agent_name=None,
                status="skipped",
                elapsed_ms=0.0,
                failure_code=None,
                conflict_code=None,
            ))
            return SupervisorOutcome(
                answer="",
                risk_level=RiskLevel.UNKNOWN,
                route=route_hint,
                mode=SupervisorMode.SINGLE,
                events=events,
            )
        # We pre-reserve planner_model_calls; the RequestBudget tracks the
        # rest. The serial pre-flight deadline check stays the same.
        if perf_counter() - started > self.budget.total_deadline_seconds:
            return self._budget_fallback(
                route_hint, events, 0,
                error_type="total_deadline_exceeded_before_planner",
            )
        plan_started = perf_counter()
        try:
            plan = self.planner.plan(user_message, decision)
        except Exception:
            return self._budget_fallback(
                route_hint, events, 0,
                error_type="planner_exception",
            )
        if plan is None:
            events.append(SupervisorEvent(
                mode=SupervisorMode.FALLBACK.value,
                agent_name=None,
                status="planner_invalid",
                elapsed_ms=round((perf_counter() - plan_started) * 1000.0, 3),
                failure_code="planner_invalid",
                conflict_code=None,
            ))
            return SupervisorOutcome(
                answer=AGGREGATION_ALL_FAILED_FALLBACK,
                risk_level=RiskLevel.UNKNOWN,
                route=route_hint,
                mode=SupervisorMode.FALLBACK,
                events=events,
                fallback_triggered=True,
                error_type="planner_invalid",
            )
        survivors = [t for t in plan.subtasks if self._survives(t)]
        if self.policy is not None:
            denied = [t for t in survivors if (
                not self.policy.agent_enabled(t.agent.value)
                or not self.policy.route_allowed(t.agent.value, t.route.value)
            )]
            survivors = [t for t in survivors if t not in denied]
            risk_denied = any(t.agent == AgentName.SYMPTOM_RISK and t.route == RouteType.RISK_TRIAGE for t in denied)
            if risk_denied:
                return SupervisorOutcome(
                    answer=CONSERVATIVE_RISK_FALLBACK, risk_level=RiskLevel.UNKNOWN,
                    route=route_hint, mode=SupervisorMode.FALLBACK, events=events,
                    fallback_triggered=True, risk_failure=True,
                    error_type=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED.value,
                )
        if not survivors:
            events.append(SupervisorEvent(
                mode=SupervisorMode.FALLBACK.value,
                agent_name=None,
                status="no_subtask_survives",
                elapsed_ms=0.0,
                failure_code="no_subtask_survives",
                conflict_code=None,
            ))
            return SupervisorOutcome(
                answer=AGGREGATION_ALL_FAILED_FALLBACK,
                risk_level=RiskLevel.UNKNOWN,
                route=plan.primary_route,
                mode=SupervisorMode.FALLBACK,
                events=events,
                fallback_triggered=True,
                error_type="no_subtask_survives",
            )
        if len(survivors) > self.budget.max_agents:
            return self._handle_agent_cap_truncation(plan, survivors, decision, events)
        # Build a fresh RequestBudget for this run (planner pre-reserved).
        request_budget = RequestBudget(
            max_agents=self.budget.max_agents,
            max_model_calls=self.budget.max_model_calls,
            total_deadline_seconds=self.budget.total_deadline_seconds,
            planner_model_calls=self.budget.planner_model_calls,
        )
        parallel = ParallelExecutor(
            skill_registry=self.skill_registry,
            budget=request_budget,
            legacy_medical_qa_skill=self._legacy_qa_skill_for_parallel(),
            model_client_factory=getattr(self, "_model_client_factory", None),
            shared_model_client=self.model_client,
            retriever=self.retriever,
            icd10_index=self.icd10_index,
            policy=self.policy,
            aggregator=self.aggregator,
        )
        # Replace plan.subtasks with the survivors so the parallel
        # executor only sees the parts that actually need to run.
        from dataclasses import replace
        survivor_plan = replace(plan, subtasks=tuple(survivors))
        # Compute required task IDs from the gate decision.
        required_routes = set(decision.required_routes)
        required_agents = set(decision.required_agents)
        required_task_ids = frozenset(
            t.task_id for t in survivors
            if t.route in required_routes or t.agent in required_agents
        )
        outcome = parallel.run(
            survivor_plan, base_request, required_task_ids,
        )
        return outcome

    def _handle_agent_cap_truncation(
        self,
        plan: SupervisorPlan,
        survivors: list,
        decision: ComplexityDecision,
        events: list[SupervisorEvent],
    ) -> SupervisorOutcome:
        ordered = sorted(
            survivors,
            key=lambda t: AGENT_RUN_ORDER.index(t.agent) if t.agent in AGENT_RUN_ORDER else 99,
        )
        agent_cap = min(self.budget.max_agents, len(ordered))
        truncated = ordered[agent_cap:]
        required_route_set = set(decision.required_routes)
        required_agent_set = set(decision.required_agents)
        for skipped in truncated:
            is_required = (
                skipped.route in required_route_set
                or skipped.agent in required_agent_set
                or (skipped.agent == AgentName.SYMPTOM_RISK
                    and skipped.route == RouteType.RISK_TRIAGE)
            )
            if is_required:
                if skipped.agent == AgentName.SYMPTOM_RISK and skipped.route == RouteType.RISK_TRIAGE:
                    events.append(SupervisorEvent(
                        mode=SupervisorMode.FALLBACK.value,
                        agent_name=None,
                        status="risk_triage_agent_budget",
                        elapsed_ms=0.0,
                        failure_code=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED.value,
                        conflict_code=None,
                    ))
                    return SupervisorOutcome(
                        answer=CONSERVATIVE_RISK_FALLBACK,
                        risk_level=RiskLevel.UNKNOWN,
                        route=plan.primary_route,
                        mode=SupervisorMode.FALLBACK,
                        events=events,
                        fallback_triggered=True,
                        risk_failure=True,
                        error_type=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED.value,
                    )
                return self._budget_fallback(
                    plan.primary_route, events, 0,
                    error_type="required_agent_budget_exceeded",
                )
        return self._budget_fallback(
            plan.primary_route, events, 0,
            error_type="agent_budget_exceeded",
        )

    def _run_serial(
        self,
        user_message: str,
        route_hint: RouteType,
        base_request: SkillRequest,
        safety_result: SafetyResult,
        history: list[ChatMessage],
    ) -> SupervisorOutcome:
        events: list[SupervisorEvent] = []
        model_calls_used = 0
        agent_model_calls: dict[AgentName, int] = {}
        started = perf_counter()
        decision: ComplexityDecision = self.complexity_gate.decide(user_message, route_hint)
        if not decision.is_complex:
            events.append(SupervisorEvent(
                mode=SupervisorMode.SINGLE.value,
                agent_name=None,
                status="skipped",
                elapsed_ms=0.0,
                failure_code=None,
                conflict_code=None,
            ))
            return SupervisorOutcome(
                answer="",
                risk_level=RiskLevel.UNKNOWN,
                route=route_hint,
                mode=SupervisorMode.SINGLE,
                events=events,
            )
        if self._deadline_exceeded(started):
            return self._budget_fallback(
                route_hint, events, model_calls_used,
                error_type="total_deadline_exceeded_before_planner",
            )
        plan_started = perf_counter()
        try:
            plan = self.planner.plan(user_message, decision)
        except Exception:
            return self._budget_fallback(
                route_hint, events, model_calls_used,
                error_type="planner_exception",
            )
        model_calls_used += self.budget.planner_model_calls
        plan_elapsed = round((perf_counter() - plan_started) * 1000.0, 3)
        if plan is None:
            events.append(SupervisorEvent(
                mode=SupervisorMode.FALLBACK.value,
                agent_name=None,
                status="planner_invalid",
                elapsed_ms=plan_elapsed,
                failure_code="planner_invalid",
                conflict_code=None,
            ))
            return SupervisorOutcome(
                answer=AGGREGATION_ALL_FAILED_FALLBACK,
                risk_level=RiskLevel.UNKNOWN,
                route=route_hint,
                mode=SupervisorMode.FALLBACK,
                events=events,
                fallback_triggered=True,
                error_type="planner_invalid",
            )
        if self._deadline_exceeded(started):
            return self._budget_fallback(
                plan.primary_route, events, model_calls_used,
                error_type="total_deadline_exceeded_after_planner",
            )
        survivors = [t for t in plan.subtasks if self._survives(t)]
        if not survivors:
            events.append(SupervisorEvent(
                mode=SupervisorMode.FALLBACK.value,
                agent_name=None,
                status="no_subtask_survives",
                elapsed_ms=plan_elapsed,
                failure_code="no_subtask_survives",
                conflict_code=None,
            ))
            return SupervisorOutcome(
                answer=AGGREGATION_ALL_FAILED_FALLBACK,
                risk_level=RiskLevel.UNKNOWN,
                route=plan.primary_route,
                mode=SupervisorMode.FALLBACK,
                events=events,
                fallback_triggered=True,
                error_type="no_subtask_survives",
            )
        ordered = self._order(survivors)
        agent_cap = min(self.budget.max_agents, len(ordered))
        truncated_optional: list[SubTask] = []
        results: list[SubTaskResult] = []
        risk_hard_fail_triggered = False
        if len(ordered) > agent_cap:
            truncated_optional = ordered[agent_cap:]
            required_route_set = set(decision.required_routes)
            required_agent_set = set(decision.required_agents)
            for skipped in truncated_optional:
                is_required = (
                    skipped.route in required_route_set
                    or skipped.agent in required_agent_set
                    or (skipped.agent == AgentName.SYMPTOM_RISK
                        and skipped.route == RouteType.RISK_TRIAGE)
                )
                if is_required:
                    events.append(SupervisorEvent(
                        mode=SupervisorMode.FALLBACK.value,
                        agent_name=skipped.agent.value,
                        status="agent_budget_required_dropped",
                        elapsed_ms=0.0,
                        failure_code=AgentFailureCode.AGENT_BUDGET_EXCEEDED.value,
                        conflict_code=None,
                    ))
                    if skipped.agent == AgentName.SYMPTOM_RISK and skipped.route == RouteType.RISK_TRIAGE:
                        events.append(SupervisorEvent(
                            mode=SupervisorMode.FALLBACK.value,
                            agent_name=None,
                            status="risk_triage_agent_budget",
                            elapsed_ms=0.0,
                            failure_code=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED.value,
                            conflict_code=None,
                        ))
                        return SupervisorOutcome(
                            answer=CONSERVATIVE_RISK_FALLBACK,
                            risk_level=RiskLevel.UNKNOWN,
                            route=plan.primary_route,
                            mode=SupervisorMode.FALLBACK,
                            events=events,
                            fallback_triggered=True,
                            risk_failure=True,
                            error_type=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED.value,
                        )
                    return self._budget_fallback(
                        plan.primary_route, events, model_calls_used,
                        error_type="required_agent_budget_exceeded",
                    )
            ordered = ordered[:agent_cap]
            events.append(SupervisorEvent(
                mode=SupervisorMode.MULTI.value,
                agent_name=None,
                status="optional_subtasks_dropped",
                elapsed_ms=0.0,
                failure_code=AgentFailureCode.AGENT_BUDGET_EXCEEDED.value,
                conflict_code=None,
            ))
            for skipped in truncated_optional:
                results.append(SubTaskResult(
                    task=skipped,
                    answer="",
                    risk_level=RiskLevel.UNKNOWN,
                    evidence_count=0,
                    citations=(),
                    elapsed_ms=0.0,
                    failure_code=AgentFailureCode.AGENT_BUDGET_EXCEEDED,
                    error_type=AgentFailureCode.AGENT_BUDGET_EXCEEDED.value,
                ))
        for subtask in ordered:
            if self.policy is not None and (
                not self.policy.agent_enabled(subtask.agent.value)
                or not self.policy.route_allowed(subtask.agent.value, subtask.route.value)
            ):
                result = SubTaskResult(
                    task=subtask, answer="", risk_level=RiskLevel.UNKNOWN,
                    evidence_count=0, citations=(), elapsed_ms=0.0,
                    failure_code=AgentFailureCode.ROUTE_NOT_ALLOWED,
                    error_type=AgentFailureCode.ROUTE_NOT_ALLOWED.value,
                )
                results.append(result)
                events.append(SupervisorEvent(
                    mode=SupervisorMode.FALLBACK.value,
                    agent_name=subtask.agent.value, status="policy_denied",
                    elapsed_ms=0.0, failure_code=result.failure_code.value,
                    conflict_code=None,
                ))
                if subtask.agent == AgentName.SYMPTOM_RISK and subtask.route == RouteType.RISK_TRIAGE:
                    risk_hard_fail_triggered = True
                    break
                continue
            agent_limit = None
            if self.policy is not None:
                cfg = self.policy.agents.get(subtask.agent.value)
                agent_limit = getattr(cfg, "max_model_calls", None)
            if agent_limit is not None and agent_model_calls.get(subtask.agent, 0) >= agent_limit:
                result = SubTaskResult(
                    task=subtask, answer="", risk_level=RiskLevel.UNKNOWN,
                    evidence_count=0, citations=(), elapsed_ms=0.0,
                    failure_code=AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED,
                    error_type=AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED.value,
                )
                results.append(result)
                continue
            if model_calls_used >= self.budget.max_model_calls:
                events.append(SupervisorEvent(
                    mode=SupervisorMode.FALLBACK.value,
                    agent_name=subtask.agent.value,
                    status="budget_exceeded",
                    elapsed_ms=0.0,
                    failure_code=AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED.value,
                    conflict_code=None,
                ))
                results.append(SubTaskResult(
                    task=subtask,
                    answer="",
                    risk_level=RiskLevel.UNKNOWN,
                    evidence_count=0,
                    citations=(),
                    elapsed_ms=0.0,
                    failure_code=AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED,
                    error_type=AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED.value,
                ))
                continue
            if self._deadline_exceeded(started):
                events.append(SupervisorEvent(
                    mode=SupervisorMode.FALLBACK.value,
                    agent_name=subtask.agent.value,
                    status="deadline_exceeded",
                    elapsed_ms=0.0,
                    failure_code=AgentFailureCode.DEADLINE_EXCEEDED.value,
                    conflict_code=None,
                ))
                results.append(SubTaskResult(
                    task=subtask,
                    answer="",
                    risk_level=RiskLevel.UNKNOWN,
                    evidence_count=0,
                    citations=(),
                    elapsed_ms=0.0,
                    failure_code=AgentFailureCode.DEADLINE_EXCEEDED,
                    error_type=AgentFailureCode.DEADLINE_EXCEEDED.value,
                ))
                continue
            agent = build_agent(subtask.agent, self.skill_registry, self.legacy_medical_qa_skill)
            subtask_started = perf_counter()
            timeout_seconds = None
            if self.policy is not None:
                cfg = self.policy.agents.get(subtask.agent.value)
                timeout_seconds = getattr(cfg, "timeout_seconds", None)
            result = _run_agent_with_timeout(agent, subtask, base_request, timeout_seconds)
            if result is None:
                result = SubTaskResult(
                    task=subtask, answer="", risk_level=RiskLevel.UNKNOWN,
                    evidence_count=0, citations=(), elapsed_ms=round((perf_counter()-subtask_started)*1000.0, 3),
                    failure_code=AgentFailureCode.AGENT_TIMEOUT,
                    error_type=AgentFailureCode.AGENT_TIMEOUT.value,
                )
            subtask_elapsed = max(
                result.elapsed_ms,
                round((perf_counter() - subtask_started) * 1000.0, 3),
            )
            # Preserve every field (including the Stage 13D grounding_claims /
            # sentence_evidence); only elapsed_ms is recomputed. Rebuilding the
            # dataclass field-by-field previously dropped the structured
            # evidence, which made the aggregator merge an empty evidence set.
            result = replace(result, elapsed_ms=subtask_elapsed)
            results.append(result)
            model_calls_used += 1
            agent_model_calls[subtask.agent] = agent_model_calls.get(subtask.agent, 0) + 1
            events.append(SupervisorEvent(
                mode=SupervisorMode.MULTI.value if result.failure_code == AgentFailureCode.OK else SupervisorMode.FALLBACK.value,
                agent_name=subtask.agent.value,
                status="ok" if result.failure_code == AgentFailureCode.OK else "failed",
                elapsed_ms=subtask_elapsed,
                failure_code=(
                    None if result.failure_code == AgentFailureCode.OK else result.failure_code.value
                ),
                conflict_code=None,
            ))
            if subtask.agent == AgentName.SYMPTOM_RISK and subtask.route == RouteType.RISK_TRIAGE \
                    and result.failure_code != AgentFailureCode.OK:
                risk_hard_fail_triggered = True
                for remaining in ordered[ordered.index(subtask) + 1:]:
                    results.append(SubTaskResult(
                        task=remaining,
                        answer="",
                        risk_level=RiskLevel.UNKNOWN,
                        evidence_count=0,
                        citations=(),
                        elapsed_ms=0.0,
                        failure_code=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED,
                        error_type="risk_triage_required_failed",
                    ))
                    events.append(SupervisorEvent(
                        mode=SupervisorMode.FALLBACK.value,
                        agent_name=remaining.agent.value,
                        status="skipped",
                        elapsed_ms=0.0,
                        failure_code=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED.value,
                        conflict_code=None,
                    ))
                break
        if risk_hard_fail_triggered:
            events.append(SupervisorEvent(
                mode=SupervisorMode.FALLBACK.value,
                agent_name=None,
                status="risk_triage_hard_fail",
                elapsed_ms=0.0,
                failure_code=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED.value,
                conflict_code=None,
            ))
            return SupervisorOutcome(
                answer=CONSERVATIVE_RISK_FALLBACK,
                risk_level=RiskLevel.UNKNOWN,
                route=plan.primary_route,
                mode=SupervisorMode.FALLBACK,
                events=events,
                fallback_triggered=True,
                risk_failure=True,
                error_type=AgentFailureCode.RISK_TRIAGE_REQUIRED_FAILED.value,
            )
        ok = [r for r in results if r.failure_code == AgentFailureCode.OK]
        if not ok:
            events.append(SupervisorEvent(
                mode=SupervisorMode.FALLBACK.value,
                agent_name=None,
                status="all_agents_failed",
                elapsed_ms=0.0,
                failure_code="all_agents_failed",
                conflict_code=None,
            ))
            return SupervisorOutcome(
                answer=AGGREGATION_ALL_FAILED_FALLBACK,
                risk_level=RiskLevel.UNKNOWN,
                route=plan.primary_route,
                mode=SupervisorMode.FALLBACK,
                events=events,
                fallback_triggered=True,
                error_type="all_agents_failed",
            )
        if self._deadline_exceeded(started):
            return self._budget_fallback(
                plan.primary_route, events, model_calls_used,
                error_type="total_deadline_exceeded_after_agents",
            )
        aggregation = self.aggregator.aggregate(tuple(results), plan.primary_route)
        events.append(SupervisorEvent(
            mode=SupervisorMode.MULTI.value,
            agent_name=None,
            status="aggregated",
            elapsed_ms=0.0,
            failure_code=None,
            conflict_code="+".join(c.value for c in aggregation.conflict_codes),
        ))
        return SupervisorOutcome(
            answer=aggregation.answer,
            risk_level=aggregation.risk_level,
            route=plan.primary_route,
            mode=SupervisorMode.MULTI,
            events=events,
            conflict_codes=aggregation.conflict_codes,
            grounding_claims=list(aggregation.grounding_claims),
            sentence_evidence=list(aggregation.sentence_evidence),
            evidence_texts=list(aggregation.evidence_texts),
        )

    def _deadline_exceeded(self, started: float) -> bool:
        return perf_counter() - started > self.budget.total_deadline_seconds

    def _legacy_qa_skill_for_parallel(self) -> Any:
        """Resolve the legacy single-round medical_qa skill for parallel.

        If the user supplied ``legacy_medical_qa_skill`` we use it
        directly. Otherwise we fall back to the existing registry's
        medical_qa skill, but ONLY if it is NOT the two-round ReAct
        ToolAssisted path; if the registry holds a ToolAssisted
        skill we surface an explicit error so the parallel mode can
        never accidentally enable two-round ReAct.
        """

        if self.legacy_medical_qa_skill is not None:
            return self.legacy_medical_qa_skill
        from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill
        candidate = self.skill_registry.get(RouteType.MEDICAL_QA)
        if isinstance(candidate, ToolAssistedMedicalQASkill):
            raise ValueError(
                "ParallelExecutor refuses to dispatch HealthConsultationAgent "
                "with ToolAssistedMedicalQASkill. Provide legacy_medical_qa_skill."
            )
        return candidate

    def _build_parallel_executor(self) -> Any:
        # Imported lazily to avoid a cycle in module load order.
        from .parallel_executor import ParallelExecutor
        budget = RequestBudget(
            max_agents=self.budget.max_agents,
            max_model_calls=self.budget.max_model_calls,
            total_deadline_seconds=self.budget.total_deadline_seconds,
            planner_model_calls=self.budget.planner_model_calls,
        )
        return ParallelExecutor(
            skill_registry=self.skill_registry,
            budget=budget,
            legacy_medical_qa_skill=self._legacy_qa_skill_for_parallel(),
            model_client_factory=getattr(self, "_model_client_factory", None),
            shared_model_client=self.model_client,
            retriever=self.retriever,
            icd10_index=self.icd10_index,
            policy=self.policy,
            aggregator=self.aggregator,
        )

    def _budget_fallback(
        self,
        route: RouteType,
        events: list,
        model_calls_used: int,
        error_type: str,
    ) -> SupervisorOutcome:
        events.append(SupervisorEvent(
            mode=SupervisorMode.FALLBACK.value,
            agent_name=None,
            status="budget_exceeded",
            elapsed_ms=0.0,
            failure_code=error_type,
            conflict_code=None,
        ))
        return SupervisorOutcome(
            answer=AGGREGATION_ALL_FAILED_FALLBACK,
            risk_level=RiskLevel.UNKNOWN,
            route=route,
            mode=SupervisorMode.FALLBACK,
            events=events,
            fallback_triggered=True,
            error_type=error_type,
        )

    def _survives(self, subtask: SubTask) -> bool:
        from .contracts import ALLOWED_ROUTES
        if subtask.route not in ALLOWED_ROUTES[subtask.agent]:
            return False
        if not self.skill_registry.has(subtask.route):
            return False
        return True

    @staticmethod
    def _order(survivors: list[SubTask]) -> list[SubTask]:
        order_index = {name: index for index, name in enumerate(AGENT_RUN_ORDER)}
        return sorted(survivors, key=lambda t: order_index.get(t.agent, 99))
