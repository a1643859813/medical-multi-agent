"""Bounded-parallel supervisor executor (Stage D, verified).

This module is the parallel counterpart of ``agent.supervisor.executor``.
It is ONLY invoked when the ``Supervisor`` runs in
``ExecutionMode.PARALLEL``. The serial path stays in
``agent.supervisor.executor``; behaviour there is unchanged.

Hard guarantees (these are the contract Codex verified against):

* One ``AgentGroup`` per ``AgentName``. A group is exactly one
  ``ThreadPoolExecutor`` Future that runs the Agent's SubTasks
  strictly serially. The parallel executor submits ONE future per
  group; the future itself walks the SubTask list sequentially.
* Different ``AgentGroup``s may run in parallel. The pool size is
  ``min(max_agents, unique_agent_count)``.
* ``SymptomRiskAgent + RISK_TRIAGE`` is run first as a managed
  Future. The main thread waits on the future with the remaining
  overall deadline. If the future does not return OK in time the
  parallel executor shuts the pool down and returns
  ``CONSERVATIVE_RISK_FALLBACK``. The other groups never start.
* The pool is managed EXPLICITLY (not via ``with ThreadPoolExecutor``)
  so ``__exit__`` does not block the main thread. After collection
  we call ``pool.shutdown(wait=False, cancel_futures=True)``. Late
  results from sleeping workers never enter the Aggregator.
* No shared skill is mutated. Worker-local resources are built by
  an ``AgentFactory`` that creates fresh Skill instances per
  AgentGroup with the worker-local ``model_client`` returned by the
  optional ``model_client_factory``. The shared ``SkillRegistry``
  is read-only.
* The parallel path enforces the legacy single-round
  ``MEDICAL_QA`` skill. The ``AgentFactory`` is REQUIRED to provide
  ``legacy_medical_qa_skill`` for the HealthConsultation group;
  the ``ToolAssistedMedicalQASkill`` (two-round ReAct) cannot be
  reached in parallel mode.
* The parallel executor NEVER raises to the caller; it returns a
  ``SupervisorOutcome``.
"""

from __future__ import annotations

import threading
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
    TimeoutError as FutureTimeout,
)
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable

from ..schemas import (
    ChatMessage,
    RiskLevel,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
)
from ..skills.registry import SkillRegistry
from .aggregator import AGGREGATION_ALL_FAILED_FALLBACK, Aggregator
from .contracts import (
    AGENT_RUN_ORDER,
    CONSERVATIVE_RISK_FALLBACK,
    AgentFailureCode,
    AgentName,
    ConflictCode,
    SubTask,
    SubTaskResult,
    SupervisorMode,
    SupervisorOutcome,
    SupervisorPlan,
)
from .professional_agents import (
    HealthConsultationAgent,
    MedicalResearchAgent,
    SymptomRiskAgent,
    _evidence_count,
    _extract_citation_ids,
    build_agent,
)
from .request_budget import RequestBudget
from ..stage_trace import submit_with_trace_context
from ..schemas import SupervisorEvent


@dataclass
class AgentGroup:
    """One Agent's bucket of SubTasks; runs serially within one Future."""

    agent: AgentName
    subtasks: tuple[SubTask, ...]
    declared_model_call_cost: int
    is_risk_triage: bool

    @property
    def id(self) -> str:
        return f"group:{self.agent.value}"


@dataclass
class AgentGroupResult:
    """A worker's return value; the main thread is the only writer."""

    group: AgentGroup
    task_results: list[SubTaskResult] = field(default_factory=list)
    cancelled: bool = False
    timed_out: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0
    cancellation_kind: str = "none"

    @property
    def is_ok(self) -> bool:
        return (
            not self.cancelled
            and not self.timed_out
            and self.error is None
            and self.task_results
            and all(r.failure_code == AgentFailureCode.OK for r in self.task_results)
        )


class _AgentFactory:
    """Builds worker-local ProfessionalAgent instances.

    The factory creates fresh Skill instances per AgentGroup so the
    shared ``SkillRegistry`` is never mutated. When
    ``model_client_factory`` is provided, each group gets its own
    ModelClient; otherwise the shared ``shared_model_client`` is used
    (only safe for stateless clients; tests pass a CountingClient
    that is itself thread-safe).
    """

    def __init__(
        self,
        shared_model_client: Any,
        model_client_factory: Callable[[], Any] | None,
        legacy_medical_qa_skill: Any,
        retriever: Any,
        icd10_index: Any,
    ) -> None:
        if model_client_factory is None and shared_model_client is None:
            raise ValueError(
                "ParallelExecutor requires either a shared_model_client or a "
                "model_client_factory; both are None."
            )
        self._shared = shared_model_client
        self._factory = model_client_factory
        self._legacy_qa = legacy_medical_qa_skill
        self._retriever = retriever
        self._icd10_index = icd10_index

    def model_client_for(self) -> Any:
        if self._factory is not None:
            return self._factory()
        return self._shared

    def build_agent(self, group: AgentGroup) -> Any:
        client = self.model_client_for()
        if group.agent is AgentName.SYMPTOM_RISK:
            from agent.skills.symptom_collection import SymptomCollectionSkill
            from agent.skills.risk_triage import RiskTriageSkill
            reg = SkillRegistry()
            reg.register(RouteType.SYMPTOM_COLLECTION, SymptomCollectionSkill(client))
            reg.register(RouteType.RISK_TRIAGE, RiskTriageSkill(client))
            return SymptomRiskAgent(reg)
        if group.agent is AgentName.MEDICAL_RESEARCH:
            from agent.skills.clinical_guideline import ClinicalGuidelineSkill
            from agent.skills.icd10_lookup import ICD10LookupSkill
            reg = SkillRegistry()
            reg.register(
                RouteType.CLINICAL_GUIDELINE,
                ClinicalGuidelineSkill(client, retriever=self._retriever),
            )
            reg.register(
                RouteType.ICD10_LOOKUP,
                ICD10LookupSkill(self._icd10_index),
            )
            return MedicalResearchAgent(reg)
        if group.agent is AgentName.HEALTH_CONSULTATION:
            from agent.skills.medical_qa import MedicalQASkill
            from agent.skills.medication_info import MedicationInfoSkill
            from agent.skills.lifestyle_advice import LifestyleAdviceSkill
            if self._legacy_qa is None:
                raise ValueError(
                    "ParallelExecutor requires legacy_medical_qa_skill for the "
                    "HealthConsultationAgent group; refusing to dispatch "
                    "ToolAssistedMedicalQASkill under the two-round ReAct "
                    "path."
                )
            reg = SkillRegistry()
            reg.register(RouteType.MEDICAL_QA, self._legacy_qa)
            reg.register(RouteType.MEDICATION_INFO, MedicationInfoSkill(client))
            reg.register(
                RouteType.LIFESTYLE_ADVICE,
                LifestyleAdviceSkill(client, retriever=self._retriever),
            )
            return HealthConsultationAgent(
                reg,
                legacy_medical_qa_skill=self._legacy_qa,
            )
        raise ValueError(f"unknown agent: {group.agent!r}")


def _group_subtasks(plan: SupervisorPlan) -> list[AgentGroup]:
    by_agent: dict[AgentName, list[SubTask]] = {a: [] for a in AgentName}
    for t in plan.subtasks:
        by_agent.setdefault(t.agent, []).append(t)
    groups: list[AgentGroup] = []
    for agent in AGENT_RUN_ORDER:
        subtasks = tuple(by_agent.get(agent, ()))
        if not subtasks:
            continue
        cost = sum(t.model_call_cost for t in subtasks)
        is_risk = any(
            t.agent is AgentName.SYMPTOM_RISK and t.route is RouteType.RISK_TRIAGE
            for t in subtasks
        )
        groups.append(
            AgentGroup(
                agent=agent,
                subtasks=subtasks,
                declared_model_call_cost=cost,
                is_risk_triage=is_risk,
            )
        )
    return groups


def _make_subtask_request(subtask: SubTask, base_request: SkillRequest) -> SkillRequest:
    from ..schemas import RouteResult
    return SkillRequest(
        user_message=base_request.user_message,
        user_id=base_request.user_id,
        session_id=base_request.session_id,
        route_result=RouteResult(
            route=subtask.route,
            confidence=1.0,
            reason=(
                f"supervisor:parallel:agent={subtask.agent.value}"
                f":focus={subtask.focus_code.value}"
            ),
        ),
        conversation_history=list(base_request.conversation_history or []),
        safety_result=base_request.safety_result,
        memory_context=base_request.memory_context,
    )


def _run_group(
    group: AgentGroup,
    base_request: SkillRequest,
    factory: _AgentFactory,
    budget: RequestBudget,
    worker_agent_factory: Callable[[AgentName, "_AgentFactory"], Any] | None = None,
    agent_model_call_limits: dict[str, int] | None = None,
) -> AgentGroupResult:
    """Worker entry: one group, sequential SubTasks. Returns a fresh
    ``AgentGroupResult``; never mutates shared state."""
    started = perf_counter()
    task_results: list[SubTaskResult] = []
    calls_used = 0
    try:
        if worker_agent_factory is not None:
            agent = worker_agent_factory(group.agent, factory)
        else:
            agent = factory.build_agent(group)
    except Exception as exc:
        return AgentGroupResult(
            group=group,
            task_results=[],
            cancelled=False,
            timed_out=False,
            error=f"agent_factory_failed:{type(exc).__name__}",
            elapsed_ms=round((perf_counter() - started) * 1000.0, 3),
        )
    for subtask in group.subtasks:
        if agent_model_call_limits is not None:
            limit = agent_model_call_limits.get(group.agent.value)
            if limit is not None and calls_used >= limit:
                task_results.append(_budget_blocked_result(subtask))
                continue
        if budget.is_group_cancelled(group.id) or budget.is_task_cancelled(subtask.task_id):
            task_results.append(_cancelled_result(subtask))
            continue
        if budget.deadline_exceeded():
            task_results.append(_deadline_result(subtask))
            continue
        if not budget.try_acquire_task(subtask.task_id, group_id=group.id):
            task_results.append(_budget_blocked_result(subtask))
            continue
        try:
            skill = agent.skill_registry.get(subtask.route)  # type: ignore[attr-defined]
            if skill is None:
                budget.release_task(subtask.task_id, success=False)
                task_results.append(_failure_result(
                    subtask, AgentFailureCode.INVALID_OUTPUT, 0.0,
                ))
                continue
            skill_response = skill.run(_make_subtask_request(subtask, base_request))
        except Exception:
            budget.release_task(subtask.task_id, success=False)
            task_results.append(_failure_result(
                subtask, AgentFailureCode.SKILL_RAISED, 0.0,
            ))
            continue
        if not isinstance(skill_response, SkillResponse):
            budget.release_task(subtask.task_id, success=False)
            task_results.append(_failure_result(
                subtask, AgentFailureCode.INVALID_OUTPUT, 0.0,
            ))
            continue
        elapsed = round((perf_counter() - started) * 1000.0, 3)
        budget.release_task(subtask.task_id, success=True)
        calls_used += 1
        task_results.append(SubTaskResult(
            task=subtask,
            answer=str(skill_response.answer),
            risk_level=skill_response.risk_level,
            evidence_count=_evidence_count(skill_response),
            citations=_extract_citation_ids(skill_response.answer),
            elapsed_ms=elapsed,
            failure_code=AgentFailureCode.OK,
            error_type=None,
            grounding_claims=tuple(skill_response.grounding_claims),
            sentence_evidence=tuple(skill_response.sentence_evidence),
        ))
    return AgentGroupResult(
        group=group,
        task_results=task_results,
        cancelled=False,
        timed_out=False,
        error=None,
        elapsed_ms=round((perf_counter() - started) * 1000.0, 3),
    )


def _cancelled_result(subtask: SubTask) -> SubTaskResult:
    return SubTaskResult(
        task=subtask,
        answer="",
        risk_level=RiskLevel.UNKNOWN,
        evidence_count=0,
        citations=(),
        elapsed_ms=0.0,
        failure_code=AgentFailureCode.CANCELLED,
        error_type="cancelled",
    )


def _deadline_result(subtask: SubTask) -> SubTaskResult:
    return SubTaskResult(
        task=subtask,
        answer="",
        risk_level=RiskLevel.UNKNOWN,
        evidence_count=0,
        citations=(),
        elapsed_ms=0.0,
        failure_code=AgentFailureCode.DEADLINE_EXCEEDED,
        error_type="deadline_exceeded",
    )


def _budget_blocked_result(subtask: SubTask) -> SubTaskResult:
    return SubTaskResult(
        task=subtask,
        answer="",
        risk_level=RiskLevel.UNKNOWN,
        evidence_count=0,
        citations=(),
        elapsed_ms=0.0,
        failure_code=AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED,
        error_type="model_call_budget_exceeded",
    )


def _failure_result(
    subtask: SubTask, code: AgentFailureCode, elapsed_ms: float,
) -> SubTaskResult:
    return SubTaskResult(
        task=subtask,
        answer="",
        risk_level=RiskLevel.UNKNOWN,
        evidence_count=0,
        citations=(),
        elapsed_ms=elapsed_ms,
        failure_code=code,
        error_type=code.value,
    )


class ParallelExecutor:
    """Bounded-parallel multi-Agent supervisor executor."""

    def __init__(
        self,
        skill_registry: SkillRegistry,
        budget: RequestBudget,
        legacy_medical_qa_skill: Any,
        retriever: Any = None,
        icd10_index: Any = None,
        shared_model_client: Any = None,
        model_client_factory: Callable[[], Any] | None = None,
        worker_agent_factory: Callable[[AgentName, "_AgentFactory"], Any] | None = None,
        aggregator: Aggregator | None = None,
        max_workers: int = 3,
        policy: Any = None,
    ) -> None:
        if skill_registry is None:
            raise ValueError("skill_registry must not be None")
        if budget is None:
            raise ValueError("budget must not be None")
        if legacy_medical_qa_skill is None:
            raise ValueError(
                "ParallelExecutor requires a legacy_medical_qa_skill; the "
                "parallel path must not accidentally pick up the "
                "ToolAssistedMedicalQASkill two-round ReAct path."
            )
        self.skill_registry = skill_registry
        self.budget = budget
        self.aggregator = aggregator or Aggregator()
        self._factory = _AgentFactory(
            shared_model_client=shared_model_client,
            model_client_factory=model_client_factory,
            legacy_medical_qa_skill=legacy_medical_qa_skill,
            retriever=retriever,
            icd10_index=icd10_index,
        )
        self._worker_factory = worker_agent_factory
        self._max_workers = max(1, max_workers)
        self.policy = policy
        self._agent_model_call_limits = {
            name: cfg.max_model_calls for name, cfg in getattr(policy, "agents", {}).items()
        } if policy is not None else None
        self._agent_timeouts = {
            name: cfg.timeout_seconds for name, cfg in getattr(policy, "agents", {}).items()
        } if policy is not None else {}

    def _build_worker_agent(self, group: AgentGroup) -> Any:
        if self._worker_factory is not None:
            return self._worker_factory(group.agent, self._factory)
        return self._factory.build_agent(group)

    def run(
        self,
        plan: SupervisorPlan,
        base_request: SkillRequest,
        required_task_ids: frozenset[str] | None = None,
    ) -> SupervisorOutcome:
        events: list[SupervisorEvent] = []
        groups = _group_subtasks(plan)
        if not groups:
            return self._all_failed_outcome(plan, events)
        # When required_task_ids is not specified, every task in the
        # plan is treated as required. Otherwise the caller pins the
        # required subset and the executor only upgrades a task to
        # MULTI when all required tasks completed.
        if required_task_ids is None:
            required_task_ids = frozenset(
                t.task_id for g in groups for t in g.subtasks
            )
        else:
            required_task_ids = frozenset(required_task_ids)
        # Validate that the budget can admit at least the required
        # risk_triage group (if any). If not, conservative fallback.
        risk_group = next((g for g in groups if g.is_risk_triage), None)
        if risk_group is not None:
            if not self.budget.try_acquire_group(
                risk_group.id, risk_group.declared_model_call_cost,
            ):
                return self._risk_budget_blocked(plan, events)
            self.budget.release_group(
                risk_group.id, risk_group.declared_model_call_cost, success=False,
            )
        # Explicit pool: do not use ``with`` (its __exit__ blocks).
        pool = ThreadPoolExecutor(max_workers=self._max_workers)
        collected: list[SubTaskResult] = []
        try:
            # Phase 1: risk_triage as a managed Future, with timeout.
            if risk_group is not None:
                risk_result = self._submit_and_collect(
                    pool, risk_group, base_request, events,
                    required=required_task_ids,
                )
                if risk_result is None or not risk_result.is_ok:
                    pool.shutdown(wait=False, cancel_futures=True)
                    return self._risk_failure_outcome(plan, events)
                collected.extend(risk_result.task_results)
            # Phase 2: other groups in parallel.
            other_groups = [g for g in groups if g is not risk_group]
            futures: list[tuple[AgentGroup, Future]] = []
            for group in other_groups:
                if not self.budget.try_acquire_group(
                    group.id, group.declared_model_call_cost,
                ):
                    events.append(SupervisorEvent(
                        mode=SupervisorMode.MULTI.value,
                        agent_name=group.agent.value,
                        status="budget_blocked",
                        elapsed_ms=0.0,
                        failure_code=AgentFailureCode.MODEL_CALL_BUDGET_EXCEEDED.value,
                        conflict_code=None,
                    ))
                    continue
                future = submit_with_trace_context(
                    pool,
                    _run_group, group, base_request, self._factory, self.budget,
                    self._worker_factory, self._agent_model_call_limits,
                )
                futures.append((group, future))
            # Phase 3: collect with overall-deadline-bounded waits.
            for group, future in futures:
                remaining = self.budget.remaining_seconds()
                if remaining <= 0 or self.budget.is_cancelled():
                    self.budget.cancel_group(group.id)
                    self.budget.release_group(
                        group.id, group.declared_model_call_cost, success=False,
                    )
                    continue
                try:
                    result = future.result(timeout=min(remaining, self._agent_timeouts.get(group.agent.value, remaining)))
                except FutureTimeout:
                    self.budget.cancel_group(group.id)
                    self.budget.release_group(
                        group.id, group.declared_model_call_cost, success=False,
                    )
                    continue
                except Exception:
                    self.budget.cancel_group(group.id)
                    self.budget.release_group(
                        group.id, group.declared_model_call_cost, success=False,
                    )
                    continue
                if result is None:
                    self.budget.cancel_group(group.id)
                    self.budget.release_group(
                        group.id, group.declared_model_call_cost, success=False,
                    )
                    continue
                if (
                    self.budget.is_group_cancelled(group.id)
                    or self.budget.deadline_exceeded()
                ):
                    # Late result; drop without writing events.
                    self.budget.release_group(
                        group.id, group.declared_model_call_cost, success=False,
                    )
                    continue
                ok = result.is_ok
                self.budget.release_group(
                    group.id, group.declared_model_call_cost, success=ok,
                )
                collected.extend(result.task_results)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        # Identify required groups (groups that contain at least one
        # required task). If any required group is missing from
        # ``collected``, the executor refuses to claim MULTI.
        collected_task_ids = {r.task.task_id for r in collected}
        missing_required = required_task_ids - collected_task_ids
        if missing_required:
            return self._required_missing_outcome(
                plan, events, missing_required,
            )
        if not collected:
            return self._all_failed_outcome(plan, events)
        aggregation = self.aggregator.aggregate(tuple(collected), plan.primary_route)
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

    def _submit_and_collect(
        self,
        pool: ThreadPoolExecutor,
        group: AgentGroup,
        base_request: SkillRequest,
        events: list[SupervisorEvent],
        required: set[str],
    ) -> AgentGroupResult | None:
        if not self.budget.try_acquire_group(group.id, group.declared_model_call_cost):
            return None
        future = submit_with_trace_context(
            pool,
            _run_group, group, base_request, self._factory, self.budget,
            self._worker_factory, self._agent_model_call_limits,
        )
        try:
            result = future.result(
                timeout=min(self.budget.remaining_seconds(), self._agent_timeouts.get(group.agent.value, self.budget.remaining_seconds())),
            )
        except FutureTimeout:
            self.budget.cancel_group(group.id)
            self.budget.release_group(group.id, group.declared_model_call_cost, success=False)
            pool.shutdown(wait=False, cancel_futures=True)
            return None
        except Exception:
            self.budget.cancel_group(group.id)
            self.budget.release_group(group.id, group.declared_model_call_cost, success=False)
            pool.shutdown(wait=False, cancel_futures=True)
            return None
        if result is None:
            self.budget.release_group(group.id, group.declared_model_call_cost, success=False)
            return None
        # Late result detection.
        if self.budget.is_group_cancelled(group.id) or self.budget.deadline_exceeded():
            self.budget.release_group(group.id, group.declared_model_call_cost, success=False)
            return None
        ok = result.is_ok
        self.budget.release_group(group.id, group.declared_model_call_cost, success=ok)
        return result

    def _risk_budget_blocked(
        self, plan: SupervisorPlan, events: list[SupervisorEvent],
    ) -> SupervisorOutcome:
        events.append(SupervisorEvent(
            mode=SupervisorMode.FALLBACK.value,
            agent_name=None,
            status="risk_triage_budget_blocked",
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

    def _risk_failure_outcome(
        self, plan: SupervisorPlan, events: list[SupervisorEvent],
    ) -> SupervisorOutcome:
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

    def _required_missing_outcome(
        self,
        plan: SupervisorPlan,
        events: list[SupervisorEvent],
        missing: set[str],
    ) -> SupervisorOutcome:
        events.append(SupervisorEvent(
            mode=SupervisorMode.FALLBACK.value,
            agent_name=None,
            status="required_task_missing",
            elapsed_ms=0.0,
            failure_code="required_task_missing",
            conflict_code=None,
        ))
        return SupervisorOutcome(
            answer=AGGREGATION_ALL_FAILED_FALLBACK,
            risk_level=RiskLevel.UNKNOWN,
            route=plan.primary_route,
            mode=SupervisorMode.FALLBACK,
            events=events,
            fallback_triggered=True,
            error_type="required_task_missing",
        )

    def _all_failed_outcome(
        self, plan: SupervisorPlan, events: list[SupervisorEvent],
    ) -> SupervisorOutcome:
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
