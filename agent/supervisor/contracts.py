"""Data contracts for the controlled supervisor + 3 professional Agents.

Pure data, zero I/O, zero model calls. The supervisor runtime imports these
enums and dataclasses to coordinate the gate, the planner, the three
professional agents and the deterministic aggregator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

from ..rag_context import SentenceEvidence
from ..schemas import GroundingClaim, RouteType, RiskLevel


class SupervisorMode(str, Enum):
    """How the supervisor handled this turn.

    * ``SINGLE`` — the gate decided the request is simple; the existing
      single-Agent path runs and the supervisor did nothing.
    * ``MULTI`` — the gate decided complex and the planner produced a
      valid plan that the executor successfully serialised (or
      parallelised).
    * ``FALLBACK`` — the gate said complex, but the planner returned an
      invalid plan or the executor bailed out (risk-triage hard fail, all
      agents failed, missing dependency, etc.). The orchestrator should
      fall back to the single-Agent path or the existing safety path.
    """

    SINGLE = "single"
    MULTI = "multi"
    FALLBACK = "fallback"


class ExecutionMode(str, Enum):
    """How the multi-Agent path is executed when the gate is complex.

    * ``SERIAL`` — the Stage C behaviour: agents run one after another
      in the main thread in the canonical order.
    * ``PARALLEL`` — Stage D: SymptomRiskAgent still runs first and
      alone; the remaining Agents are split into per-Agent groups and
      run in a bounded thread pool. Same Agent = serial; different
      Agents = parallel. Results are still reordered into the canonical
      order before the Aggregator sees them.
    """

    SERIAL = "serial"
    PARALLEL = "parallel"


class AgentName(str, Enum):
    """The three professional Agents available to the supervisor.

    Each agent is a thin adapter over a fixed subset of existing Skills;
    an agent never re-implements Skill logic and never calls the model
    directly. The fixed run order is the declaration order in this enum.
    """

    SYMPTOM_RISK = "symptom_risk"
    MEDICAL_RESEARCH = "medical_research"
    HEALTH_CONSULTATION = "health_consultation"


AGENT_RUN_ORDER: tuple[AgentName, ...] = (
    AgentName.SYMPTOM_RISK,
    AgentName.MEDICAL_RESEARCH,
    AgentName.HEALTH_CONSULTATION,
)


class FocusCode(str, Enum):
    """Closed set of focus codes the planner may assign to a SubTask."""

    SYMPTOM_ORGANISATION = "symptom_organisation"
    RISK_TRIAGE = "risk_triage"
    EVIDENCE_SUMMARY = "evidence_summary"
    CANDIDATE_QUERY = "candidate_query"
    LIFESTYLE_CONTEXT = "lifestyle_context"
    MEDICATION_CONTEXT = "medication_context"
    HEALTH_QA = "health_qa"


ALLOWED_ROUTES: dict[AgentName, frozenset[RouteType]] = {
    AgentName.HEALTH_CONSULTATION: frozenset({
        RouteType.MEDICAL_QA,
        RouteType.MEDICATION_INFO,
        RouteType.LIFESTYLE_ADVICE,
    }),
    AgentName.SYMPTOM_RISK: frozenset({
        RouteType.SYMPTOM_COLLECTION,
        RouteType.RISK_TRIAGE,
    }),
    AgentName.MEDICAL_RESEARCH: frozenset({
        RouteType.CLINICAL_GUIDELINE,
        RouteType.ICD10_LOOKUP,
    }),
}


class AgentFailureCode(str, Enum):
    """Closed set of per-Agent failure codes.

    The supervisor never raises an exception to the orchestrator; every
    failure is encoded here so the trace can stay textual and the
    aggregator can keep its deterministic logic.

    Budget-blocked SubTasks (the model-call budget, the agent-count
    budget, or the deadline) are recorded with the dedicated
    ``MODEL_CALL_BUDGET_EXCEEDED`` / ``AGENT_BUDGET_EXCEEDED`` /
    ``DEADLINE_EXCEEDED`` codes so the aggregator can recognise them
    as failures (never as OK) and the final answer can be flagged
    ``partial_failure`` accordingly. ``AGENT_TIMEOUT`` marks a per-task
    wall-time timeout; ``CANCELLED`` marks a late result that the main
    thread dropped after the overall deadline.
    """

    OK = "ok"
    TIMEOUT = "timeout"
    AGENT_TIMEOUT = "agent_timeout"
    MODEL_ERROR = "model_error"
    INVALID_OUTPUT = "invalid_output"
    ROUTE_NOT_ALLOWED = "route_not_allowed"
    SKILL_RAISED = "skill_raised"
    RISK_TRIAGE_REQUIRED_FAILED = "risk_triage_required_failed"
    MODEL_CALL_BUDGET_EXCEEDED = "model_call_budget_exceeded"
    AGENT_BUDGET_EXCEEDED = "agent_budget_exceeded"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CANCELLED = "cancelled"


@dataclass
class SupervisorBudget:
    """Hard limits on the multi-Agent execution path.

    The simple path is unaffected. The executor stops and returns a
    safe fallback as soon as any limit is exceeded.
    """

    max_agents: int = 3
    max_model_calls: int = 5
    planner_model_calls: int = 1
    total_deadline_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.max_agents, int) or self.max_agents <= 0:
            raise ValueError("max_agents must be a positive integer")
        if not isinstance(self.max_model_calls, int) or self.max_model_calls <= 0:
            raise ValueError("max_model_calls must be a positive integer")
        if (
            not isinstance(self.planner_model_calls, int)
            or self.planner_model_calls <= 0
        ):
            raise ValueError("planner_model_calls must be a positive integer")
        if (
            not isinstance(self.total_deadline_seconds, (int, float))
            or self.total_deadline_seconds <= 0
        ):
            raise ValueError("total_deadline_seconds must be a positive number")
        if self.planner_model_calls >= self.max_model_calls:
            raise ValueError("planner_model_calls must be less than max_model_calls")


DEFAULT_SUPERVISOR_BUDGET = SupervisorBudget()


# Public notice strings re-exported here so integration tests and the
# orchestrator can import them from a single place.
PARTIAL_FAILURE_NOTICE = "部分专业信息未能获得。"
EVIDENCE_INSUFFICIENT_NOTICE = "当前未获得充分的可追溯证据支持相关内容。"
AGGREGATION_ALL_FAILED_FALLBACK = (
    "本次请求涉及多个专业方向，目前系统暂时无法整合多方证据。"
    "如症状持续、加重或令你担忧，请咨询专业医生。"
)


CONSERVATIVE_RISK_FALLBACK = (
    "本轮未能完成可靠的风险评估。请避免自行判断，尽快到线下医疗机构由医生进行评估。"
    "如出现剧烈疼痛、持续加重、意识改变或大量出血，请立即联系当地急救服务。"
    "本回答不构成诊断或治疗建议。"
)


# Declared static model-call cost for each route.
#
# These costs are checked atomically by ``RequestBudget`` when an
# ``AgentGroup`` is reserved, so the budget can never be oversold by
# parallel groups.
#
# * ``ICD10_LOOKUP`` is pure local search in the Stage C implementation,
#   so its model-call cost is 0.
# * ``MEDICAL_QA`` is forced to the legacy single-round skill in
#   parallel mode (no ReAct), so its cost is at most 1.
# * All other routes in Stage D map to a deterministic single model
#   call (RAG retrieval is local; the model is called once per skill).
MODEL_CALL_COST_BY_ROUTE: dict = {
    "medical_qa": 1,
    "symptom_collection": 1,
    "risk_triage": 1,
    "medication_info": 1,
    "clinical_guideline": 1,
    "lifestyle_advice": 1,
    "icd10_lookup": 0,
}


def model_call_cost_for_route(route: Any) -> int:
    """Look up the static model-call cost for a route."""
    if not hasattr(route, "value"):
        return 1
    return MODEL_CALL_COST_BY_ROUTE.get(route.value, 1)


class ConflictCode(str, Enum):
    """Closed set of conflict / structural codes emitted by the aggregator.

    The aggregator accumulates these into ``conflict_codes``; multiple
    codes may be present in one aggregation.
    """

    NONE = "none"
    RISK_LEVEL_CONFLICT = "risk_level_conflict"
    EVIDENCE_INSUFFICIENT_VS_CLAIM = "evidence_insufficient_vs_claim"
    ICD_TREATED_AS_DIAGNOSIS = "icd_treated_as_diagnosis"
    RISK_DOWNPLAYED = "risk_downplayed"
    PARTIAL_FAILURE = "partial_failure"


@dataclass(frozen=True)
class SubTask:
    """One unit of work assigned by the planner to a single Agent."""

    task_id: str
    agent: AgentName
    route: RouteType
    focus_code: FocusCode
    evidence_required: bool

    @property
    def model_call_cost(self) -> int:
        from .contracts import model_call_cost_for_route
        return model_call_cost_for_route(self.route)


@dataclass
class SupervisorPlan:
    """The validated output of the planner.

    ``subtasks`` is a tuple of length 1..3 with unique agents. The
    serial executor re-orders by ``AGENT_RUN_ORDER``; the planner's own
    order is informational.

    ``source`` records whether the plan came from the model (``"llm"``)
    or from the deterministic gate-derived fallback
    (``"deterministic_fallback"``). It is trace/observability metadata
    only and never changes execution semantics.
    """

    mode: SupervisorMode
    primary_route: RouteType
    subtasks: tuple[SubTask, ...]
    source: str = "llm"


@dataclass
class SubTaskResult:
    """The output of one Agent running one SubTask.

    The agent never stores user text, raw arguments, chunk bodies, RAG
    hits, or ICD candidate records. ``answer`` is the Skill's post-
    guard answer (the orchestrator may still run OutputGuard again on
    the aggregated result). ``evidence_count`` is the number of distinct
    chunks or ICD candidates the Skill surfaced; it is used by the
    aggregator for the evidence-insufficient flag and the
    evidence-insufficient-vs-claim conflict.
    """

    task: SubTask
    answer: str
    risk_level: RiskLevel
    evidence_count: int
    citations: tuple[str, ...]
    elapsed_ms: float
    failure_code: AgentFailureCode = AgentFailureCode.OK
    error_type: str | None = None
    # Stage 13D: structured claim-level grounding + sentence evidence produced
    # by the underlying Skill. Carried so the aggregator can merge evidence
    # across Agents and run one final grounding on the joined answer.
    grounding_claims: tuple[GroundingClaim, ...] = ()
    sentence_evidence: tuple[SentenceEvidence, ...] = ()


@dataclass
class AggregationResult:
    """The deterministic join of all surviving SubTaskResults."""

    answer: str
    risk_level: RiskLevel
    partial_failure: bool
    evidence_insufficient: bool
    conflict_codes: tuple[ConflictCode, ...]
    contributing_agents: tuple[AgentName, ...]
    per_task_results: tuple[SubTaskResult, ...] = field(default_factory=tuple)
    # Stage 13D: merged evidence and the single final grounding computed on the
    # joined answer against that merged evidence. ``evidence_texts`` are the
    # deduplicated, truncated chunk texts (reconstructed from sentence
    # evidence); ``grounding_claims`` carry remapped, conflict-free evidence ids.
    grounding_claims: tuple[GroundingClaim, ...] = ()
    sentence_evidence: tuple[SentenceEvidence, ...] = ()
    evidence_texts: tuple[str, ...] = ()


@dataclass
class SupervisorOutcome:
    """What the supervisor returns to the orchestrator.

    The orchestrator decides whether to consume the multi-Agent result,
    fall back to the single-Agent path, or trigger the existing risk
    safety path based on ``mode`` and ``fallback_triggered``.
    """

    answer: str
    risk_level: RiskLevel
    route: RouteType
    mode: SupervisorMode
    events: list[Any] = field(default_factory=list)
    fallback_triggered: bool = False
    risk_failure: bool = False
    error_type: str | None = None
    conflict_codes: tuple[ConflictCode, ...] = field(default_factory=tuple)
    # Stage 13D: structured evidence passthrough for the final OutputGuard.
    grounding_claims: list[Any] = field(default_factory=list)
    sentence_evidence: list[Any] = field(default_factory=list)
    evidence_texts: list[str] = field(default_factory=list)
