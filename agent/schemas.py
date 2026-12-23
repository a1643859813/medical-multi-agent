"""Shared data structures for the medical Agent modules."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any
from uuid import uuid4

from .rag_context import SentenceEvidence


DEFAULT_MEDICAL_DISCLAIMER = (
    "本回答仅用于健康知识参考，不能替代医生的诊断、检查或治疗。"
)


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class RouteType(str, Enum):
    MEDICAL_QA = "medical_qa"
    SYMPTOM_COLLECTION = "symptom_collection"
    RISK_TRIAGE = "risk_triage"
    MEDICATION_INFO = "medication_info"
    CLINICAL_GUIDELINE = "clinical_guideline"
    LIFESTYLE_ADVICE = "lifestyle_advice"
    ICD10_LOOKUP = "icd10_lookup"
    NON_MEDICAL = "non_medical"
    FALLBACK = "fallback"


class RiskLevel(str, Enum):
    UNKNOWN = "unknown"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    EMERGENCY = "emergency"


def _require_non_blank(value: Any, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def to_serializable(value: Any) -> Any:
    """Recursively convert Agent data to JSON-compatible Python values."""

    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: to_serializable(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {to_serializable(key): to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    return value


@dataclass
class ChatMessage:
    role: MessageRole
    content: str

    def __post_init__(self) -> None:
        if not isinstance(self.role, MessageRole):
            raise TypeError("role must be MessageRole")
        _require_non_blank(self.content, "content")

    def to_dict(self) -> dict[str, Any]:
        return to_serializable(self)


@dataclass
class RouteResult:
    route: RouteType
    confidence: float
    reason: str
    fallback_triggered: bool = False
    # Stage 12: records which layer produced the final route, so the hybrid
    # router can be audited by "rule vs LLM" (four-quadrant analysis).
    # Values: "" (legacy/unknown), "rule", "llm", "rule_correction", "fallback".
    decision_source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.route, RouteType):
            raise TypeError("route must be RouteType")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise TypeError("confidence must be a number")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        _require_non_blank(self.reason, "reason")
        if not isinstance(self.decision_source, str):
            raise TypeError("decision_source must be a string")

    @classmethod
    def fallback(cls, reason: str) -> "RouteResult":
        return cls(RouteType.FALLBACK, 0, reason, True, "fallback")

    def to_dict(self) -> dict[str, Any]:
        return to_serializable(self)


@dataclass
class SafetyResult:
    allowed: bool
    risk_level: RiskLevel
    reason: str = ""
    force_route: RouteType | None = None
    alert_triggered: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allowed, bool):
            raise TypeError("allowed must be bool")
        if not isinstance(self.risk_level, RiskLevel):
            raise TypeError("risk_level must be RiskLevel")
        if not isinstance(self.reason, str):
            raise TypeError("reason must be a string")
        if self.force_route is not None and not isinstance(self.force_route, RouteType):
            raise TypeError("force_route must be RouteType or None")
        if not isinstance(self.alert_triggered, bool):
            raise TypeError("alert_triggered must be bool")

    def to_dict(self) -> dict[str, Any]:
        return to_serializable(self)


@dataclass
class SkillRequest:
    user_message: str
    user_id: str
    session_id: str
    route_result: RouteResult
    conversation_history: list[ChatMessage] = field(default_factory=list)
    safety_result: SafetyResult | None = None
    memory_context: str | None = None
    request_id: str = ""

    def __post_init__(self) -> None:
        _require_non_blank(self.user_message, "user_message")
        _require_non_blank(self.user_id, "user_id")
        _require_non_blank(self.session_id, "session_id")
        if not isinstance(self.route_result, RouteResult):
            raise TypeError("route_result must be RouteResult")
        if not isinstance(self.conversation_history, list) or any(
            not isinstance(message, ChatMessage) for message in self.conversation_history
        ):
            raise TypeError("conversation_history must contain ChatMessage items")
        if self.safety_result is not None and not isinstance(self.safety_result, SafetyResult):
            raise TypeError("safety_result must be SafetyResult or None")

    def to_dict(self) -> dict[str, Any]:
        return to_serializable(self)


@dataclass
class GroundingClaim:
    """One claim-level evidence-grounding assessment (Stage 13).

    Schema-stable, serializable view of the three-state result produced by
    ``agent.evidence_grounding``. Carried on ``SkillResponse`` so the
    orchestrator / OutputGuard / audit can consume structured claim-level
    information instead of re-running grounding. Never exposes raw chunk text.
    """

    claim_type: str
    claim_text: str
    status: str
    severity: str
    supported: bool
    matched_evidence_ids: list[int] = field(default_factory=list)
    normalized_value: str = ""
    unit: str = ""
    parameter: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_serializable(self)


@dataclass
class SkillResponse:
    answer: str
    skill_name: str
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    disclaimer: str = DEFAULT_MEDICAL_DISCLAIMER
    follow_up_questions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Stage 8: evidence that actually reached the model for this answer.
    # Never serialized to API clients; used by the orchestrator/OutputGuard
    # to verify that concrete medical claims are grounded.
    evidence_texts: list[str] = field(default_factory=list)
    evidence_status: str = ""
    # Stage 13: structured per-claim grounding result (three-state).
    grounding_claims: list[GroundingClaim] = field(default_factory=list)
    # Stage 13D: sentence-level evidence with chunk/document identity, aligned
    # with the citation ``[n]`` numbering via ``evidence_id``. Backward
    # compatible: legacy skills leave it empty.
    sentence_evidence: list[SentenceEvidence] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_non_blank(self.answer, "answer")
        _require_non_blank(self.skill_name, "skill_name")
        if not isinstance(self.risk_level, RiskLevel):
            raise TypeError("risk_level must be RiskLevel")
        _require_non_blank(self.disclaimer, "disclaimer")
        if not isinstance(self.evidence_texts, list) or any(
            not isinstance(item, str) for item in self.evidence_texts
        ):
            raise TypeError("evidence_texts must be a list of strings")
        if not isinstance(self.evidence_status, str):
            raise TypeError("evidence_status must be a string")
        if not isinstance(self.grounding_claims, list) or any(
            not isinstance(item, GroundingClaim) for item in self.grounding_claims
        ):
            raise TypeError("grounding_claims must be a list of GroundingClaim")
        if not isinstance(self.sentence_evidence, list) or any(
            not isinstance(item, SentenceEvidence) for item in self.sentence_evidence
        ):
            raise TypeError("sentence_evidence must be a list of SentenceEvidence")

    def to_dict(self) -> dict[str, Any]:
        return to_serializable(self)


@dataclass
class SupervisorEvent:
    """A single line of supervisor-only trace data.

    The six fields below are the ONLY supervisor-derived data that may
    appear in the public trace. The trace MUST NEVER carry the user
    message, the planner JSON, the raw SubTask text, the agent
    intermediate answers, RAG chunk bodies, ICD candidate records, or
    tool arguments.
    """

    mode: str | None = None
    agent_name: str | None = None
    status: str = "ok"
    elapsed_ms: float = 0.0
    failure_code: str | None = None
    conflict_code: str | None = None


@dataclass
class StageTiming:
    """Allowlisted request-stage timing metadata; contains no request content."""

    request_id: str
    stage: str
    latency_ms: float
    status: str


@dataclass
class TraceInfo:
    request_id: str = field(default_factory=lambda: uuid4().hex)
    route: RouteType | None = None
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    skill_name: str | None = None
    elapsed_ms: float | None = None
    fallback_triggered: bool = False
    safety_alert_triggered: bool = False
    events: list[str] = field(default_factory=list)
    error_type: str | None = None
    supervisor_events: list[SupervisorEvent] = field(default_factory=list)
    stage_timings: list[StageTiming] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_non_blank(self.request_id, "request_id")
        if self.route is not None and not isinstance(self.route, RouteType):
            raise TypeError("route must be RouteType or None")
        if not isinstance(self.risk_level, RiskLevel):
            raise TypeError("risk_level must be RiskLevel")

    def add_event(self, event: str) -> None:
        _require_non_blank(event, "event")
        self.events.append(event.strip())

    def to_dict(self) -> dict[str, Any]:
        return to_serializable(self)


@dataclass
class AgentResponse:
    answer: str
    session_id: str
    route: RouteType
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    skill_name: str | None = None
    disclaimer: str = DEFAULT_MEDICAL_DISCLAIMER
    follow_up_questions: list[str] = field(default_factory=list)
    trace: TraceInfo = field(default_factory=TraceInfo)

    def __post_init__(self) -> None:
        _require_non_blank(self.answer, "answer")
        _require_non_blank(self.session_id, "session_id")
        if not isinstance(self.route, RouteType):
            raise TypeError("route must be RouteType")
        if not isinstance(self.risk_level, RiskLevel):
            raise TypeError("risk_level must be RiskLevel")
        if not isinstance(self.trace, TraceInfo):
            raise TypeError("trace must be TraceInfo")
        _require_non_blank(self.disclaimer, "disclaimer")

    def to_dict(self) -> dict[str, Any]:
        return to_serializable(self)
