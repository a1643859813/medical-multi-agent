"""Three professional agents as thin adapters over the existing Skills.

None of these agents re-implement Skill logic, run their own router, or
call the model directly. Each agent is a named handle to a fixed subset
of ``RouteType`` values, and the only work it does is:

1. Reject a SubTask whose ``route`` is not in its allow-list
   (``AgentFailureCode.ROUTE_NOT_ALLOWED``).
2. Look up the existing ``Skill`` from the shared ``SkillRegistry``;
   miss ⇒ ``AgentFailureCode.INVALID_OUTPUT``.
3. Call the existing ``Skill.run`` with a rebuilt ``SkillRequest``
   whose ``route_result.route`` matches the SubTask. Catch
   ``ModelClientError`` and any other exception into stable failure
   codes.
4. Build a ``SubTaskResult`` carrying only the answer, risk level,
   evidence count, citation-id markers, elapsed time, and a stable
   failure code. **No user text, no RAG chunk bodies, no ICD records,
   no tool arguments are stored.**

The agent shares one private helper to build a per-SubTask
``SkillRequest`` that the orchestrator can later route through the
OutputGuard unchanged.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

from ..model_client import ModelClientError
from ..schemas import (
    ChatMessage,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
)
from ..skills.registry import SkillRegistry
from ..stage_trace import measure_stage
from .contracts import (
    ALLOWED_ROUTES,
    AgentFailureCode,
    AgentName,
    SubTask,
    SubTaskResult,
)


def _extract_citation_ids(answer: str) -> tuple[str, ...]:
    """Best-effort extraction of the citation-id tokens appended by Skills.

    The Skills' deterministic answer may include a ``参考资料：`` block
    with entries of the form ``[n] title｜...``. The agent only stores
    the numeric citation-id tokens (never the human text) so the
    aggregator can reason about citation presence without ever seeing
    RAG chunk bodies.
    """

    if not isinstance(answer, str) or "参考资料" not in answer:
        return ()
    block = answer.split("参考资料", 1)[1]
    tokens: list[str] = []
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            closing = stripped.find("]")
            if 0 < closing <= 4 and stripped[1:closing].isdigit():
                tokens.append(stripped[1:closing])
    return tuple(tokens)


def _evidence_count(skill_response: SkillResponse) -> int:
    """Sum the chunk/ICD evidence counts from a SkillResponse.metadata.

    Skills publish their retrieval counts in ``metadata`` under a few
    different keys; the agent does not have access to the underlying
    RAG or ICD objects.
    """

    if not isinstance(skill_response.metadata, dict):
        return 0
    for key in (
        "retrieved_count",
        "icd_candidate_count",
        "candidate_count",
    ):
        value = skill_response.metadata.get(key)
        if value is None:
            continue
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            return count
    return 0


class SymptomRiskAgent:
    """Handles ``SYMPTOM_COLLECTION`` and ``RISK_TRIAGE`` routes.

    This agent intentionally never wires a free tool-calling path; the
    existing ``SymptomCollectionSkill`` and ``RiskTriageSkill`` are
    deterministic LLM-call skills, and the agent only forwards a
    SubTask to whichever one is registered.
    """

    name = AgentName.SYMPTOM_RISK.value
    allowed_routes = ALLOWED_ROUTES[AgentName.SYMPTOM_RISK]

    def __init__(self, skill_registry: SkillRegistry) -> None:
        self.skill_registry = skill_registry

    def run_subtask(
        self,
        subtask: SubTask,
        base_request: SkillRequest,
    ) -> SubTaskResult:
        started = perf_counter()
        if subtask.route not in self.allowed_routes:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.ROUTE_NOT_ALLOWED,
            )
        skill = self.skill_registry.get(subtask.route)
        if skill is None:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.INVALID_OUTPUT,
            )
        skill_request = _build_subtask_request(subtask, base_request)
        try:
            with measure_stage("Skill"):
                skill_response = skill.run(skill_request)
        except ModelClientError:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.MODEL_ERROR,
            )
        except Exception:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.SKILL_RAISED,
            )
        if not isinstance(skill_response, SkillResponse):
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.INVALID_OUTPUT,
            )
        return _ok(subtask, skill_response, _elapsed_since(started))


class MedicalResearchAgent:
    """Handles ``CLINICAL_GUIDELINE`` and ``ICD10_LOOKUP`` routes.

    The RAG/ICD evidence limits (top_k, score threshold, source-type
    filter, candidate count) are owned by the existing Skills; the
    agent does not bypass them.
    """

    name = AgentName.MEDICAL_RESEARCH.value
    allowed_routes = ALLOWED_ROUTES[AgentName.MEDICAL_RESEARCH]

    def __init__(self, skill_registry: SkillRegistry) -> None:
        self.skill_registry = skill_registry

    def run_subtask(
        self,
        subtask: SubTask,
        base_request: SkillRequest,
    ) -> SubTaskResult:
        started = perf_counter()
        if subtask.route not in self.allowed_routes:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.ROUTE_NOT_ALLOWED,
            )
        skill = self.skill_registry.get(subtask.route)
        if skill is None:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.INVALID_OUTPUT,
            )
        skill_request = _build_subtask_request(subtask, base_request)
        try:
            with measure_stage("Skill"):
                skill_response = skill.run(skill_request)
        except ModelClientError:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.MODEL_ERROR,
            )
        except Exception:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.SKILL_RAISED,
            )
        if not isinstance(skill_response, SkillResponse):
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.INVALID_OUTPUT,
            )
        return _ok(subtask, skill_response, _elapsed_since(started))


class HealthConsultationAgent:
    """Handles ``MEDICAL_QA``, ``MEDICATION_INFO`` and ``LIFESTYLE_ADVICE``.

    For ``MEDICAL_QA`` the registry may return either the legacy
    ``MedicalQASkill`` or the ReAct-based ``ToolAssistedMedicalQASkill``;
    the agent does not know or care which one. The
    ``ControlledToolExecutor`` is owned by the Skill (via
    ``build_skill_registry``); the agent itself does not instantiate
    one.

    In multi-agent mode the supervisor may inject a
    ``legacy_medical_qa_skill`` so the medical_qa path uses the
    deterministic single-round Skill (never the two-round ReAct
    controller). When the injected legacy skill is set, it
    overrides the registry lookup for ``MEDICAL_QA``.
    """

    name = AgentName.HEALTH_CONSULTATION.value
    allowed_routes = ALLOWED_ROUTES[AgentName.HEALTH_CONSULTATION]

    def __init__(
        self,
        skill_registry: SkillRegistry,
        legacy_medical_qa_skill: Any = None,
    ) -> None:
        self.skill_registry = skill_registry
        self.legacy_medical_qa_skill = legacy_medical_qa_skill

    def run_subtask(
        self,
        subtask: SubTask,
        base_request: SkillRequest,
    ) -> SubTaskResult:
        started = perf_counter()
        if subtask.route not in self.allowed_routes:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.ROUTE_NOT_ALLOWED,
            )
        if (
            subtask.route == RouteType.MEDICAL_QA
            and self.legacy_medical_qa_skill is not None
        ):
            skill = self.legacy_medical_qa_skill
        else:
            skill = self.skill_registry.get(subtask.route)
        if skill is None:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.INVALID_OUTPUT,
            )
        skill_request = _build_subtask_request(subtask, base_request)
        try:
            with measure_stage("Skill"):
                skill_response = skill.run(skill_request)
        except ModelClientError:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.MODEL_ERROR,
            )
        except Exception:
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.SKILL_RAISED,
            )
        if not isinstance(skill_response, SkillResponse):
            return _failed(
                subtask=subtask,
                elapsed_ms=_elapsed_since(started),
                failure_code=AgentFailureCode.INVALID_OUTPUT,
            )
        return _ok(subtask, skill_response, _elapsed_since(started))


def _build_subtask_request(
    subtask: SubTask,
    base_request: SkillRequest,
) -> SkillRequest:
    """Construct a SkillRequest whose ``route_result`` matches the SubTask.

    The reason string is a fixed token (``supervisor:agent=...:focus=...``)
    so the Skill's trace does not carry the user's text either.
    """

    return SkillRequest(
        user_message=base_request.user_message,
        user_id=base_request.user_id,
        session_id=base_request.session_id,
        route_result=RouteResult(
            route=subtask.route,
            confidence=1.0,
            reason=f"supervisor:agent={subtask.agent.value}:focus={subtask.focus_code.value}",
        ),
        conversation_history=list(base_request.conversation_history or []),
        safety_result=base_request.safety_result,
        memory_context=base_request.memory_context,
    )


def _elapsed_since(started: float) -> float:
    return round((perf_counter() - started) * 1000.0, 3)


def _ok(
    subtask: SubTask,
    skill_response: SkillResponse,
    elapsed_ms: float,
) -> SubTaskResult:
    return SubTaskResult(
        task=subtask,
        answer=str(skill_response.answer),
        risk_level=skill_response.risk_level,
        evidence_count=_evidence_count(skill_response),
        citations=_extract_citation_ids(skill_response.answer),
        elapsed_ms=elapsed_ms,
        failure_code=AgentFailureCode.OK,
        error_type=None,
        grounding_claims=tuple(skill_response.grounding_claims),
        sentence_evidence=tuple(skill_response.sentence_evidence),
    )


def _failed(
    subtask: SubTask,
    elapsed_ms: float,
    failure_code: AgentFailureCode,
) -> SubTaskResult:
    return SubTaskResult(
        task=subtask,
        answer="",
        risk_level=base_request_default_risk(subtask),
        evidence_count=0,
        citations=(),
        elapsed_ms=elapsed_ms,
        failure_code=failure_code,
        error_type=None,
    )


def base_request_default_risk(subtask: SubTask) -> Any:
    """Default risk for failed agent calls (UNKNOWN)."""

    from ..schemas import RiskLevel

    return RiskLevel.UNKNOWN


def build_agent(
    name: AgentName,
    skill_registry: SkillRegistry,
    legacy_medical_qa_skill: Any = None,
) -> SymptomRiskAgent | MedicalResearchAgent | HealthConsultationAgent:
    """Factory mirroring the planner's enum-to-class mapping."""

    if name == AgentName.SYMPTOM_RISK:
        return SymptomRiskAgent(skill_registry)
    if name == AgentName.MEDICAL_RESEARCH:
        return MedicalResearchAgent(skill_registry)
    if name == AgentName.HEALTH_CONSULTATION:
        return HealthConsultationAgent(
            skill_registry,
            legacy_medical_qa_skill=legacy_medical_qa_skill,
        )
    raise ValueError(f"unknown agent name: {name!r}")
