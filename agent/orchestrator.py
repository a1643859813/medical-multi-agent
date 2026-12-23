"""End-to-end orchestration for the medical Agent workflow."""

from __future__ import annotations

import inspect
from time import perf_counter
from typing import Any

from .model_client import ModelClientError
from .output_guard import MedicalOutputGuard, OutputGuardResult
from .router import Router
from .safety import EMERGENCY_MEDICAL_ALERT, SELF_HARM_ALERT, MedicalSafetyChecker
from .schemas import (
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
    TraceInfo,
)
from .session_store import InMemorySessionStore
from .skills.base import BaseSkill
from .skills.medical_qa import MedicalQASkill
from .skills.registry import SkillRegistry
from .stage_trace import StageTraceCollector, measure_stage, stage_trace_scope
from .supervisor.contracts import SupervisorMode
from .tooling.executor import ControlledToolExecutor


SYMPTOM_COLLECTION_FALLBACK = (
    "我可以帮助整理症状信息，但当前版本还需要你补充症状出现时间、持续时长、严重程度及相关病史。"
)
MEDICATION_INFO_FALLBACK = (
    "当前版本暂未启用专门的药品信息模块。涉及具体药物、剂量或相互作用时，请咨询医生或药师。"
)
RISK_TRIAGE_FALLBACK = (
    "当前信息可能需要进一步风险评估。请补充症状持续时间、严重程度，以及是否存在明显加重；情况严重时请及时线下就医。"
)
CLINICAL_GUIDELINE_FALLBACK = "当前未配置临床指南检索模块，无法提供可追溯的指南资料。"
LIFESTYLE_ADVICE_FALLBACK = (
    "当前未配置生活方式资料检索模块。一般生活方式知识不能替代必要治疗。"
)
ICD10_LOOKUP_FALLBACK = "当前未配置本地ICD-10数据源，无法进行候选编码查询。"
NON_MEDICAL_FALLBACK = "当前系统主要提供健康知识参考和医疗风险提示，暂不处理该类非医疗问题。"
ROUTER_FALLBACK = "我暂时无法确定你的具体需求。请描述你想了解的健康问题、症状或药品信息。"
MODEL_ERROR_FALLBACK = "暂时无法完成本次医疗信息处理，请稍后重试，或咨询专业医生。"
SAFETY_CHECK_ERROR_FALLBACK = "安全检查暂时无法完成，请稍后重试；如情况严重，请及时线下就医。"
OUTPUT_GUARD_ERROR_FALLBACK = (
    "暂时无法安全处理本次回答。请重新描述问题；如症状持续、加重或令你担忧，请咨询医生。"
)


def _guard_accepts_grounding(check: Any) -> bool:
    """True when a guard implementation accepts the Stage 8 keyword arguments."""

    try:
        parameters = inspect.signature(check).parameters
    except (TypeError, ValueError):
        return False
    if "evidence_texts" in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _guard_accepts_param(check: Any, name: str) -> bool:
    """True when a guard implementation accepts the given keyword argument."""

    try:
        parameters = inspect.signature(check).parameters
    except (TypeError, ValueError):
        return False
    if name in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


class MedicalAgentOrchestrator:
    _REGISTRY_ROUTES = {
        RouteType.MEDICAL_QA,
        RouteType.SYMPTOM_COLLECTION,
        RouteType.RISK_TRIAGE,
        RouteType.MEDICATION_INFO,
        RouteType.CLINICAL_GUIDELINE,
        RouteType.LIFESTYLE_ADVICE,
        RouteType.ICD10_LOOKUP,
    }

    def __init__(
        self,
        router: Router,
        safety_checker: MedicalSafetyChecker,
        session_store: InMemorySessionStore,
        medical_qa_skill: MedicalQASkill | None = None,
        skill_registry: SkillRegistry | None = None,
        output_guard: MedicalOutputGuard | None = None,
        tool_executor: ControlledToolExecutor | None = None,
        supervisor: Any | None = None,
        supervisor_legacy_medical_qa_skill: Any | None = None,
        supervisor_execution_mode: str = "serial",
        supervisor_model_client: Any | None = None,
        supervisor_retriever: Any = None,
        supervisor_icd10_index: Any = None,
        supervisor_model_client_factory: Any = None,
        memory_service: Any = None,
        summarizer: Any = None,
        summary_threshold_turns: int | None = None,
        task_state_manager: Any = None,
    ) -> None:
        if skill_registry is None:
            if medical_qa_skill is None:
                raise ValueError("skill_registry and medical_qa_skill cannot both be None")
            skill_registry = SkillRegistry()
            skill_registry.register(RouteType.MEDICAL_QA, medical_qa_skill)
        self.router = router
        self.safety_checker = safety_checker
        self.session_store = session_store
        self.skill_registry = skill_registry
        self.medical_qa_skill = skill_registry.get(RouteType.MEDICAL_QA)
        self.output_guard = output_guard or MedicalOutputGuard()
        self.tool_executor = tool_executor
        self.memory_service = memory_service
        self.summarizer = summarizer
        self.summary_threshold_turns = summary_threshold_turns
        self.task_state_manager = task_state_manager
        self._session_summaries: dict[tuple[str, str], str] = {}
        add_purge = getattr(self.memory_service, "add_purge_listener", None)
        if callable(add_purge):
            add_purge(self.purge_user_session_context)
        if supervisor is not None and supervisor_legacy_medical_qa_skill is not None:
            try:
                supervisor.legacy_medical_qa_skill = supervisor_legacy_medical_qa_skill
            except AttributeError:
                pass
        if supervisor is not None and supervisor_model_client is not None:
            try:
                supervisor.model_client = supervisor_model_client
            except AttributeError:
                pass
        if supervisor is not None:
            try:
                from .supervisor.contracts import ExecutionMode
                supervisor.execution_mode = ExecutionMode(supervisor_execution_mode)
            except (ValueError, TypeError, AttributeError):
                pass
            for attr, value in (
                ("retriever", supervisor_retriever),
                ("icd10_index", supervisor_icd10_index),
                ("_model_client_factory", supervisor_model_client_factory),
            ):
                if value is not None:
                    try:
                        setattr(supervisor, attr, value)
                    except AttributeError:
                        pass
        self.supervisor = supervisor
        self.supervisor_legacy_medical_qa_skill = supervisor_legacy_medical_qa_skill
        self.supervisor_execution_mode = supervisor_execution_mode
        self.supervisor_model_client = supervisor_model_client
        self.supervisor_retriever = supervisor_retriever
        self.supervisor_icd10_index = supervisor_icd10_index
        self.supervisor_model_client_factory = supervisor_model_client_factory

    def purge_user_session_context(self, user_id: str) -> None:
        """Clear in-memory summaries and session history so deleted/revoked facts cannot resurrect."""
        for key in [k for k in self._session_summaries if k[0] == user_id]:
            self._session_summaries.pop(key, None)
        clear_user = getattr(self.session_store, "clear_user", None)
        if callable(clear_user):
            clear_user(user_id)

    def handle(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        request_id: str | None = None,
    ) -> AgentResponse:
        self._validate_text(user_id, "user_id")
        self._validate_text(session_id, "session_id")
        self._validate_text(user_message, "user_message")
        started = perf_counter()
        trace = TraceInfo(request_id=request_id) if request_id is not None else TraceInfo()
        collector = StageTraceCollector(trace.request_id)
        with stage_trace_scope(collector):
            try:
                return self._handle_request(
                    user_id, session_id, user_message, trace, started
                )
            finally:
                trace.stage_timings = collector.snapshot()

    def _handle_request(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        trace: TraceInfo,
        started: float,
    ) -> AgentResponse:
        trace.add_event("request_started")
        try:
            with measure_stage("Safety"):
                safety_result = self.safety_checker.check_pre(user_message)
            if not isinstance(safety_result, SafetyResult):
                raise TypeError("safety checker returned an invalid result")
            trace.add_event("safety_precheck_completed")
        except Exception as exc:
            trace.error_type = type(exc).__name__
            trace.fallback_triggered = True
            trace.add_event("safety_precheck_failed")
            response = self._response(
                SAFETY_CHECK_ERROR_FALLBACK, session_id, RouteType.FALLBACK,
                RiskLevel.UNKNOWN, None, trace,
            )
            self._save_exchange(user_id, session_id, user_message, response.answer, trace)
            return self._finish(response, trace, started)
        if not safety_result.allowed or safety_result.alert_triggered:
            return self._handle_safety_alert(
                user_id, session_id, user_message, safety_result, trace, started
            )
        try:
            history = self.session_store.get_messages(user_id, session_id)
            trace.add_event("history_loaded")
        except Exception as exc:
            history = []
            trace.error_type = type(exc).__name__
            trace.add_event("history_load_failed")
        summary_context = self._summarize_history(user_id, session_id, history, trace)
        memory_write_res = None
        if self.memory_service is not None:
            try:
                memory_write_res = self.memory_service.process_write_intent(user_id, user_message)
                trace.add_event("memory_write_processed")
                if isinstance(memory_write_res, dict) and (
                    memory_write_res.get("memory_disabled")
                    or memory_write_res.get("deleted")
                ):
                    self.purge_user_session_context(user_id)
                    summary_context = None
                    history[:] = []
            except Exception:
                trace.add_event("memory_write_failed")
        memory_context = None
        try:
            with measure_stage("Router"):
                route_result = self.router.route(user_message)
            if not isinstance(route_result, RouteResult):
                raise TypeError("router returned an invalid result")
            trace.add_event("router_completed")
        except Exception as exc:
            trace.error_type = type(exc).__name__
            route_result = RouteResult.fallback("路由处理失败，已进入安全回退")
            trace.add_event("router_error_fallback")
        trace.route = route_result.route
        trace.fallback_triggered = route_result.fallback_triggered
        if route_result.fallback_triggered:
            trace.add_event("router_fallback_triggered")
        task_transition = None
        if self.task_state_manager is not None:
            try:
                from .task_state import TaskAction
                task_transition = self.task_state_manager.process_turn(
                    user_id=user_id,
                    session_id=session_id,
                    user_message=user_message,
                    route=route_result.route,
                    request_id=trace.request_id,
                )
                trace.add_event(f"task_state_{task_transition.action.value}")
                if task_transition.action is TaskAction.IDEMPOTENT_REPLAY and task_transition.idempotent_answer:
                    resp = self._response(
                        task_transition.idempotent_answer,
                        session_id,
                        route_result.route,
                        RiskLevel.LOW,
                        "task_state_idempotent",
                        trace,
                    )
                    return self._finish(resp, trace, started)
                if task_transition.action is TaskAction.CANCELLED_BY_USER:
                    cancel_ans = "已为您取消之前的问诊任务，不会自动恢复。如需重新咨询，请随时说明。"
                    resp = self._response(cancel_ans, session_id, route_result.route, RiskLevel.LOW, "task_state_cancel", trace)
                    self.task_state_manager.record_response(user_id, session_id, task_transition.record.subject_id, trace.request_id, cancel_ans)
                    self._save_exchange(user_id, session_id, user_message, cancel_ans, trace)
                    return self._finish(resp, trace, started)
                if task_transition.action is TaskAction.RESUME_CONFIRMED:
                    route_result = RouteResult(RouteType.SYMPTOM_COLLECTION, 1.0, "task_state_resume_confirmed", False, "rule")
                    trace.route = route_result.route
            except Exception:
                trace.add_event("task_state_error")
        if self.memory_service is not None and not route_result.fallback_triggered:
            agent_name = {RouteType.SYMPTOM_COLLECTION:"symptom_risk", RouteType.RISK_TRIAGE:"symptom_risk", RouteType.CLINICAL_GUIDELINE:"medical_research", RouteType.ICD10_LOOKUP:"medical_research"}.get(route_result.route, "health_consultation")
            active_subject = None
            if task_transition is not None and getattr(task_transition.action, "value", "") in (
                "start_or_update",
                "resume_confirmed",
                "interrupt_suspend",
                "completed",
            ):
                active_subject = task_transition.record.subject_id
            try:
                if active_subject is not None:
                    memory_context = self.memory_service.build_context(
                        user_id, agent_name, user_message, subject_id=active_subject
                    ) or None
                else:
                    memory_context = self.memory_service.build_context(
                        user_id, agent_name, user_message
                    ) or None
                trace.add_event("memory_lookup_completed")
            except Exception:
                trace.add_event("memory_lookup_failed")
        if summary_context:
            memory_context = (
                summary_context
                if memory_context is None
                else f"{memory_context}\n{summary_context}"
            )
        if task_transition is not None and getattr(task_transition, "resumed_context", None):
            rc = task_transition.resumed_context
            memory_context = rc if memory_context is None else f"{memory_context}\n{rc}"
        if self.supervisor is not None:
            supervisor_response = self._run_supervisor(
                user_id=user_id, session_id=session_id,
                user_message=user_message, history=history,
                route_result=route_result, safety_result=safety_result, trace=trace,
                memory_context=memory_context,
            )
            if supervisor_response is not None:
                self._save_exchange(user_id, session_id, user_message, supervisor_response.answer, trace)
                return self._finish(supervisor_response, trace, started)
            trace.add_event("supervisor_single_fallback")
        if route_result.route in self._REGISTRY_ROUTES:
            try:
                skill = self.skill_registry.get(route_result.route)
                trace.add_event("skill_registry_lookup_completed")
            except Exception as exc:
                skill = None
                trace.error_type = type(exc).__name__
                trace.add_event("skill_registry_lookup_failed")
            if skill is not None:
                response = self._handle_skill(
                    skill, user_id, session_id, user_message, history,
                    route_result, safety_result, trace, memory_context,
                )
            else:
                trace.fallback_triggered = True
                trace.add_event("unsupported_route_fallback")
                response = self._response(
                    self._unsupported_answer(route_result.route), session_id,
                    route_result.route, RiskLevel.UNKNOWN, None, trace,
                )
        else:
            trace.fallback_triggered = True
            trace.add_event("unsupported_route_fallback")
            response = self._response(
                self._unsupported_answer(route_result.route), session_id,
                route_result.route, RiskLevel.UNKNOWN, None, trace,
            )
        if isinstance(memory_write_res, dict) and memory_write_res.get("pending_count", 0) > 0:
            confirm_tip = "检测到与已有健康记录存在冲突，已暂存为待确认更新；如需生效请回复“确认更新记忆”，否则回复“取消更新记忆”。"
            if confirm_tip not in response.follow_up_questions:
                response.follow_up_questions.append(confirm_tip)
        if task_transition is not None and getattr(task_transition, "resume_prompt", None):
            if task_transition.resume_prompt not in response.follow_up_questions:
                response.follow_up_questions.append(task_transition.resume_prompt)
        if self.task_state_manager is not None and task_transition is not None:
            try:
                self.task_state_manager.record_response(
                    user_id, session_id, task_transition.record.subject_id, trace.request_id, response.answer
                )
            except Exception:
                pass
        self._save_exchange(user_id, session_id, user_message, response.answer, trace)
        return self._finish(response, trace, started)

    def _handle_safety_alert(
        self, user_id: str, session_id: str, user_message: str,
        safety_result: SafetyResult, trace: TraceInfo, started: float,
    ) -> AgentResponse:
        route = safety_result.force_route or RouteType.RISK_TRIAGE
        answer = SELF_HARM_ALERT if "人身安全" in safety_result.reason else EMERGENCY_MEDICAL_ALERT
        trace.route = route
        trace.risk_level = safety_result.risk_level
        trace.skill_name = "safety_precheck"
        trace.safety_alert_triggered = True
        trace.add_event("safety_alert_triggered")
        response = self._response(answer, session_id, route, safety_result.risk_level, "safety_precheck", trace)
        self._save_exchange(user_id, session_id, user_message, answer, trace)
        return self._finish(response, trace, started)

    def _handle_skill(
        self, skill: BaseSkill, user_id: str, session_id: str, user_message: str,
        history: list[ChatMessage], route_result: RouteResult,
        safety_result: SafetyResult, trace: TraceInfo, memory_context: str | None = None,
    ) -> AgentResponse:
        request = SkillRequest(
            user_message=user_message, user_id=user_id, session_id=session_id,
            route_result=route_result, conversation_history=history,
            safety_result=safety_result, memory_context=memory_context,
            request_id=trace.request_id,
        )
        trace.skill_name = skill.name
        event_prefix = f"{route_result.route.value}_skill"
        trace.add_event(f"{event_prefix}_started")
        try:
            with measure_stage("Skill"):
                skill_response = skill.run(request)
            if not isinstance(skill_response, SkillResponse):
                raise TypeError("skill returned an invalid result")
            trace.risk_level = skill_response.risk_level
            trace.add_event(f"{event_prefix}_completed")
            citation_count = None
            if isinstance(skill_response.metadata, dict):
                raw_count = skill_response.metadata.get("citation_count")
                if isinstance(raw_count, int) and not isinstance(raw_count, bool):
                    citation_count = raw_count
            safe_answer = self._guard_answer(
                skill_response.answer,
                route_result.route,
                skill_response.risk_level,
                trace,
                question=user_message,
                evidence_texts=list(skill_response.evidence_texts),
                citation_count=citation_count,
                grounding_claims=list(skill_response.grounding_claims) or None,
                sentence_evidence=list(skill_response.sentence_evidence) or None,
            )
            return self._response(
                safe_answer, session_id, route_result.route, skill_response.risk_level,
                skill_response.skill_name, trace, skill_response.disclaimer,
                skill_response.follow_up_questions,
            )
        except Exception as exc:
            trace.error_type = type(exc).__name__
            trace.fallback_triggered = True
            trace.add_event(
                "model_error_fallback" if isinstance(exc, ModelClientError) else "skill_error_fallback"
            )
            return self._response(
                MODEL_ERROR_FALLBACK, session_id, route_result.route,
                RiskLevel.UNKNOWN, skill.name, trace,
            )

    def _guard_answer(
        self,
        answer: str,
        route: RouteType,
        risk_level: RiskLevel,
        trace: TraceInfo,
        *,
        question: str | None = None,
        evidence_texts: list[str] | None = None,
        citation_count: int | None = None,
        grounding_claims: list[Any] | None = None,
        sentence_evidence: list[Any] | None = None,
    ) -> str:
        trace.add_event("output_guard_started")
        try:
            with measure_stage("OutputGuard"):
                check = self.output_guard.check
                if _guard_accepts_grounding(check):
                    kwargs: dict[str, Any] = {
                        "question": question,
                        "evidence_texts": evidence_texts,
                        "citation_count": citation_count,
                    }
                    # Stage 13D: pass structured claims/evidence only to guards
                    # that accept them; legacy third-party guards keep working.
                    if _guard_accepts_param(check, "grounding_claims"):
                        kwargs["grounding_claims"] = grounding_claims
                    if _guard_accepts_param(check, "sentence_evidence"):
                        kwargs["sentence_evidence"] = sentence_evidence
                    result = check(answer, route, risk_level, **kwargs)
                else:
                    # Third-party guard predating Stage 8: keep the legacy
                    # contract instead of breaking it with new kwargs.
                    result = check(answer, route, risk_level)
            if not isinstance(result, OutputGuardResult):
                raise TypeError("output guard returned an invalid result")
            trace.add_event("output_guard_completed")
            if result.modified:
                trace.add_event("output_guard_modified")
            if result.blocked:
                trace.add_event("output_guard_blocked")
            return result.answer
        except Exception as exc:
            trace.error_type = type(exc).__name__
            trace.fallback_triggered = True
            trace.add_event("output_guard_failed")
            return OUTPUT_GUARD_ERROR_FALLBACK

    def _run_supervisor(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        history: list[ChatMessage],
        route_result: RouteResult,
        safety_result: SafetyResult,
        trace: TraceInfo, memory_context: str | None = None,
    ) -> AgentResponse | None:
        if self.supervisor is None:
            return None
        try:
            base_request = SkillRequest(
                user_message=user_message,
                user_id=user_id,
                session_id=session_id,
                route_result=route_result,
                conversation_history=list(history or []),
                safety_result=safety_result, memory_context=memory_context,
            )
            with measure_stage("Supervisor"):
                outcome = self.supervisor.run(
                    user_message=user_message,
                    route_hint=route_result.route,
                    base_request=base_request,
                    safety_result=safety_result,
                    history=list(history or []),
                )
        except Exception as exc:
            trace.error_type = type(exc).__name__
            trace.add_event("supervisor_exception_fallback")
            return None
        for event in outcome.events or []:
            trace.supervisor_events.append(event)
        # Stage 8: when the aggregator already flagged "no evidence vs claim",
        # the merged answer must be checked as evidence-free so a concrete
        # treatment claim cannot slip through the multi-Agent path.
        conflict_codes = tuple(getattr(outcome, "conflict_codes", ()) or ())
        conflict_values = {getattr(code, "value", code) for code in conflict_codes}
        # Stage 13D: the supervisor now carries the merged structured evidence
        # and final claims so the guard runs instead of silently skipping.
        outcome_claims = getattr(outcome, "grounding_claims", None) or None
        outcome_sentence = getattr(outcome, "sentence_evidence", None) or None
        outcome_evidence = getattr(outcome, "evidence_texts", None)
        supervisor_evidence: list[str] | None
        if outcome_evidence is not None:
            supervisor_evidence = list(outcome_evidence)
        elif "evidence_insufficient_vs_claim" in conflict_values:
            supervisor_evidence = []
        else:
            supervisor_evidence = None
        if getattr(outcome, "risk_failure", False):
            safe = self._guard_answer(
                outcome.answer, outcome.route, outcome.risk_level, trace,
                question=user_message, evidence_texts=supervisor_evidence,
                grounding_claims=outcome_claims,
                sentence_evidence=outcome_sentence,
            )
            return self._response(
                safe, session_id, outcome.route, outcome.risk_level,
                "supervisor", trace,
            )
        if outcome.mode is not SupervisorMode.MULTI:
            return None
        safe = self._guard_answer(
            outcome.answer, outcome.route, outcome.risk_level, trace,
            question=user_message, evidence_texts=supervisor_evidence,
            grounding_claims=outcome_claims,
            sentence_evidence=outcome_sentence,
        )
        return self._response(
            safe, session_id, outcome.route, outcome.risk_level, "supervisor", trace,
        )

    def _summarize_history(
        self,
        user_id: str,
        session_id: str,
        history: list[ChatMessage],
        trace: TraceInfo,
    ) -> str | None:
        """Optionally compress long history into a rolling summary.

        Works both with a consent-gated ``memory_service`` (persisted across
        restarts when the user has opted in) and standalone in-session when
        ``memory_service`` is not configured. Returns the summary text (or
        ``None``) for injection as context; the ``history`` list is trimmed in
        place to the recent verbatim window.
        """
        if (
            self.summarizer is None
            or self.summary_threshold_turns is None
        ):
            return None
        try:
            if self.memory_service is not None:
                consent = self.memory_service.get_consent(user_id)
                if not consent.memory_enabled:
                    return None
            user_turns = sum(1 for m in history if m.role is MessageRole.USER)
            if user_turns <= self.summary_threshold_turns:
                return None
            if self.memory_service is not None:
                previous = self.memory_service.get_summary(user_id, session_id)
                previous_text = (
                    (previous or {}).get("summary", "")
                    if isinstance(previous, dict)
                    else (previous or "")
                )
            else:
                previous_text = self._session_summaries.get((user_id, session_id), "")
            result = self.summarizer.summarize(history, previous_summary=previous_text)
            # Trim the history in place to the recent verbatim window.
            history[:] = result.recent_messages
            if self.memory_service is not None:
                self.memory_service.upsert_summary(
                    user_id, session_id, result.summary, result.compressed_turn_count
                )
            else:
                self._session_summaries[(user_id, session_id)] = result.summary
            trace.add_event("history_summarized")
            return result.summary
        except Exception:
            trace.add_event("history_summary_failed")
            return None

    def _save_exchange(
        self, user_id: str, session_id: str, user_message: str,
        assistant_answer: str, trace: TraceInfo,
    ) -> None:
        try:
            self.session_store.append_message(user_id, session_id, ChatMessage(MessageRole.USER, user_message))
            self.session_store.append_message(user_id, session_id, ChatMessage(MessageRole.ASSISTANT, assistant_answer))
            trace.add_event("session_updated")
        except Exception as exc:
            trace.error_type = type(exc).__name__
            trace.add_event("session_update_failed")

    @staticmethod
    def _unsupported_answer(route: RouteType) -> str:
        return {
            RouteType.SYMPTOM_COLLECTION: SYMPTOM_COLLECTION_FALLBACK,
            RouteType.MEDICATION_INFO: MEDICATION_INFO_FALLBACK,
            RouteType.RISK_TRIAGE: RISK_TRIAGE_FALLBACK,
            RouteType.CLINICAL_GUIDELINE: CLINICAL_GUIDELINE_FALLBACK,
            RouteType.LIFESTYLE_ADVICE: LIFESTYLE_ADVICE_FALLBACK,
            RouteType.ICD10_LOOKUP: ICD10_LOOKUP_FALLBACK,
            RouteType.NON_MEDICAL: NON_MEDICAL_FALLBACK,
            RouteType.FALLBACK: ROUTER_FALLBACK,
        }.get(route, ROUTER_FALLBACK)

    @staticmethod
    def _response(
        answer: str, session_id: str, route: RouteType, risk_level: RiskLevel,
        skill_name: str | None, trace: TraceInfo,
        disclaimer: str = DEFAULT_MEDICAL_DISCLAIMER,
        follow_up_questions: list[str] | None = None,
    ) -> AgentResponse:
        return AgentResponse(
            answer=answer, session_id=session_id, route=route, risk_level=risk_level,
            skill_name=skill_name, disclaimer=disclaimer,
            follow_up_questions=list(follow_up_questions or []), trace=trace,
        )

    @staticmethod
    def _finish(response: AgentResponse, trace: TraceInfo, started: float) -> AgentResponse:
        trace.elapsed_ms = max(0.0, (perf_counter() - started) * 1000)
        trace.add_event("request_completed")
        return response

    @staticmethod
    def _validate_text(value: Any, field_name: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"{field_name} must be a string")
        if not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
