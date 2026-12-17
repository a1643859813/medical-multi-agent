"""End-to-end multimodal pipeline bridging VLM extraction, cross-modal guard, and orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.schemas import (
    DEFAULT_MEDICAL_DISCLAIMER,
    AgentResponse,
    ChatMessage,
    MessageRole,
    RiskLevel,
    RouteType,
    TraceInfo,
)

from .consistency_guard import CrossModalConsistencyGuard
from .schemas import CrossModalAssessment
from .vlm_client import VLMClient

MULTIMODAL_DISCLAIMER = (
    "图像识别与本回答仅供健康整理参考，不能替代医生阅片、诊断和治疗建议。请以原始化验单、药盒说明及医生意见为准。"
)

_RISK_RANK = {
    RiskLevel.UNKNOWN: 0,
    RiskLevel.LOW: 1,
    RiskLevel.MEDIUM: 2,
    RiskLevel.HIGH: 3,
    RiskLevel.EMERGENCY: 4,
}


@dataclass(frozen=True)
class MultimodalResult:
    agent_response: AgentResponse
    assessment: CrossModalAssessment


class MultimodalMedicalPipeline:
    """Coordinates VLM perception, deterministic cross-modal safety, and existing orchestrator."""

    def __init__(
        self,
        vlm_client: VLMClient,
        orchestrator: Any,
        *,
        consistency_guard: CrossModalConsistencyGuard | None = None,
    ) -> None:
        self.vlm_client = vlm_client
        self.orchestrator = orchestrator
        self.consistency_guard = consistency_guard or CrossModalConsistencyGuard()

    def handle(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: str,
        image_base64: str,
        image_mime: str,
        request_id: str | None = None,
    ) -> MultimodalResult:
        history: list[ChatMessage] = []
        session_store = getattr(self.orchestrator, "session_store", None)
        if session_store is not None:
            try:
                history = list(session_store.get_messages(user_id, session_id))
            except Exception:
                history = []

        extraction = self.vlm_client.extract(
            image_base64=image_base64,
            image_mime=image_mime,
            user_message=user_message,
        )
        assessment = self.consistency_guard.evaluate(
            extraction,
            user_message,
            history=history,
        )

        # Short-circuit on unreadable image or critical clinical value emergency.
        if assessment.block_downstream and assessment.forced_answer:
            risk = assessment.risk_override or RiskLevel.UNKNOWN
            route = (
                RouteType.RISK_TRIAGE
                if risk is RiskLevel.EMERGENCY
                else RouteType.FALLBACK
            )
            trace = TraceInfo(
                request_id=request_id or "",
                events=["vlm_extracted", "cross_modal_short_circuit"],
            )
            response = AgentResponse(
                answer=assessment.forced_answer,
                session_id=session_id,
                route=route,
                risk_level=risk,
                disclaimer=MULTIMODAL_DISCLAIMER if risk is not RiskLevel.EMERGENCY else DEFAULT_MEDICAL_DISCLAIMER,
                follow_up_questions=(
                    []
                    if risk is RiskLevel.EMERGENCY
                    else ["如何拍出清晰可辨认的化验单或药盒照片？"]
                ),
                skill_name="multimodal_guard",
                trace=trace,
            )
            self._persist_safe_exchange(session_store, user_id, session_id, user_message, response.answer)
            return MultimodalResult(agent_response=response, assessment=assessment)

        # Enrich the orchestrator query with verified structured visual context.
        augmented_message = f"{user_message.strip()}\n\n{assessment.context_injection}"
        orch_response: AgentResponse = self.orchestrator.handle(
            user_id=user_id,
            session_id=session_id,
            user_message=augmented_message,
            request_id=request_id,
        )

        # Prepend deterministic conflict banners so downstream LLM can never omit a safety warning.
        final_answer = orch_response.answer
        if assessment.conflicts:
            banner_lines = [
                f"> **⚠ {c.title}**：{c.detail}"
                for c in assessment.conflicts
            ]
            banner = "\n".join(banner_lines)
            if banner_lines[0] not in final_answer:
                final_answer = f"{banner}\n\n{final_answer}"

        # Never downgrade risk_level below the deterministic cross-modal assessment.
        final_risk = orch_response.risk_level
        if assessment.risk_override is not None and (
            _RISK_RANK[assessment.risk_override] > _RISK_RANK[final_risk]
        ):
            final_risk = assessment.risk_override

        merged = AgentResponse(
            answer=final_answer,
            session_id=orch_response.session_id,
            route=orch_response.route,
            risk_level=final_risk,
            disclaimer=MULTIMODAL_DISCLAIMER,
            follow_up_questions=list(orch_response.follow_up_questions),
            skill_name=orch_response.skill_name,
            trace=orch_response.trace,
        )
        return MultimodalResult(agent_response=merged, assessment=assessment)

    @staticmethod
    def _persist_safe_exchange(
        session_store: Any,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_answer: str,
    ) -> None:
        if session_store is None:
            return
        try:
            session_store.append_message(
                user_id, session_id, ChatMessage(MessageRole.USER, f"[上传图片] {user_message}")
            )
            session_store.append_message(
                user_id, session_id, ChatMessage(MessageRole.ASSISTANT, assistant_answer)
            )
        except Exception:
            pass
