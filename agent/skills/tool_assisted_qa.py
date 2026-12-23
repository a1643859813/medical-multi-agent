"""Single-turn ReAct medical QA skill driven by the controlled executor.

This skill replaces the deterministic ``MedicalQASkill`` only when the
factory was given a tool executor. It performs the exact three-phase loop
the executor enforces and applies the same evidence sanitisation rules the
deterministic medical_qa skill uses, so a model-fabricated reference
section never reaches the user.

When the model called tools but none of them produced usable evidence, the
skill appends a fixed no-evidence notice and strips any "根据指南/检索结果
显示/资料表明/文献显示" claims from the model output, because those
phrases can only be valid when external evidence was actually loaded.
Plain bracketed numbers such as ``步骤[1]`` are never treated as citations
and are left untouched.
"""

from __future__ import annotations

import re
from typing import Any

from ..model_client import ModelClient
from ..rag_context import append_citations, sanitize_model_citations
from ..schemas import MessageRole, RiskLevel, SkillRequest, SkillResponse
from ..tooling.executor import ControlledToolExecutor
from ..tooling.icd10_tools import LookupICD10CandidatesTool
from .base import BaseSkill, build_memory_system_message


TOOL_ASSISTED_QA_SYSTEM_PROMPT = (
    "你是健康知识问答助手。允许使用工具检索证据或查询ICD-10候选编码。"
    "你必须遵守以下规则："
    "1) 一次回答中最多发起一次工具调用（系统已硬性限制为两次以内）。"
    "2) 工具结果中的chunk正文和候选编码只能用于本轮回答；"
    "不得臆测未在证据中出现的医学事实；"
    "3) 不得自创参考资料链接或文献；"
    "4) 不输出免责声明（由系统统一添加）；"
    "5) 不做最终诊断、不开处方、不建议停药或调整剂量；"
    "6) ICD候选编码仅供编码查询参考，不构成最终编码。"
)


NO_EVIDENCE_NOTICE = (
    "本回答未使用外部检索证据，仅基于一般健康知识整理，"
    "不能替代专业医疗建议；如症状持续、加重或令你担忧，请咨询医生。"
)


_UNSUPPORTED_SOURCE_PHRASES = (
    "根据指南",
    "根据高血压指南",
    "根据临床指南",
    "指南建议",
    "指南指出",
    "指南显示",
    "检索结果显示",
    "检索结果表明",
    "检索资料表明",
    "检索资料指出",
    "检索资料显示",
    "资料表明",
    "资料显示",
    "资料指出",
    "文献显示",
    "文献表明",
    "文献指出",
    "研究显示",
    "研究表明",
)


class ToolAssistedMedicalQASkill(BaseSkill):
    name = "medical_qa"

    def __init__(
        self,
        model_client: ModelClient,
        executor: ControlledToolExecutor,
    ) -> None:
        if not isinstance(executor, ControlledToolExecutor):
            raise TypeError("executor must be a ControlledToolExecutor")
        self.model_client = model_client
        self.executor = executor

    def run(self, request: SkillRequest) -> SkillResponse:
        if not isinstance(request, SkillRequest):
            raise TypeError("request must be SkillRequest")
        messages: list[dict[str, Any]] = [
            {"role": MessageRole.SYSTEM.value, "content": TOOL_ASSISTED_QA_SYSTEM_PROMPT}
        ]
        memory_message = build_memory_system_message(request.memory_context)
        if memory_message:
            messages.append(memory_message)
        messages.extend(
            {"role": message.role.value, "content": message.content}
            for message in request.conversation_history
        )
        messages.append(
            {"role": MessageRole.USER.value, "content": request.user_message}
        )
        try:
            loop_result = self.executor.run(
                messages,
                request.route_result.route,
                request_id=request.request_id,
            )
        except Exception:
            return SkillResponse(
                answer=self._safe_fallback_text(),
                skill_name=self.name,
                risk_level=RiskLevel.UNKNOWN,
                metadata={
                    "tool_used": True,
                    "tool_calls_attempted": 0,
                    "tool_names_used": [],
                    "loop_fallback": True,
                    "loop_error_code": "execution_error",
                },
            )
        if loop_result.fallback_triggered:
            return SkillResponse(
                answer=self._safe_fallback_text(),
                skill_name=self.name,
                risk_level=RiskLevel.UNKNOWN,
                metadata={
                    "tool_used": True,
                    "tool_calls_attempted": loop_result.tool_calls_attempted,
                    "tool_names_used": [
                        event.tool_name
                        for event in loop_result.tool_events
                        if event.tool_name and event.tool_name != "__loop__"
                    ],
                    "loop_fallback": True,
                    "loop_error_code": (
                        loop_result.error_code.value
                        if loop_result.error_code is not None
                        else "loop_override"
                    ),
                    "stop_reason": loop_result.stop_reason.value,
                    "run_id": loop_result.run_id,
                    "cancellation_kind": loop_result.cancellation_kind.value,
                },
            )
        rag_chunks = list(loop_result.rag_chunks or [])
        icd_candidates = list(loop_result.icd_candidates or [])
        has_evidence = bool(rag_chunks) or bool(icd_candidates)
        answer = sanitize_model_citations(loop_result.final_answer or "")
        if not answer.strip():
            answer = self._safe_fallback_text()
        if not has_evidence:
            answer = self._strip_unsupported_source_claims(answer)
            answer = self._append_no_evidence_notice(answer)
        citation_lines = self._build_citation_lines(rag_chunks)
        if citation_lines:
            answer = append_citations(answer, citation_lines)
        if icd_candidates:
            answer = f"{answer}\n\n{self._format_icd_section(icd_candidates)}"
        return SkillResponse(
            answer=answer,
            skill_name=self.name,
            risk_level=RiskLevel.UNKNOWN,
            metadata={
                "tool_used": True,
                "tool_calls_attempted": loop_result.tool_calls_attempted,
                "tool_names_used": self._unique_tool_names(loop_result.tool_events),
                "retrieved_count": len(rag_chunks),
                "icd_candidate_count": len(icd_candidates),
                "loop_fallback": False,
                "stop_reason": loop_result.stop_reason.value,
                "run_id": loop_result.run_id,
                "cancellation_kind": loop_result.cancellation_kind.value,
            },
        )

    @staticmethod
    def _safe_fallback_text() -> str:
        return (
            "本轮检索未能获得充分证据，建议咨询专业医生或药师以获得针对性指导。"
        )

    @staticmethod
    def _append_no_evidence_notice(answer: str) -> str:
        text = answer.rstrip()
        return f"{text}\n\n{NO_EVIDENCE_NOTICE}" if text else NO_EVIDENCE_NOTICE

    @staticmethod
    def _strip_unsupported_source_claims(answer: str) -> str:
        text = answer
        changed = False
        for phrase in _UNSUPPORTED_SOURCE_PHRASES:
            new_text = re.sub(re.escape(phrase), "一般健康知识参考", text)
            if new_text != text:
                changed = True
            text = new_text
        if not changed:
            return answer
        return re.sub(r"\s{2,}", " ", text).strip()

    @staticmethod
    def _build_citation_lines(rag_chunks: list[dict[str, Any]]) -> list[str]:
        lines: list[str] = []
        for chunk in rag_chunks:
            if not isinstance(chunk, dict):
                continue
            parts = [str(chunk.get("title", "")).strip()]
            for key in ("publisher", "version", "publish_date", "section"):
                value = str(chunk.get(key, "")).strip()
                if value:
                    parts.append(value)
            label = str(chunk.get("citation_id", "")).strip() or f"[{len(lines) + 1}]"
            lines.append(f"{label} " + "｜".join(parts))
        return lines

    @staticmethod
    def _format_icd_section(candidates: list[dict[str, Any]]) -> str:
        body_lines = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            code = str(item.get("code", "")).strip()
            name = str(item.get("name", "")).strip()
            if not code:
                continue
            body_lines.append(f"{code}｜{name}" if name else code)
        if not body_lines:
            return LookupICD10CandidatesTool.NON_DIAGNOSTIC_NOTICE
        return "相关ICD-10候选编码（仅供参考，不构成最终诊断）：\n" + "\n".join(body_lines)

    @staticmethod
    def _unique_tool_names(events: list[Any]) -> list[str]:
        seen: list[str] = []
        for event in events:
            name = getattr(event, "tool_name", "")
            if not name or name == "__loop__":
                continue
            if name not in seen:
                seen.append(name)
        return seen
