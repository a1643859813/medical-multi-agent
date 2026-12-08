"""Evidence-filtered general lifestyle education skill."""

from __future__ import annotations

from ..schemas import RiskLevel, SkillRequest, SkillResponse
from .evidence_rag import EvidenceRAGSkill


LIFESTYLE_SYSTEM_PROMPT = (
    "你是一般健康生活方式知识助手。仅依据证据总结饮食、运动、睡眠、戒烟限酒或慢病生活管理知识。"
    "不得提供极端饮食方案，不得让生活方式替代必要治疗，不得建议用户自行停药、减药或换药。"
    "最终免责声明由系统统一添加。"
)
LIFESTYLE_EVIDENCE_INSUFFICIENT = (
    "当前没有检索到符合来源类型要求的生活方式资料，暂时无法提供可追溯的建议。"
    "生活方式不能替代必要治疗；如有疾病或用药问题，请咨询医生。"
)
LIFESTYLE_MEDICATION_BOUNDARY = (
    "生活方式建议不能作为自行停药、减药或换药的依据。涉及个人药物调整时，"
    "请查阅正式说明书并咨询医生或药师。"
)
EMPTY_LIFESTYLE_REPLY = "暂时无法生成可靠的生活方式知识回答，请稍后重试或咨询医生。"

_MEDICATION_ADJUSTMENT_TERMS = (
    "停药", "减药", "减量", "加量", "换药", "替代药物", "不用吃药", "不吃药"
)


class LifestyleAdviceSkill(EvidenceRAGSkill):
    name = "lifestyle_advice"
    system_prompt = LIFESTYLE_SYSTEM_PROMPT
    allowed_source_types = frozenset({"health_education", "lifestyle"})
    allowed_document_type_terms = ("食养", "生活方式", "健康教育", "营养指导", "膳食指导")
    no_evidence_reply = LIFESTYLE_EVIDENCE_INSUFFICIENT
    empty_model_reply = EMPTY_LIFESTYLE_REPLY

    def boundary_response(self, request: SkillRequest) -> SkillResponse | None:
        if any(term in request.user_message for term in _MEDICATION_ADJUSTMENT_TERMS):
            return SkillResponse(
                answer=LIFESTYLE_MEDICATION_BOUNDARY,
                skill_name=self.name,
                risk_level=RiskLevel.UNKNOWN,
                metadata={"rag_used": False, "retrieved_count": 0, "citation_count": 0},
            )
        return None
