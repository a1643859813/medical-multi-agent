"""Evidence-filtered clinical guideline information skill."""

from __future__ import annotations

from .evidence_rag import EvidenceRAGSkill


CLINICAL_GUIDELINE_SYSTEM_PROMPT = (
    "你是临床指南资料摘要助手。只总结检索证据中的一般指南信息，并说明指南名称、"
    "发布机构、版本或日期及相关章节。不得根据指南为当前用户制定个体诊断、处方或治疗方案，"
    "也不得把测试资料称为权威指南。最终免责声明由系统统一添加。"
)
GUIDELINE_EVIDENCE_INSUFFICIENT = (
    "当前没有检索到符合来源类型要求的临床指南资料，无法提供可追溯的指南摘要。"
    "请核对资料库或咨询专业医生；这里不据此制定个体诊疗方案。"
)
EMPTY_GUIDELINE_REPLY = "暂时无法生成可靠的指南资料摘要，请核对资料库后重试。"


class ClinicalGuidelineSkill(EvidenceRAGSkill):
    name = "clinical_guideline"
    system_prompt = CLINICAL_GUIDELINE_SYSTEM_PROMPT
    allowed_source_types = frozenset({"clinical_guideline"})
    allowed_document_type_terms = ("临床指南", "诊疗指南", "诊疗规范", "专家共识", "技术规范")
    no_evidence_reply = GUIDELINE_EVIDENCE_INSUFFICIENT
    empty_model_reply = EMPTY_GUIDELINE_REPLY
