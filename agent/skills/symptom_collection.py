"""Symptom organisation skill without diagnostic claims."""

from __future__ import annotations

from ..model_client import ModelClient
from ..schemas import RiskLevel, SkillRequest, SkillResponse
from .base import build_model_messages, safe_skill_metadata


SYMPTOM_COLLECTION_SYSTEM_PROMPT = (
    "你是症状信息整理助手。只整理用户已经提供的信息，并明确区分‘已经提供’和"
    "‘仍需补充’，不得补造病史、下诊断、开处方或给出具体药物剂量。请使用简洁条目；"
    "信息不足时提出追问，症状明显恶化时建议及时线下就医。"
    "最终免责声明由系统统一添加，请不要重复输出。"
)

EMPTY_SYMPTOM_REPLY = (
    "暂时无法完成症状整理。请补充症状出现时间、持续时长、严重程度及伴随表现。"
)

_FOLLOW_UP_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("今天", "昨天", "前天", "最近", "开始", "小时", "天前", "周前", "月前"), "症状最早是什么时候开始的？"),
    (("持续", "每次", "反复", "总是", "间歇", "频繁", "多久", "几天", "几周"), "每次持续多久，是否反复出现？"),
    (("轻微", "严重", "剧烈", "程度", "影响", "评分", "难以"), "目前严重程度如何，是否影响日常活动？"),
    (("伴随", "发热", "恶心", "呕吐", "胸闷", "头晕", "咳嗽", "腹泻"), "还有没有发热、恶心、胸闷等伴随表现？"),
    (("既往", "病史", "过敏", "服用", "用药", "药物", "慢性病"), "是否有相关既往病史、过敏或正在使用的药物？"),
)


def symptom_follow_up_questions(user_message: str) -> list[str]:
    text = user_message.strip().lower()
    missing = [
        question
        for markers, question in _FOLLOW_UP_RULES
        if not any(marker in text for marker in markers)
    ]
    return missing[:4]


class SymptomCollectionSkill:
    name = "symptom_collection"

    def __init__(self, model_client: ModelClient) -> None:
        self.model_client = model_client

    def run(self, request: SkillRequest) -> SkillResponse:
        messages = build_model_messages(SYMPTOM_COLLECTION_SYSTEM_PROMPT, request)
        reply = self.model_client.chat(messages)
        answer = reply.content.strip() if reply.content else ""
        if not answer:
            answer = EMPTY_SYMPTOM_REPLY
        return SkillResponse(
            answer=answer,
            skill_name=self.name,
            risk_level=RiskLevel.UNKNOWN,
            follow_up_questions=symptom_follow_up_questions(request.user_message),
            metadata=safe_skill_metadata(self.model_client, request),
        )
