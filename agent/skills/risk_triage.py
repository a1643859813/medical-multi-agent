"""Conservative non-emergency risk triage skill."""

from __future__ import annotations

from ..model_client import ModelClient
from ..schemas import RiskLevel, SkillRequest, SkillResponse
from .base import build_model_messages, safe_skill_metadata


RISK_TRIAGE_SYSTEM_PROMPT = (
    "你是医疗风险信息整理助手，不下诊断，也不宣布已经排除急症。根据已有信息说明不确定性，"
    "区分立即急救、尽快就医和继续观察；信息不足时主动追问，不能让在线回答延误线下就医。"
    "明显紧急风险已由独立安全预检查处理，你不得降低其优先级。"
    "最终免责声明由系统统一添加，请不要重复输出。"
)

EMPTY_TRIAGE_REPLY = (
    "当前信息不足以判断风险程度。请补充症状开始时间、持续或加重情况、严重程度及伴随表现；"
    "如情况明显恶化，请及时线下就医。"
)
HIGH_EMPTY_TRIAGE_REPLY = (
    "现有描述提示症状正在加重或明显影响身体状态，建议尽快线下就医评估；"
    "如出现呼吸困难、严重胸痛、意识障碍或大量出血，请立即联系当地急救服务。"
)
HIGH_TRIAGE_ADVICE = "根据当前描述，建议尽快线下就医评估。"

_HIGH_TERMS = (
    "越来越严重", "越来越重", "持续加重", "反复发作并加重", "剧烈疼痛",
    "高烧一直不退", "无法正常进食", "明显脱水", "快速恶化",
)
_MEDIUM_TERMS = (
    "要不要去医院", "需要去医院吗", "需要看医生吗", "要不要看医生", "需要挂急诊吗",
    "严重吗", "危险吗", "会不会有危险", "是否需要检查", "需要检查吗",
)
_FOLLOW_UP_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("今天", "昨天", "前天", "最近", "开始", "小时", "天前", "周前", "月前"), "症状最早是什么时候开始的？"),
    (("持续", "反复", "加重", "越来越", "恶化", "每次", "总是"), "症状是持续存在、反复出现，还是正在加重？"),
    (("轻微", "严重", "剧烈", "程度", "影响", "评分", "无法"), "当前严重程度如何，是否影响进食、睡眠或日常活动？"),
    (("伴随", "发热", "恶心", "呕吐", "胸闷", "头晕", "咳嗽", "腹泻"), "是否还有发热、胸闷、呕吐、头晕等伴随症状？"),
    (("岁", "年龄", "既往", "病史", "慢性病"), "年龄是多少，是否有重要既往病史？"),
)


def determine_risk_level(user_message: str) -> RiskLevel:
    text = user_message.strip().lower()
    if any(term in text for term in _HIGH_TERMS):
        return RiskLevel.HIGH
    if any(term in text for term in _MEDIUM_TERMS):
        return RiskLevel.MEDIUM
    return RiskLevel.UNKNOWN


def triage_follow_up_questions(user_message: str) -> list[str]:
    text = user_message.strip().lower()
    missing = [
        question
        for markers, question in _FOLLOW_UP_RULES
        if not any(marker in text for marker in markers)
    ]
    return missing[:4]


class RiskTriageSkill:
    name = "risk_triage"

    def __init__(self, model_client: ModelClient) -> None:
        self.model_client = model_client

    def run(self, request: SkillRequest) -> SkillResponse:
        messages = build_model_messages(RISK_TRIAGE_SYSTEM_PROMPT, request)
        risk_level = determine_risk_level(request.user_message)
        reply = self.model_client.chat(messages)
        answer = reply.content.strip() if reply.content else ""
        if not answer:
            answer = HIGH_EMPTY_TRIAGE_REPLY if risk_level is RiskLevel.HIGH else EMPTY_TRIAGE_REPLY
        elif risk_level is RiskLevel.HIGH and "就医" not in answer:
            answer = f"{answer}\n{HIGH_TRIAGE_ADVICE}"
        return SkillResponse(
            answer=answer,
            skill_name=self.name,
            risk_level=risk_level,
            follow_up_questions=triage_follow_up_questions(request.user_message),
            metadata=safe_skill_metadata(self.model_client, request),
        )
