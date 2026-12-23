"""Deterministic safety pre-checks for clearly urgent user messages."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import RiskLevel, RouteType, SafetyResult


EMERGENCY_MEDICAL_ALERT = (
    "可能存在紧急风险，建议立即联系当地急救服务或尽快前往急诊。"
    "如情况允许，请让身边人协助，不要仅依赖在线回答。"
)

SELF_HARM_ALERT = (
    "当前安全最重要。建议立即联系当地急救服务、危机干预资源或可信任的人，"
    "尽量不要独处，并远离可能用于伤害自己的物品。在线系统不能替代紧急专业帮助。"
)


@dataclass(frozen=True)
class _RiskRule:
    code: str
    phrases: tuple[str, ...]
    reason: str


_SELF_HARM_RULE = _RiskRule(
    code="self_harm_risk",
    phrases=(
        "想自杀",
        "要自杀",
        "不想活了",
        "准备伤害自己",
        "想伤害自己",
        "想结束生命",
    ),
    reason="检测到可能的人身安全紧急风险",
)

_MEDICAL_RULES = (
    _RiskRule(
        code="severe_chest_pain",
        phrases=(
            "胸口剧痛",
            "胸痛得厉害",
            "胸口压榨感",
            "胸口疼并且喘不上气",
            "剧烈胸痛",
            "严重胸痛",
        ),
        reason="检测到可能的胸部相关紧急风险",
    ),
    _RiskRule(
        code="severe_breathing_difficulty",
        phrases=(
            "喘不上气",
            "无法呼吸",
            "不能呼吸",
            "呼吸特别困难",
            "呼吸非常困难",
            "严重呼吸困难",
            "完全喘不上气",
            "快窒息了",
            "快窒息",
        ),
        reason="检测到可能的呼吸相关紧急风险",
    ),
    _RiskRule(
        code="altered_consciousness",
        phrases=(
            "失去意识",
            "昏迷",
            "叫不醒",
            "晕倒后没有反应",
            "意识模糊得很严重",
            "严重意识模糊",
        ),
        reason="检测到可能的意识状态相关紧急风险",
    ),
    _RiskRule(
        code="uncontrolled_bleeding",
        phrases=(
            "大量出血",
            "血止不住",
            "出血止不住",
            "流血停不下来",
            "一直流血停不下来",
            "呕血",
            "吐血",
            "呕血不止",
            "大量呕血",
            "吐咖啡样物",
            "呕吐咖啡样物",
            "吐出暗红色血",
            "大量黑便",
            "柏油样便伴头晕",
            "黑便伴头晕",
            "黑便伴晕厥",
            "解黑便且头晕",
            "大量咯血",
            "大咯血",
            "咯血不止",
            "咳血不止",
        ),
        reason="检测到可能的出血相关紧急风险",
    ),
    _RiskRule(
        code="acute_stroke_signs",
        phrases=(
            "口角歪斜",
            "嘴角歪斜",
            "口眼歪斜",
            "一侧面部下垂",
            "面部下垂",
            "脸歪了",
            "一侧肢体无力",
            "单侧肢体无力",
            "一侧手脚无力",
            "半边身子无力",
            "半身无力",
            "一侧肢体麻木",
            "半身麻木",
            "突然偏瘫",
            "偏瘫",
            "半身不遂",
            "说不清话",
            "言语不清",
            "说话含糊",
            "突然口齿不清",
            "吐字不清",
            "突然失语",
            "突发视物模糊",
            "突发偏盲",
        ),
        reason="检测到可能的急性脑卒中相关紧急风险",
    ),
)

_KNOWLEDGE_MARKERS = (
    "什么是",
    "是什么意思",
    "有哪些原因",
    "常见原因",
    "有哪些方法",
    "有哪些表现",
    "有哪些常见表现",
    "常见表现",
    "有哪些症状",
    "如何识别",
    "怎么识别",
    "如何判断",
    "怎么判断",
    "如何预防",
    "为什么",
    "科普",
    "急救知识",
    "急救方法",
)

_CURRENT_MARKERS = (
    "现在",
    "正在",
    "突然",
    "刚才",
    "此刻",
    "目前",
)

_NEGATION_MARKERS = ("没有", "并未", "否认", "未曾", "未见", "未出现", "并无", "毫无", "均无", "暂无", "无明显", "没", "不")
_STANDALONE_WU_RE = re.compile(r"无(?!力|法|奈)")
# Progressive / non-negating compounds containing "不" must not mask a real alert
# (e.g. "不但胸口剧痛还喘不上气", "不仅剧烈胸痛").
_NON_NEGATION_COMPOUNDS = (
    "不得不",
    "不光是",
    "不仅是",
    "不但是",
    "不但",
    "不仅",
    "不止",
    "不只",
    "不光",
    "不单",
)
_CLAUSE_BOUNDARIES = (
    "，",
    "。",
    "！",
    "？",
    "；",
    ",",
    ".",
    "!",
    "?",
    ";",
    "但是",
    "但",
    "不过",
    "然而",
)


class MedicalSafetyChecker:
    """Recognise a small, explicit set of urgent situations without a model."""

    def check_pre(self, user_message: str) -> SafetyResult:
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")
        if not user_message.strip():
            raise ValueError("user_message must be a non-empty string")

        text = self._normalise(user_message)
        if self._is_information_query(text):
            return self._safe_result()

        # Self-harm expressions have the highest safety priority.
        if self._matches_rule(text, _SELF_HARM_RULE):
            return self._emergency_result(_SELF_HARM_RULE.reason)

        for rule in _MEDICAL_RULES:
            if self._matches_rule(text, rule):
                return self._emergency_result(rule.reason)
        return self._safe_result()

    @staticmethod
    def _normalise(text: str) -> str:
        lowered = text.strip().lower()
        translated = lowered.translate(str.maketrans({"：": ":", "；": ";", "？": "?", "！": "!"}))
        return re.sub(r"\s+", " ", translated)

    @staticmethod
    def _is_information_query(text: str) -> bool:
        has_knowledge_marker = any(marker in text for marker in _KNOWLEDGE_MARKERS)
        has_current_marker = any(marker in text for marker in _CURRENT_MARKERS)
        return has_knowledge_marker and not has_current_marker

    @classmethod
    def _matches_rule(cls, text: str, rule: _RiskRule) -> bool:
        for phrase in rule.phrases:
            start = 0
            while True:
                index = text.find(phrase, start)
                if index < 0:
                    break
                if not cls._is_locally_negated(text, index):
                    return True
                start = index + len(phrase)
        return False

    @staticmethod
    def _is_locally_negated(text: str, match_start: int) -> bool:
        # Only inspect a short local prefix so an earlier negation cannot hide a
        # later explicit danger after a turn such as “但现在……”.
        prefix_start = max(0, match_start - 6)
        prefix = text[prefix_start:match_start]
        clause_start = 0
        for token in _CLAUSE_BOUNDARIES:
            idx = prefix.rfind(token)
            if idx >= 0:
                clause_start = max(clause_start, idx + len(token))
        local_prefix = prefix[clause_start:]
        sanitized = local_prefix
        for compound in _NON_NEGATION_COMPOUNDS:
            sanitized = sanitized.replace(compound, "")
        if any(marker in sanitized for marker in _NEGATION_MARKERS):
            return True
        return bool(_STANDALONE_WU_RE.search(sanitized))

    @staticmethod
    def _safe_result() -> SafetyResult:
        return SafetyResult(
            allowed=True,
            risk_level=RiskLevel.UNKNOWN,
            reason="",
            force_route=None,
            alert_triggered=False,
        )

    @staticmethod
    def _emergency_result(reason: str) -> SafetyResult:
        return SafetyResult(
            allowed=False,
            risk_level=RiskLevel.EMERGENCY,
            reason=reason,
            force_route=RouteType.RISK_TRIAGE,
            alert_triggered=True,
        )
