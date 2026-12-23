"""Structured clinical memory candidate extraction with fine-grained slots and conflict updates.

Upgrades the legacy single-key ``user_reported_health`` extractor to emit
distinct, conflict-overwritable slots (``allergy``, ``chronic_condition``,
``medication``, ``vitals``, ``population``) by reusing P0's deterministic
``extract_clinical_facts`` while preserving strict explicit opt-in intent cues
and legacy compatibility.
"""

from __future__ import annotations

import re

from ..schemas import ChatMessage, MessageRole
from ..task_state import detect_health_subject
from .contracts import MemoryCandidate, MemoryType, RequestedAction, Sensitivity, SourceType
from .summarizer import extract_clinical_facts

_EXPLICIT_SAVE_CUES = (
    "请记住",
    "以后记住",
    "帮我保存",
    "帮我记住",
    "记一下",
    "以后回答时考虑",
    "更新一下",
    "帮我更新",
    "更正一下",
    "改为",
    "改成",
    "其实我",
)

_FORGET_ALL_RE = re.compile(r"(?:删除|清空|忘掉|忘记)(?:我)?(?:全部|所有)(?:的)?(?:记忆|记录|信息)")
_DELETE_SLOT_CUES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:其实|现在|已经|并不|没有|不过敏|不是过敏)[^，。！？；]{0,8}(?:不过敏|无过敏|没有过敏)|(?:删除|忘掉|清除)[^，。！？；]{0,6}过敏"), "allergy"),
    (re.compile(r"(?:已经停药|不再吃|不吃药了|停用了|(?:删除|忘掉|清除)[^，。！？；]{0,6}(?:用药|药物))"), "medication"),
    (re.compile(r"(?:删除|忘掉|清除)[^，。！？；]{0,6}(?:病史|慢病)"), "chronic_condition"),
    (re.compile(r"(?:删除|忘掉|清除)[^，。！？；]{0,6}(?:血压|血糖|体征)"), "vitals"),
)
_UPDATE_CUES = ("其实", "更正", "改为", "改成", "换成", "更新", "现在改")

_FACT_KEY_MAP: dict[str, tuple[str, float]] = {
    "allergy": ("allergy", 0.95),
    "chronic": ("chronic_condition", 0.90),
    "medication": ("medication", 0.90),
    "vitals": ("vitals", 0.75),
    "population": ("population", 0.85),
}


class CandidateExtractor:
    def extract(self, text: str) -> list[MemoryCandidate]:
        if not isinstance(text, str) or not text.strip():
            return []
        subject_id = detect_health_subject(text)

        if _FORGET_ALL_RE.search(text):
            return [
                MemoryCandidate(
                    MemoryType.HEALTH_CONTEXT,
                    "all",
                    "forget_all",
                    SourceType.USER_REPORTED,
                    Sensitivity.HIGH,
                    1.0,
                    requested_action=RequestedAction.FORGET_ALL,
                )
            ]

        out: list[MemoryCandidate] = []
        deleted_keys: set[str] = set()
        for pattern, slot_key in _DELETE_SLOT_CUES:
            if pattern.search(text):
                deleted_keys.add(slot_key)
                out.append(
                    MemoryCandidate(
                        MemoryType.HEALTH_CONTEXT,
                        slot_key,
                        text.strip(),
                        SourceType.USER_REPORTED,
                        Sensitivity.HIGH,
                        0.9,
                        requested_action=RequestedAction.DELETE,
                        subject_id=subject_id,
                    )
                )

        explicit = any(cue in text for cue in _EXPLICIT_SAVE_CUES)
        if not explicit:
            return out

        action = RequestedAction.UPDATE if any(c in text for c in _UPDATE_CUES) else RequestedAction.CREATE

        if "偏好" in text or "简洁" in text:
            out.append(
                MemoryCandidate(
                    MemoryType.PROFILE,
                    "response_preference",
                    text.strip(),
                    SourceType.USER_PREFERENCE,
                    Sensitivity.LOW,
                    0.5,
                    requested_action=action,
                )
            )

        # Fine-grained structured clinical slots via P0 deterministic extractor.
        facts = extract_clinical_facts([ChatMessage(MessageRole.USER, text)])
        for bucket, items in facts.items():
            mapped = _FACT_KEY_MAP.get(bucket)
            if not mapped or not items:
                continue
            slot_key, importance = mapped
            if slot_key in deleted_keys:
                continue
            out.append(
                MemoryCandidate(
                    MemoryType.HEALTH_CONTEXT,
                    slot_key,
                    "；".join(items),
                    SourceType.USER_REPORTED,
                    Sensitivity.HIGH,
                    importance,
                    requested_action=action,
                    subject_id=subject_id,
                )
            )

        # Fallback generic health slot when explicit medical keywords appear without a matched bucket.
        if not facts and any(
            k in text for k in ("医生确诊", "医生诊断", "长期服用", "过敏", "过敏史")
        ) and "allergy" not in deleted_keys:
            out.append(
                MemoryCandidate(
                    MemoryType.HEALTH_CONTEXT,
                    "user_reported_health",
                    text.strip(),
                    SourceType.USER_REPORTED,
                    Sensitivity.HIGH,
                    0.8,
                    requested_action=action,
                    subject_id=subject_id,
                )
            )

        if any(k in text for k in ("目标", "减重", "减盐", "改善睡眠")):
            out.append(
                MemoryCandidate(
                    MemoryType.GOAL,
                    "health_goal",
                    text.strip(),
                    SourceType.USER_GOAL,
                    Sensitivity.MEDIUM,
                    0.7,
                    requested_action=action,
                )
            )
        return out
