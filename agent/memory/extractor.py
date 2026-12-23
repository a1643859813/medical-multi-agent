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


_CLAUSE_SPLIT_RE = re.compile(r"[，,。；;！？!?\n]+")
_EXPLICIT_SELF_RE = re.compile(r"(?:我自己|本人|我(?!妈|母亲|爸|父亲|孩子|儿子|女儿|爱人|妻子|老婆|丈夫|老公|爷爷|奶奶|外公|外婆))")


def _split_clauses_with_subjects(text: str) -> list[tuple[str, str]]:
    """Split text into clauses and assign each clause its own health subject.

    Prevents multi-subject sentences like ``我对青霉素过敏，我妈有高血压`` from
    attributing self facts to ``family:mother``.
    """
    raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    if not raw_clauses:
        return [(text.strip(), detect_health_subject(text))]
    result: list[tuple[str, str]] = []
    current_subject = "self"
    for clause in raw_clauses:
        detected = detect_health_subject(clause)
        if detected != "self":
            current_subject = detected
        elif _EXPLICIT_SELF_RE.search(clause):
            current_subject = "self"
        result.append((clause, current_subject))
    return result


class CandidateExtractor:
    def extract(self, text: str) -> list[MemoryCandidate]:
        if not isinstance(text, str) or not text.strip():
            return []
        clauses = _split_clauses_with_subjects(text)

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
        deleted_keys: set[tuple[str, str]] = set()
        for clause, clause_subject in clauses:
            for pattern, slot_key in _DELETE_SLOT_CUES:
                if pattern.search(clause):
                    deleted_keys.add((clause_subject, slot_key))
                    out.append(
                        MemoryCandidate(
                            MemoryType.HEALTH_CONTEXT,
                            slot_key,
                            clause,
                            SourceType.USER_REPORTED,
                            Sensitivity.HIGH,
                            0.9,
                            requested_action=RequestedAction.DELETE,
                            subject_id=clause_subject,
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
                    subject_id="self",
                )
            )

        # Clause-scoped structured clinical slots via P0 deterministic extractor.
        grouped_facts: dict[tuple[str, str], list[str]] = {}
        grouped_importance: dict[str, float] = {}
        any_facts = False
        for clause, clause_subject in clauses:
            facts = extract_clinical_facts([ChatMessage(MessageRole.USER, clause)])
            for bucket, items in facts.items():
                mapped = _FACT_KEY_MAP.get(bucket)
                if not mapped or not items:
                    continue
                any_facts = True
                slot_key, importance = mapped
                if (clause_subject, slot_key) in deleted_keys:
                    continue
                grouped_facts.setdefault((clause_subject, slot_key), []).extend(items)
                grouped_importance[slot_key] = importance

        for (clause_subject, slot_key), items in grouped_facts.items():
            deduped = list(dict.fromkeys(items))
            out.append(
                MemoryCandidate(
                    MemoryType.HEALTH_CONTEXT,
                    slot_key,
                    "；".join(deduped),
                    SourceType.USER_REPORTED,
                    Sensitivity.HIGH,
                    grouped_importance[slot_key],
                    requested_action=action,
                    subject_id=clause_subject,
                )
            )

        # Fallback generic health slot when explicit medical keywords appear without a matched bucket.
        if not any_facts:
            for clause, clause_subject in clauses:
                if any(
                    k in clause for k in ("医生确诊", "医生诊断", "长期服用", "过敏", "过敏史")
                ) and (clause_subject, "allergy") not in deleted_keys:
                    out.append(
                        MemoryCandidate(
                            MemoryType.HEALTH_CONTEXT,
                            "user_reported_health",
                            clause,
                            SourceType.USER_REPORTED,
                            Sensitivity.HIGH,
                            0.8,
                            requested_action=action,
                            subject_id=clause_subject,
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
                    subject_id="self",
                )
            )
        return out
