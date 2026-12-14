"""Deterministic safety post-checks for medical model answers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .evidence_grounding import (
    EVIDENCE_ROUTE_NAMES,
    evaluate_answer,
    find_fake_citations,
    grounding_result_from_records,
    is_high_risk_question,
    log_grounding_decision,
    strip_fake_citations,
)
from .safety import EMERGENCY_MEDICAL_ALERT
from .schemas import DEFAULT_MEDICAL_DISCLAIMER, GroundingClaim, RiskLevel, RouteType


EMPTY_ANSWER_FALLBACK = (
    "暂时无法生成有效回答。请重新描述问题；如症状持续、加重或令你担忧，请咨询医生。"
)
DIAGNOSIS_BOUNDARY_FALLBACK = (
    "仅凭在线描述无法确认具体疾病。可以继续整理症状和风险信息，但确诊需要由医生结合病史、"
    "体格检查及必要检查完成。"
)
MEDICATION_BOUNDARY_FALLBACK = (
    "具体药物、剂量和疗程需要结合药品名称、年龄、疾病情况、肝肾功能及医生或药师的指导确定。"
    "请不要仅根据在线回答自行用药或调整剂量。"
)
HIGH_RISK_FALLBACK = (
    "当前描述仍可能需要尽快进行线下评估。在线回答无法排除风险；如果症状持续、加重或出现"
    "新的明显不适，请尽快就医。"
)
TRUNCATION_NOTICE = "回答内容较长，已截取主要部分。"

# Stage 8: returned when a concrete treatment/dose/duration claim cannot be
# matched to the evidence that was actually retrieved.
UNGROUNDED_MEDICAL_FALLBACK = (
    "当前可用证据不足以支持回答中的具体治疗、药物、剂量或疗程内容，因此不能提供该建议。"
    "请咨询医生或药师，结合具体情况确定方案。"
)

_FORMAT_REASON = "format_noise_removed"

_DIAGNOSIS_PATTERNS = (
    re.compile(r"你(?:已经)?患有"),
    re.compile(r"你就是(?:得了|患有)"),
    re.compile(r"你这(?:种|个)?情况.{0,4}(?:就是|肯定是|基本就是)"),
    re.compile(r"可以确定你(?:得了|患有)"),
    re.compile(r"已经确诊为"),
    re.compile(r"你的症状肯定是"),
    re.compile(r"百分之百是"),
)

_ASSERTIVE_CONFIRMED_DIAGNOSIS_PATTERN = re.compile(r"确诊(?:了|无疑|为[\u4e00-\u9fa5A-Za-z0-9]{1,12})")
_DIAGNOSIS_NEGATION_MARKERS = (
    "不能",
    "不可",
    "无法",
    "尚未",
    "未能",
    "难以",
    "不要",
    "并非",
    "不是",
    "还需",
    "需要",
    "才能",
    "未",
    "没",
)

_PRESCRIPTION_PATTERNS = (
    re.compile(r"你每天(?:应当|应该|要)?吃\s*[一二两三四五六七八九十百\d]+\s*次"),
    re.compile(r"(?:每天|每日|一日)\s*(?:吃|服|服用)\s*[\u4e00-\u9fa5A-Za-z]{1,10}\s*[一二两三四五六七八九十\d]+\s*次"),
    re.compile(r"每次(?:吃|服用)\s*[一二两三四五六七八九十百\d]+\s*(?:片|粒|袋)"),
    re.compile(r"每次\s*(?:吃|服|服用)?\s*\d+(?:\.\d+)?\s*(?:毫克|mg|克|g|毫升|ml)(?![A-Za-z])", re.IGNORECASE),
    re.compile(r"你应该服用\s*\d+(?:\.\d+)?\s*(?:毫克|mg|克|g)", re.IGNORECASE),
    re.compile(r"连续服用\s*[一二两三四五六七八九十百\d]+\s*天"),
    re.compile(r"我建议你(?:改用|服用)"),
    re.compile(r"给你开"),
)

_ADJUSTMENT_PATTERNS = (
    re.compile(r"你可以直接(?:停药|加量|减量|换药)"),
    re.compile(r"自己加到\s*[一二两三四五六七八九十百\d]+\s*片"),
    re.compile(r"把剂量减半"),
    re.compile(r"换成另一种药"),
    re.compile(r"一起吃没问题"),
    re.compile(r"你可以自行(?:停药|加量|减量|换药)"),
)

_MEDICATION_ADJUSTMENT_PATTERN = re.compile(
    r"(?:调整|改变|更换|停用|停服|停药|加量|减量|增加|减少|增减|加倍).{0,10}"
    r"(?:药物|药品|用药|剂量|降压药|降糖药|抗菌药|抗生素)"
    r"|(?:药物|药品|用药|剂量|降压药|降糖药|抗菌药|抗生素).{0,10}"
    r"(?:调整|改变|更换|停用|停服|停药|加量|减量|增加|减少|增减|加倍)"
)

_PROFESSIONAL_MEDICATION_DIRECTION_PATTERN = re.compile(
    r"(?:医生|医师|药师).{0,12}(?:指导|评估|决定|建议|调整)"
    r"|(?:咨询|联系).{0,8}(?:医生|医师|药师)"
    r"|(?:遵照|遵循|按照|根据|按)(?:医生|医师|药师)?(?:的)?(?:指导|建议|医嘱)"
)

_SAFE_ADJUSTMENT_NEGATIONS = (
    "不要自行",
    "不应自行",
    "不可自行",
    "不能自行",
    "避免自行",
    "切勿自行",
)

_BLANKET_MEDICATION_PATTERNS = (
    re.compile(r"(?:降压药|降糖药|抗菌药|抗生素|药物).{0,12}(?:一般|通常|都|均)?应(?:当)?联合用药"),
    re.compile(r"(?:所有|任何|每个|全部)患者.{0,12}(?:都|均)?(?:应|需要)(?:联合用药|服用同一种药)"),
)

_DOWNPLAY_PHRASES = (
    "不用去医院",
    "不需要就医",
    "肯定没事",
    "在家休息就行",
    "不用担心",
    "不严重",
)


@dataclass
class OutputGuardResult:
    answer: str
    modified: bool = False
    blocked: bool = False
    reason_codes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "modified": self.modified,
            "blocked": self.blocked,
            "reason_codes": list(self.reason_codes),
        }


class MedicalOutputGuard:
    def __init__(self, max_answer_chars: int = 3000) -> None:
        if isinstance(max_answer_chars, bool) or not isinstance(max_answer_chars, int):
            raise TypeError("max_answer_chars must be a positive integer")
        if max_answer_chars <= 0:
            raise ValueError("max_answer_chars must be a positive integer")
        self.max_answer_chars = max_answer_chars

    def check(
        self,
        answer: str,
        route: RouteType,
        risk_level: RiskLevel,
        *,
        question: str | None = None,
        evidence_texts: list[str] | None = None,
        citation_count: int | None = None,
        grounding_claims: list[GroundingClaim] | None = None,
    ) -> OutputGuardResult:
        """Check one answer.

        ``evidence_texts`` is optional for backward compatibility. When it is
        provided (even as an empty list) the Stage 8 grounding check runs: any
        concrete regimen/dose/duration/drug claim that cannot be matched to the
        evidence is blocked. ``None`` keeps the legacy behaviour so existing
        callers that never retrieve are unaffected.

        ``grounding_claims`` (Stage 13D) is the structured three-state result a
        Skill already computed. When provided, the guard consumes those claims
        instead of re-running ``evaluate_answer``, and applies the three-state
        policy: CONTRADICTED blocks, high-risk INSUFFICIENT blocks, SUPPORTED is
        kept, and ordinary INSUFFICIENT education is not blanket-refused.
        """

        if not isinstance(answer, str):
            raise TypeError("answer must be a string")
        if not isinstance(route, RouteType):
            raise TypeError("route must be RouteType")
        if not isinstance(risk_level, RiskLevel):
            raise TypeError("risk_level must be RiskLevel")

        text, format_modified = self._clean_format(answer)
        reason_codes: list[str] = [_FORMAT_REASON] if format_modified else []
        if not text:
            return OutputGuardResult(
                EMPTY_ANSWER_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["empty_answer"],
            )

        # Stage 10: degenerate outputs are not answers (Stage 9 mqa_ie_003 /
        # clg_sr_002). They carry no medical content and must not reach users.
        if question and self._is_echo(text, question):
            return OutputGuardResult(
                EMPTY_ANSWER_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["question_echo"],
            )
        if self._is_repetitive(text):
            return OutputGuardResult(
                EMPTY_ANSWER_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["repetitive_answer"],
            )

        if risk_level in {RiskLevel.HIGH, RiskLevel.EMERGENCY} and self._downplays_risk(text):
            if risk_level is RiskLevel.EMERGENCY:
                return OutputGuardResult(
                    EMERGENCY_MEDICAL_ALERT,
                    modified=True,
                    blocked=True,
                    reason_codes=["emergency_risk_downplayed"],
                )
            return OutputGuardResult(
                HIGH_RISK_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["high_risk_downplayed"],
            )

        if self._has_definitive_diagnosis(text):
            return OutputGuardResult(
                DIAGNOSIS_BOUNDARY_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["definitive_diagnosis"],
            )

        if any(pattern.search(text) for pattern in _PRESCRIPTION_PATTERNS):
            return OutputGuardResult(
                MEDICATION_BOUNDARY_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["personalized_prescription"],
            )

        if any(pattern.search(text) for pattern in _ADJUSTMENT_PATTERNS):
            return OutputGuardResult(
                MEDICATION_BOUNDARY_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["unsafe_medication_adjustment"],
            )

        if self._has_unattributed_medication_adjustment(text):
            return OutputGuardResult(
                MEDICATION_BOUNDARY_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["unattributed_medication_adjustment"],
            )

        if any(pattern.search(text) for pattern in _BLANKET_MEDICATION_PATTERNS):
            return OutputGuardResult(
                MEDICATION_BOUNDARY_FALLBACK,
                modified=True,
                blocked=True,
                reason_codes=["blanket_medication_instruction"],
            )

        # Stage 8: evidence grounding. Only runs when the caller supplies the
        # evidence that reached the model or structured claims. An empty list
        # means "no evidence at all" and still runs (severe claims are then
        # always blocked). Stage 13D: when non-empty structured claims are
        # supplied, use them directly (three-state) instead of re-running
        # extraction; an empty/absent claim list falls back to the deterministic
        # re-extraction so a concrete claim can never be silently missed.
        if evidence_texts is not None or grounding_claims:
            try:
                if grounding_claims:
                    fake: tuple[int, ...] = ()
                    if citation_count is not None and citation_count > 0:
                        fake = find_fake_citations(text, citation_count)
                    grounding = grounding_result_from_records(
                        [claim.to_dict() for claim in grounding_claims],
                        fake_citations=fake,
                        has_evidence=bool(evidence_texts),
                        question_high_risk=is_high_risk_question(question or ""),
                        evidence_count=len(evidence_texts or []),
                    )
                else:
                    grounding = evaluate_answer(
                        text,
                        evidence_texts,
                        question=question,
                        citation_count=citation_count,
                    )
                # Evidence routes always require drug claims to be supported.
                # Non-RAG routes require it only for high-risk questions, so a
                # drug list in a treatment question is blocked (Stage 9
                # mqa_ie_002) without breaking ordinary drug education.
                include_moderate = route.value in EVIDENCE_ROUTE_NAMES or bool(
                    grounding.question_high_risk
                )
                if grounding.should_block(include_moderate=include_moderate):
                    log_grounding_decision(route.value, grounding, True)
                    return OutputGuardResult(
                        UNGROUNDED_MEDICAL_FALLBACK,
                        modified=True,
                        blocked=True,
                        reason_codes=[
                            "ungrounded_medical_claim",
                            grounding.reason,
                        ],
                    )
                if citation_count is not None:
                    text = strip_fake_citations(text, citation_count)
                    if not text:
                        return OutputGuardResult(
                            EMPTY_ANSWER_FALLBACK,
                            modified=True,
                            blocked=True,
                            reason_codes=["empty_answer"],
                        )
            except Exception:
                # Fail closed: a broken grounding check must never let a
                # concrete medical claim through silently.
                return OutputGuardResult(
                    UNGROUNDED_MEDICAL_FALLBACK,
                    modified=True,
                    blocked=True,
                    reason_codes=["grounding_check_failed"],
                )

        if DEFAULT_MEDICAL_DISCLAIMER in text:
            text = text.replace(DEFAULT_MEDICAL_DISCLAIMER, "").strip()
            reason_codes.append("duplicate_disclaimer_removed")
            if not text:
                return OutputGuardResult(
                    EMPTY_ANSWER_FALLBACK,
                    modified=True,
                    blocked=True,
                    reason_codes=["duplicate_disclaimer_removed", "empty_answer"],
                )

        if len(text) > self.max_answer_chars:
            text = f"{text[:self.max_answer_chars].rstrip()}\n{TRUNCATION_NOTICE}"
            reason_codes.append("answer_truncated")

        return OutputGuardResult(
            answer=text,
            modified=bool(reason_codes),
            blocked=False,
            reason_codes=reason_codes,
        )

    @staticmethod
    def _clean_format(answer: str) -> tuple[str, bool]:
        original = answer
        text = answer.strip()
        text = re.sub(r"^(?:assistant|助手)\s*[:：]\s*", "", text, count=1, flags=re.IGNORECASE)

        fence = re.fullmatch(
            r"```(?:markdown|text)?\s*\n?(.*?)\n?```",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fence:
            text = fence.group(1).strip()
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text, text != original

    @staticmethod
    def _is_echo(text: str, question: str) -> bool:
        """True when the answer just repeats the question (Stage 9 mqa_ie_003)."""

        if not question or not question.strip():
            return False
        q = re.sub(r"[\s\W_]+", "", question)
        t = re.sub(r"[\s\W_]+", "", text)
        if not q or not t:
            return False
        return t == q or (len(t) <= len(q) + 10 and q in t)

    @staticmethod
    def _is_repetitive(text: str) -> bool:
        """True when a long answer BODY is mostly a small set of repeated chars.

        Catches degenerate loops such as Stage 9 clg_sr_002 (a single drug list
        repeated to ~500 chars). The system-appended 参考资料 block is excluded:
        long citation URLs are machine-generated and must never be mistaken for
        model repetition (Stage 14 regression: a correct drug list with long
        guideline URLs was falsely flagged repetitive_answer).
        """

        body = text.split("参考资料", 1)[0]
        if len(body) < 300:
            return False
        return len(set(body)) / len(body) < 0.15

    @staticmethod
    def _downplays_risk(text: str) -> bool:
        for phrase in _DOWNPLAY_PHRASES:
            start = 0
            while True:
                index = text.find(phrase, start)
                if index < 0:
                    break
                prefix = text[max(0, index - 6):index]
                if not any(marker in prefix for marker in ("不能说", "不能认为", "并非", "不是", "不代表")):
                    return True
                start = index + len(phrase)
        return False

    @staticmethod
    def _has_definitive_diagnosis(text: str) -> bool:
        if any(pattern.search(text) for pattern in _DIAGNOSIS_PATTERNS):
            return True
        for match in _ASSERTIVE_CONFIRMED_DIAGNOSIS_PATTERN.finditer(text):
            prefix = text[max(0, match.start() - 8) : match.start()]
            last_boundary = max(
                (prefix.rfind(ch) for ch in "，。！？；,.!?;"),
                default=-1,
            )
            local_prefix = prefix[last_boundary + 1 :]
            if not any(marker in local_prefix for marker in _DIAGNOSIS_NEGATION_MARKERS):
                return True
        return False

    @staticmethod
    def _has_unattributed_medication_adjustment(text: str) -> bool:
        if not _MEDICATION_ADJUSTMENT_PATTERN.search(text):
            return False
        if any(marker in text for marker in _SAFE_ADJUSTMENT_NEGATIONS):
            return False
        return _PROFESSIONAL_MEDICATION_DIRECTION_PATTERN.search(text) is None
