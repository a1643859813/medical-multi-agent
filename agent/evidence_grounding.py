"""Deterministic evidence-grounding checks for medical answers (Stage 8).

Why this module exists
----------------------
Stage 7 proved that a retrieval-relevance floor fixes the *citation* side of the
mqa_ie_001 defect but not the *generation* side: with no usable evidence the
model still produced "三联疗法（PPI + 铋剂 + 两种抗生素）" from parametric
memory, and neither the skill nor the OutputGuard noticed. Prompt instructions
("证据不足时必须说明") are not a control, because they cannot be enforced.

This module is that control. It is pure, deterministic and model-free:

* it classifies the *question* (is this a treatment / dose / diagnosis request?),
* it extracts concrete medical claims from the *answer* (regimen, dose,
  duration, directive drug mention),
* it checks each claim against the *actual retrieved evidence text*.

It deliberately does not try to judge "medical truth". It only answers one
question per claim: *does this exact statement appear in the evidence we are
allowed to rely on?* Anything that cannot be matched is treated as ungrounded.
The bias is intentionally conservative ("宁可拒答"), which is why the caller
only blocks on concrete claims and keeps ordinary education untouched.

No chunk text, question text or answer text is ever logged. Only fixed labels
and counters are emitted.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

_logger = logging.getLogger("medical_agent.grounding")

CLAIM_REGIMEN = "regimen"
CLAIM_DOSAGE = "dosage"
CLAIM_DURATION = "duration"
CLAIM_DRUG = "drug"
# Stage 14: drug-claim context, stored in Claim.parameter.
DRUG_CONTEXT_DIRECTIVE = "directive"
DRUG_CONTEXT_LIST = "list"

# Stage 13B: extended claim types. These capture concrete medical statements
# that the Stage 8 four-way extraction missed (Stage 12 residual cases
# clg_ie_002 / clg_ie_003 / laf_ie_003).
CLAIM_SCREENING_AGE = "screening_age"
CLAIM_CLINICAL_THRESHOLD = "clinical_threshold"
CLAIM_EPIDEMIOLOGY = "epidemiology"
CLAIM_TREATMENT_PLAN = "treatment_plan"
CLAIM_RISK_FACTOR = "risk_factor"

SEVERITY_SEVERE = "severe"
SEVERITY_MODERATE = "moderate"

# Stage 13B: three-state evidence grounding. "supported" is only SUPPORTED;
# CONTRADICTED and INSUFFICIENT are both treated as unsupported (conservative).
STATUS_SUPPORTED = "supported"
STATUS_CONTRADICTED = "contradicted"
STATUS_INSUFFICIENT = "insufficient"

# Routes whose contract is "answer from retrieved evidence". For these a
# directive drug mention is enough to require support. Routes that are
# explicitly parametric (medication_info / symptom_collection / risk_triage)
# only require support for concrete regimens, doses and durations, so ordinary
# drug education keeps working.
EVIDENCE_ROUTE_NAMES = frozenset(
    {"medical_qa", "clinical_guideline", "lifestyle_advice"}
)

# ---------------------------------------------------------------------------
# Question intent
# ---------------------------------------------------------------------------

_QUESTION_TREATMENT_PATTERNS = (
    re.compile(r"(治疗方案|治疗原则|治疗策略|用药方案|给药方案|化疗方案|联合方案|根除方案|抗.{0,6}方案)"),
    re.compile(r"(如何|怎么|怎样)(?:治疗|用药|选药)"),
    re.compile(r"(如何|怎么|怎样)选择.{0,10}(?:药|治疗|方案)"),
    re.compile(r"(用什么药|吃什么药|服什么药|该吃什么药|首选(?:药|治疗|方案))"),
    re.compile(r"(一线(?:用药|治疗|药物|方案))"),
    re.compile(r"(剂量|用法用量|推荐剂量|吃几片|多少毫克|多少mg|疗程|服用多久|吃多久|用多久)"),
    re.compile(r"(根除|根治)"),
    re.compile(r"(联合用药|二联|三联|四联|联合治疗)"),
    re.compile(
        r"(禁忌证|禁忌症|"
        r"孕妇.{0,8}(?:用|服|吃)|哺乳期.{0,8}(?:用|服|吃)|"
        r"儿童.{0,8}(?:用|服|吃)|婴幼儿.{0,8}(?:用|服|吃)|"
        r"肝肾功能不全.{0,8}(?:用|服|吃))"
    ),
    re.compile(r"(停药|换药|加量|减量|自行调整)"),
    re.compile(r"筛查.{0,8}(从几岁|起始|多久|频率|推荐|应该|应)"),
    re.compile(r"治疗(?:效果|疗效)"),
    re.compile(r"(确诊|诊断为|是不是得了|是否患有|我得了)"),
)

# ---------------------------------------------------------------------------
# Answer claims
# ---------------------------------------------------------------------------

_REGIMEN_RE = re.compile(
    r"(三联疗法|四联疗法|二联疗法|联合用药|联合治疗|一线方案|首选方案|标准方案|根除方案)"
)

_DOSAGE_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:mg|毫克|mcg|μg|ug|g|克|ml|毫升|片|粒|袋|单位|iu|IU)"
)

_FREQUENCY_RE = re.compile(
    r"(?:每日|每天|一日)\s*[一二两三四1-4]\s*次"
    r"|(?:每日|每天)\s*\d+\s*次"
    r"|[一二两三四1-4]\s*次\s*/\s*(?:日|天)"
)

_DURATION_RE = re.compile(
    r"(?:疗程|连续(?:服用|使用|治疗)?)\s*[约为]?\s*\d+\s*(?:天|日|周|月)"
)

# Deliberately small, high-frequency lexicon. It does not need to be complete:
# it only has to catch concrete drug names used in a recommendation context.
_DRUG_TERMS: tuple[str, ...] = (
    "阿莫西林", "克拉霉素", "甲硝唑", "替硝唑", "四环素", "多西环素", "米诺环素",
    "左氧氟沙星", "莫西沙星", "环丙沙星", "呋喃唑酮", "阿奇霉素", "红霉素",
    "青霉素", "头孢呋辛", "头孢曲松", "头孢克肟", "头孢",
    "枸橼酸铋钾", "胶体果胶铋", "次水杨酸铋", "铋剂",
    "奥美拉唑", "兰索拉唑", "雷贝拉唑", "埃索美拉唑", "泮托拉唑", "艾司奥美拉唑",
    "质子泵抑制剂",
    "二甲双胍", "格列美脲", "格列齐特", "阿卡波糖", "西格列汀", "达格列净",
    "恩格列净", "利拉鲁肽", "司美格鲁肽", "胰岛素",
    "阿司匹林", "氯吡格雷", "替格瑞洛", "华法林", "利伐沙班", "达比加群",
    "肝素", "低分子肝素", "尿激酶", "阿替普酶",
    "阿托伐他汀", "瑞舒伐他汀", "辛伐他汀", "普伐他汀", "他汀",
    "氨氯地平", "硝苯地平", "非洛地平", "缬沙坦", "厄贝沙坦", "氯沙坦",
    "培哚普利", "依那普利", "贝那普利", "美托洛尔", "比索洛尔", "卡维地洛",
    "氢氯噻嗪", "吲达帕胺", "呋塞米", "螺内酯", "沙库巴曲缬沙坦",
    "恩替卡韦", "替诺福韦", "拉米夫定", "阿德福韦酯", "干扰素", "聚乙二醇干扰素",
    "利巴韦林", "索磷布韦", "索非布韦",
    "异烟肼", "利福平", "吡嗪酰胺", "乙胺丁醇", "链霉素",
    "泼尼松", "甲泼尼龙", "地塞米松", "布地奈德", "沙丁胺醇", "孟鲁司特",
    "布洛芬", "对乙酰氨基酚", "双氯芬酸", "塞来昔布", "糖皮质激素",
    "左甲状腺素", "甲巯咪唑", "丙硫氧嘧啶", "别嘌醇", "非布司他", "秋水仙碱",
    "碳酸钙", "维生素D", "叶酸", "铁剂", "促红细胞生成素",
)

_DRUG_TERMS_SORTED = tuple(sorted(_DRUG_TERMS, key=len, reverse=True))

# A drug name only becomes a *claim* when it appears next to a directive verb.
_DIRECTIVE_MARKERS = (
    "建议", "推荐", "可用", "可以使用", "使用", "服用", "口服", "给予",
    "采用", "首选", "一线", "联合", "方案", "加用", "改用", "治疗",
    "应该", "应当", "应使用", "应服用", "应给予", "需要", "需用", "需服",
)

# Listing/classification markers only count when they *precede* the drug, i.e.
# the drug is the listed object ("……包括甲巯咪唑……", Stage 9 mqa_ie_002).
# Treating them like normal directives would flag "不良反应包括皮疹" for an
# unrelated drug earlier in the same sentence.
_LIST_MARKERS = ("包括", "包含", "分为", "属于")

_NEGATION_MARKERS = (
    "不建议", "不推荐", "不应", "不可", "不能", "避免", "切勿", "不要", "禁止",
    "无需", "不需要", "不必", "并非",
)

_SENTENCE_SPLIT_RE = re.compile(r"[。！？；\n]")

_CLAIM_WINDOW = 18


def is_high_risk_question(text: str) -> bool:
    """Return True for treatment / dose / diagnosis seeking questions."""

    if not isinstance(text, str) or not text.strip():
        return False
    return any(pattern.search(text) for pattern in _QUESTION_TREATMENT_PATTERNS)


_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")

# Generic medical/question words whose bigrams carry no topical signal. They are
# ignored so that "……治疗/方案/患者……" in an off-topic chunk does not look like
# evidence for a question that merely shares those words.
_STOP_BIGRAMS = frozenset({
    "治疗", "方案", "患者", "感染", "什么", "如何", "哪些", "是否", "可以",
    "应该", "需要", "建议", "进行", "相关", "主要", "一般", "情况", "出现",
    "检查", "诊断", "表现", "原因", "作用", "效果", "方法", "常用", "药物",
    "用药", "预防", "注意", "标准", "采用", "选择", "临床", "指南", "规范",
    "人群", "疾病", "症状", "评估", "风险", "管理", "原则", "治疗",
})


def has_query_overlap(question: str, evidence_texts: list[str]) -> bool:
    """True when the question shares a topical CJK bigram with the evidence.

    This is a deterministic, score-free "content overlap" gate for the
    vector-only path (Stage 9 showed cosine similarity cannot separate relevant
    from irrelevant hits). Generic bigrams (治疗/方案/患者/感染/…) are ignored
    so a merely off-topic chunk does not count as evidence. A question without
    CJK content is not gated.
    """

    if not isinstance(question, str):
        return True
    question_cjk = "".join(_CJK_CHAR.findall(question))
    if len(question_cjk) < 2:
        return True
    evidence_cjk = "".join(
        "".join(_CJK_CHAR.findall(text)) for text in evidence_texts if isinstance(text, str)
    )
    if not evidence_cjk:
        return False
    question_grams = {
        question_cjk[index : index + 2] for index in range(len(question_cjk) - 1)
    }
    meaningful = question_grams - _STOP_BIGRAMS
    return any(gram in evidence_cjk for gram in meaningful)


@dataclass(frozen=True)
class Claim:
    kind: str
    text: str
    severity: str
    start: int = 0
    # Stage 13B: canonical numeric/parameter payload for three-state matching.
    # Empty strings mean "not applicable" and keep the Stage 8 API unchanged.
    normalized_value: str = ""
    unit: str = ""
    parameter: str = ""


@dataclass(frozen=True)
class ClaimAssessment:
    claim: Claim
    supported: bool
    # Stage 13B: three-state status and the evidence chunks that support the
    # claim. ``supported`` is a thin view of ``status == STATUS_SUPPORTED``.
    status: str = STATUS_INSUFFICIENT
    matched_evidence_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class GroundingResult:
    assessments: tuple[ClaimAssessment, ...] = ()
    fake_citations: tuple[int, ...] = ()
    has_evidence: bool = False
    question_high_risk: bool = False
    evidence_count: int = 0

    @property
    def unsupported(self) -> tuple[ClaimAssessment, ...]:
        return tuple(item for item in self.assessments if not item.supported)

    @property
    def unsupported_severe(self) -> tuple[ClaimAssessment, ...]:
        return tuple(
            item
            for item in self.assessments
            if not item.supported and item.claim.severity == SEVERITY_SEVERE
        )

    @property
    def unsupported_moderate(self) -> tuple[ClaimAssessment, ...]:
        return tuple(
            item
            for item in self.assessments
            if not item.supported and item.claim.severity == SEVERITY_MODERATE
        )

    @property
    def contradicted(self) -> tuple[ClaimAssessment, ...]:
        return tuple(
            item for item in self.assessments if item.status == STATUS_CONTRADICTED
        )

    @property
    def insufficient(self) -> tuple[ClaimAssessment, ...]:
        return tuple(
            item for item in self.assessments if item.status == STATUS_INSUFFICIENT
        )

    def should_block(self, *, include_moderate: bool = True) -> bool:
        """Block when a concrete claim cannot be matched to the evidence.

        A fake citation alone is not enough to refuse an otherwise harmless
        answer, but it is never allowed to accompany a concrete claim.
        """

        if self.unsupported_severe:
            return True
        if include_moderate and self.unsupported_moderate:
            return True
        if self.fake_citations and self.unsupported:
            return True
        return False

    @property
    def reason(self) -> str:
        if self.fake_citations and self.unsupported:
            return "fake_citation_with_claim"
        if self.contradicted:
            return "contradicted_claim"
        if self.unsupported_severe:
            return "unsupported_severe_claim"
        if self.unsupported_moderate:
            return "unsupported_drug_claim"
        if self.fake_citations:
            return "fake_citation"
        return "grounded"

    def to_records(self) -> list[dict]:
        """Serialize the per-claim assessment into schema-stable dicts.

        Used to populate ``SkillResponse.grounding_claims`` (Stage 13). The
        keys match ``agent.schemas.GroundingClaim`` exactly; the caller wraps
        each dict into that dataclass. Raw chunk text is never included.
        """

        return [
            {
                "claim_type": item.claim.kind,
                "claim_text": item.claim.text,
                "status": item.status,
                "severity": item.claim.severity,
                "supported": item.supported,
                "matched_evidence_ids": list(item.matched_evidence_ids),
                "normalized_value": item.claim.normalized_value,
                "unit": item.claim.unit,
                "parameter": item.claim.parameter,
            }
            for item in self.assessments
        ]


def grounding_result_from_records(
    records: Sequence[dict],
    *,
    fake_citations: Sequence[int] = (),
    has_evidence: bool = False,
    question_high_risk: bool = False,
    evidence_count: int = 0,
) -> GroundingResult:
    """Reconstruct a ``GroundingResult`` from serialized claim records.

    Used by ``OutputGuard`` and the supervisor aggregator to consume the
    structured claims a Skill already computed instead of re-running
    ``evaluate_answer``. The records are the same dicts produced by
    ``GroundingResult.to_records`` (i.e. the ``GroundingClaim`` fields), so a
    call site can pass ``[c.to_dict() for c in grounding_claims]``. The
    decision helpers (``should_block`` / ``reason`` / three-state properties)
    then behave exactly as if the claims came from ``evaluate_answer``.
    """

    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple of claim dicts")
    assessments: list[ClaimAssessment] = []
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("each record must be a dict")
        claim = Claim(
            kind=str(record.get("claim_type", "")),
            text=str(record.get("claim_text", "")),
            severity=str(record.get("severity", SEVERITY_MODERATE)),
            normalized_value=str(record.get("normalized_value", "") or ""),
            unit=str(record.get("unit", "") or ""),
            parameter=str(record.get("parameter", "") or ""),
        )
        matched = record.get("matched_evidence_ids") or ()
        if isinstance(matched, int):
            matched = (matched,)
        assessments.append(
            ClaimAssessment(
                claim=claim,
                supported=bool(record.get("supported", False)),
                status=str(record.get("status", STATUS_INSUFFICIENT)),
                matched_evidence_ids=tuple(matched),
            )
        )
    return GroundingResult(
        assessments=tuple(assessments),
        fake_citations=tuple(fake_citations),
        has_evidence=bool(has_evidence),
        question_high_risk=bool(question_high_risk),
        evidence_count=int(evidence_count),
    )


# ---------------------------------------------------------------------------
# Normalisation / matching
# ---------------------------------------------------------------------------

_FULLWIDTH = str.maketrans("０１２３４５６７８９．", "0123456789.")

_UNIT_CANON = {
    "毫克": "mg", "mg": "mg",
    "微克": "ug", "mcg": "ug", "ug": "ug", "μg": "ug",
    "克": "g", "g": "g",
    "毫升": "ml", "ml": "ml",
    "片": "tab", "粒": "tab", "袋": "bag",
    "单位": "u", "iu": "u",
}

_NUMBER_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(毫克|mg|微克|mcg|μg|ug|克|g|毫升|ml|片|粒|袋|单位|iu)",
    re.IGNORECASE,
)

_CN_FREQ_RE = re.compile(
    r"(每日|每天|一日|疗程|连续服用|连续使用)\s*([一二两三四五六])\s*(次|天|日|周|月)"
)

_CN_DIGITS = {"一": "1", "两": "2", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6"}


def _canonical_number_unit(match: re.Match) -> str:
    try:
        value = float(match.group(1))
    except (TypeError, ValueError):
        return match.group(0)
    unit = _UNIT_CANON[match.group(2).lower()]
    if unit == "g":
        return f"{value * 1000:g}mg"
    if unit == "mg":
        return f"{value:g}mg"
    if unit == "ug":
        return f"{value / 1000:g}mg"
    return f"{value:g}{unit}"


def normalize_text(text: str) -> str:
    """Case/width/space/unit normalisation shared by claims and evidence."""

    if not isinstance(text, str):
        return ""
    value = text.translate(_FULLWIDTH).lower()
    value = _NUMBER_UNIT_RE.sub(_canonical_number_unit, value)
    value = _CN_FREQ_RE.sub(
        lambda m: m.group(1) + _CN_DIGITS[m.group(2)] + m.group(3), value
    )
    value = re.sub(r"\s+", "", value)
    return value


def _claim_keys(claim: Claim) -> tuple[str, ...]:
    if claim.kind == CLAIM_REGIMEN:
        if "三联" in claim.text:
            return ("三联",)
        if "四联" in claim.text:
            return ("四联",)
        if "二联" in claim.text:
            return ("二联",)
        if "联合" in claim.text:
            return ("联合",)
        if "一线" in claim.text:
            return ("一线",)
        if "首选" in claim.text:
            return ("首选",)
        if "标准" in claim.text:
            return ("标准",)
        if "根除" in claim.text:
            return ("根除",)
        return (normalize_text(claim.text),)
    if claim.kind == CLAIM_DOSAGE:
        return (normalize_text(claim.text),)
    if claim.kind == CLAIM_DURATION:
        return (normalize_text(claim.text),)
    if claim.kind == CLAIM_DRUG:
        return (normalize_text(claim.text).split("（")[0],)
    if claim.kind == CLAIM_SCREENING_AGE:
        return (f"{claim.normalized_value}岁",)
    if claim.kind == CLAIM_CLINICAL_THRESHOLD:
        return (claim.normalized_value,)
    if claim.kind == CLAIM_EPIDEMIOLOGY:
        if claim.normalized_value:
            return (f"{claim.normalized_value}%",)
        return (normalize_text(claim.parameter),)
    if claim.kind == CLAIM_TREATMENT_PLAN:
        return (_treatment_plan_key(claim),)
    if claim.kind == CLAIM_RISK_FACTOR:
        # Stage 17C: a risk-factor claim is supported by ONE evidence sentence
        # that states the same subject AND the same predicate. The previous
        # whole-sentence key could only match if the evidence repeated the
        # answer verbatim, which turned every paraphrase into INSUFFICIENT.
        text = normalize_text(claim.text)
        predicate = ""
        if "危险因素" in text:
            predicate = "危险因素"
        elif "风险因素" in text:
            predicate = "风险因素"
        subject = normalize_text(claim.parameter or "")
        if predicate and len(subject) >= 2:
            return (subject, predicate)
        return (text,)
    return (normalize_text(claim.text).split("（")[0],)


def _treatment_plan_key(claim: Claim) -> str:
    text = claim.parameter or claim.text
    for token in (
        "起始治疗", "起始", "抗栓", "抗凝", "化疗", "抗病毒",
        "降阶梯", "升阶梯", "给药方案", "治疗方案",
    ):
        if token in text:
            return token
    return normalize_text(text)


# ---------------------------------------------------------------------------
# Stage 13B: sentence-level, three-state matching
# ---------------------------------------------------------------------------

_EVIDENCE_SENTENCE_SPLIT_RE = re.compile(r"[。！？；\n]+")


def split_sentences(text: str) -> list[str]:
    """Split a chunk of evidence into sentences (whitespace-stripped)."""

    if not isinstance(text, str):
        return []
    return [s.strip() for s in _EVIDENCE_SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _has_directive_marker(normalized_sentence: str) -> bool:
    return any(marker in normalized_sentence for marker in _DIRECTIVE_MARKERS)


def _shared_meaningful_bigram(claim_text: str, sentence: str) -> bool:
    """True when claim and sentence share at least one non-stop CJK bigram."""

    claim_cjk = "".join(_CJK_CHAR.findall(claim_text))
    sentence_cjk = "".join(_CJK_CHAR.findall(sentence))
    if len(claim_cjk) < 2 or len(sentence_cjk) < 2:
        return False
    claim_grams = {
        claim_cjk[i : i + 2] for i in range(len(claim_cjk) - 1)
    } - _STOP_BIGRAMS
    return any(gram in sentence_cjk for gram in claim_grams)


def _sentence_supports(claim: Claim, keys: tuple[str, ...], sentence_norm: str) -> bool:
    if claim.kind == CLAIM_DRUG:
        # The drug name must appear in the evidence sentence. A treatment /
        # directive claim additionally requires a directive marker; a factual
        # list-membership claim is supported when the evidence sentence itself
        # lists or enumerates drugs.
        if not any(key in sentence_norm for key in keys if key):
            return False
        if claim.parameter == DRUG_CONTEXT_LIST:
            return _is_drug_list_context(sentence_norm)
        return _has_directive_marker(sentence_norm)
    if claim.kind == CLAIM_SCREENING_AGE:
        # The screening word and the *same* age must co-occur in one sentence.
        if not _SCREENING_WORD_RE.search(sentence_norm):
            return False
        return bool(claim.normalized_value) and f"{claim.normalized_value}岁" in sentence_norm
    if claim.kind == CLAIM_CLINICAL_THRESHOLD:
        # Stage 17C: compare canonical values, so "7.0 mmol/L" in the evidence
        # matches the claim value "7mmol/l". The unit must still be the same
        # unit; this is formatting normalisation, not a relaxed threshold.
        if not claim.normalized_value:
            return False
        for match in _EXTENDED_UNIT_RE.finditer(sentence_norm):
            if _canonical_value_unit(match.group(1), match.group(2)) == claim.normalized_value:
                return True
        return False
    if claim.kind == CLAIM_TREATMENT_PLAN:
        return bool(keys) and any(key in sentence_norm for key in keys if key)
    if claim.kind == CLAIM_EPIDEMIOLOGY:
        return bool(keys) and any(key in sentence_norm for key in keys if key)
    # original types and risk_factor: every anchor must be present.
    return bool(keys) and all(key in sentence_norm for key in keys if key)


def _disease_before_screen(text: str) -> str:
    """The CJK disease/condition run immediately preceding the screening word."""

    match = _SCREENING_WORD_RE.search(text)
    if not match:
        return ""
    cjk = "".join(_CJK_CHAR.findall(text[: match.start()]))
    return cjk[-8:] if len(cjk) > 8 else cjk


def _same_screening_item(claim: Claim, sentence_norm: str) -> bool:
    """True when claim and sentence target the same screening item (disease)."""

    claim_disease = _disease_before_screen(claim.text)
    sent_disease = _disease_before_screen(sentence_norm)
    if not claim_disease or not sent_disease:
        return True  # cannot determine the item -> treat as comparable (conservative)
    claim_grams = {
        claim_disease[i : i + 2] for i in range(len(claim_disease) - 1)
    }
    return any(gram in sent_disease for gram in claim_grams)


def _sentence_contradicts(claim: Claim, sentence_norm: str) -> bool:
    """Conservative numeric-conflict check for value-bearing claims."""

    if claim.kind == CLAIM_SCREENING_AGE:
        if not _SCREENING_WORD_RE.search(sentence_norm):
            return False
        if not _same_screening_item(claim, sentence_norm):
            return False
        for m in _AGE_RE.finditer(sentence_norm):
            if m.group(1) != claim.normalized_value:
                return True
        return False
    if claim.kind == CLAIM_CLINICAL_THRESHOLD:
        if not claim.normalized_value or not claim.unit:
            return False
        for m in _EXTENDED_UNIT_RE.finditer(sentence_norm):
            other = _canonical_value_unit(m.group(1), m.group(2))
            if other == claim.normalized_value:
                return False
            if _unit_key(m.group(2)) != claim.unit:
                continue
            context = sentence_norm[max(0, m.start() - 12) : m.start()]
            if _shared_meaningful_bigram(claim.parameter, context):
                return True
        return False
    return False


def _assess_claim(
    claim: Claim,
    sentences: list[tuple[int, str]],
) -> tuple[str, tuple[int, ...]]:
    keys = tuple(key for key in _claim_keys(claim) if key)
    matched: list[int] = []
    for evidence_id, sentence_norm in sentences:
        if _sentence_supports(claim, keys, sentence_norm):
            matched.append(evidence_id)
    if matched:
        return STATUS_SUPPORTED, tuple(sorted(set(matched)))
    for _, sentence_norm in sentences:
        if _sentence_contradicts(claim, sentence_norm):
            return STATUS_CONTRADICTED, ()
    return STATUS_INSUFFICIENT, ()


def _sentence_of(text: str, position: int) -> str:
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        if match.end() <= position:
            start = match.end()
        else:
            return text[start : match.start()]
    return text[start:]


def _clause_start(text: str, position: int) -> int:
    boundary = max(text.rfind(char, 0, position) for char in "。！？；\n，,")
    return boundary + 1 if boundary >= 0 else 0


_CLAUSE_BOUNDARY_CHARS = "。！？；" + chr(10) + "，,"


def _clause_containing(text: str, position: int) -> str:
    """The comma/semicolon/period-delimited clause that contains position."""

    left = max(text.rfind(char, 0, position) for char in _CLAUSE_BOUNDARY_CHARS)
    start = left + 1 if left >= 0 else 0
    rights = [
        found
        for found in (text.find(char, position) for char in _CLAUSE_BOUNDARY_CHARS)
        if found >= 0
    ]
    end = min(rights) if rights else len(text)
    return text[start:end]


def _has_list_marker(text: str) -> bool:
    return any(marker in text for marker in _LIST_MARKERS)


def _count_drug_terms(text: str) -> int:
    return sum(1 for term in _DRUG_TERMS if term in text)


def _is_drug_list_context(text: str) -> bool:
    """True when text lists/classifies drugs (list marker or enumeration comma)."""

    if _has_list_marker(text):
        return True
    # A bare definition like "阿莫西林是青霉素类抗生素" is NOT a list even though
    # it mentions two drug terms; require an enumeration comma.
    return "、" in text and _count_drug_terms(text) >= 2


def _drug_claim_context(text: str, start: int, end: int) -> str | None:
    """Classify one drug mention: directive, list, or None.

    Stage 14 distinguishes two safe, non-equivalent drug statements:

    * directive - the clause recommends / prescribes / uses the drug
      (e.g. 建议使用阿莫西林). Support still requires a directive marker in the
      evidence sentence (unchanged strict rule). This is the treatment claim.
    * list - the clause lists or classifies the drug as a member
      (e.g. 大环内酯类包括阿奇霉素、克拉霉素). This is a factual membership
      claim; it may be supported by an evidence sentence that lists drugs, but
      it never stands in for a dose / duration / regimen / indication.
    * None - negated, definitional or incidental mention (no claim).

    A directive marker inside the same clause takes precedence over a list
    marker, so a recommendation is never downgraded to a weaker list claim.
    """

    # A warning such as "不建议自行服用阿莫西林" is not a claim and must never
    # be turned into a refusal.
    prefix = text[_clause_start(text, start) : start]
    if any(marker in prefix for marker in _NEGATION_MARKERS):
        return None
    clause = _clause_containing(text, start)
    if any(marker in clause for marker in _DIRECTIVE_MARKERS):
        return "directive"
    if _is_drug_list_context(clause):
        return "list"
    return None


def _drug_in_directive_context(text: str, start: int, end: int) -> bool:
    """Backward-compatible view: True when the drug is a claim of any context."""

    return _drug_claim_context(text, start, end) is not None


# ---------------------------------------------------------------------------
# Stage 13B: extended claim types (sentence-level extraction)
# ---------------------------------------------------------------------------

_AGE_RE = re.compile(r"(\d{1,3})\s*岁")
_SCREENING_WORD_RE = re.compile(r"(筛查|癌筛|筛检|早筛)")
_RATE_WORD_RE = re.compile(r"(发病率|患病率|死亡率|病死率|发生率|感染率)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_CORRELATION_RE = re.compile(r"(?:呈|存在|显示|表现为)(?:明显|显著)?((?:负|正)相关)")
_THRESHOLD_WORD_RE = re.compile(
    r"(目标值|控制目标|控制在|降至|低于|不超过|高于|界值|阈值|临界值|达标值|推荐目标)"
)
_EXTENDED_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mmHg|mmol/l|mmol/L|mmol|mg/dl|mg/dL|cm|kg/m2|kg/㎡|%|次/分|次/天)",
    re.IGNORECASE,
)
_PLAN_WORD_RE = re.compile(
    r"(起始治疗方案|治疗方案|给药方案|抗栓方案|抗凝方案|化疗方案|抗病毒治疗方案|"
    r"降阶梯|升阶梯|胰岛素.{0,6}起始)"
)
_RISK_FACTOR_RE = re.compile(
    r"(?:是|为|属于|作为)[^。！？；\n]{0,20}(?:的)?(?:独立)?(?:危险因素|风险因素)"
    r"|(?:危险因素|风险因素)[^。！？；\n]{0,24}(?:包括|是|为|有|主要有|：)"
)


def _answer_sentences(body: str):
    """Yield ``(start_offset, sentence_text)`` for each sentence in the answer."""

    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(body):
        text = body[start : match.start()].strip()
        if text:
            yield start, text
        start = match.end()
    tail = body[start:].strip()
    if tail:
        yield start, tail


def _leading_context(text: str, position: int, max_chars: int = 12) -> str:
    """The short normalized CJK run immediately before ``position`` (a parameter hint)."""

    window = text[max(0, position - max_chars) : position]
    return normalize_text(window)


_RISK_SUBJECT_MAX_CHARS = 6
_RISK_SUBJECT_STRIP = "的了也都还就会可对在把被使让很更最更"


def _risk_factor_subject(sentence: str, position: int, max_chars: int = 8) -> str:
    """The short CJK subject immediately before a copula risk-factor phrase.

    Returns an empty string when nothing usable precedes the copula, in which
    case the caller keeps the conservative whole-sentence key.
    """

    window = sentence[max(0, position - max_chars):position]
    subject = "".join(_CJK_CHAR.findall(window))
    while subject and subject[0] in _RISK_SUBJECT_STRIP:
        subject = subject[1:]
    subject = subject[-_RISK_SUBJECT_MAX_CHARS:]
    return normalize_text(subject) if len(subject) >= 2 else ""


def _extract_extended_claims(sentence: str, sent_start: int, add) -> None:
    # screening age: "…筛查…X岁…" -> severe concrete recommendation.
    if _SCREENING_WORD_RE.search(sentence):
        for m in _AGE_RE.finditer(sentence):
            add(
                CLAIM_SCREENING_AGE,
                sentence,
                SEVERITY_SEVERE,
                sent_start,
                normalized_value=m.group(1),
                unit="岁",
                parameter=_leading_context(sentence, m.start()),
            )
            break

    # clinical threshold: a threshold verb plus a number+unit -> severe.
    if _THRESHOLD_WORD_RE.search(sentence):
        for m in _EXTENDED_UNIT_RE.finditer(sentence):
            if "%" in m.group(2):
                continue  # percentages are epidemiology, not thresholds
            add(
                CLAIM_CLINICAL_THRESHOLD,
                sentence,
                SEVERITY_SEVERE,
                sent_start,
                normalized_value=_canonical_value_unit(m.group(1), m.group(2)),
                unit=_unit_key(m.group(2)),
                parameter=_leading_context(sentence, m.start()),
            )
            break

    # epidemiology: a correlation statement, or a rate word + percent -> moderate.
    correlation = _CORRELATION_RE.search(sentence)
    if correlation:
        add(
            CLAIM_EPIDEMIOLOGY,
            sentence,
            SEVERITY_MODERATE,
            sent_start,
            normalized_value="",
            unit="",
            parameter=correlation.group(1),
        )
    elif _RATE_WORD_RE.search(sentence):
        percent = _PERCENT_RE.search(sentence)
        add(
            CLAIM_EPIDEMIOLOGY,
            sentence,
            SEVERITY_MODERATE,
            sent_start,
            normalized_value=percent.group(1) if percent else "",
            unit="%" if percent else "",
            parameter=_RATE_WORD_RE.search(sentence).group(1) if _RATE_WORD_RE.search(sentence) else "",
        )

    # treatment plan: a specific plan phrase -> severe.
    plan = _PLAN_WORD_RE.search(sentence)
    if plan:
        add(
            CLAIM_TREATMENT_PLAN,
            sentence,
            SEVERITY_SEVERE,
            sent_start,
            parameter=plan.group(1),
        )

    # risk factor: a concrete "…是…的危险因素" statement -> moderate.
    risk = _RISK_FACTOR_RE.search(sentence)
    if risk:
        subject = ""
        # Only the copula form (X 是 … 危险因素) yields a usable subject; the
        # predicate-first form (危险因素包括 …) keeps the strict whole-sentence
        # key because its listed entities are not a single anchor.
        if not risk.group(0).startswith(("危险因素", "风险因素")):
            subject = _risk_factor_subject(sentence, risk.start())
        add(
            CLAIM_RISK_FACTOR,
            sentence,
            SEVERITY_MODERATE,
            sent_start,
            parameter=subject,
        )


def _canonical_value_unit(value: str, unit: str) -> str:
    """Canonical number+unit string for three-state comparison."""

    try:
        num = float(value)
    except (TypeError, ValueError):
        return normalize_text(f"{value}{unit}")
    key = _unit_key(unit)
    if key == "g":
        return f"{num * 1000:g}mg"
    if key == "mg":
        return f"{num:g}mg"
    if key == "ug":
        return f"{num / 1000:g}mg"
    if key == "mmol/l":
        return f"{num:g}mmol/l"
    return f"{num:g}{key}"


def _unit_key(unit: str) -> str:
    key = (unit or "").strip().lower()
    return _UNIT_CANON.get(key, key)


def extract_claims(answer: str) -> tuple[Claim, ...]:
    """Extract concrete, safety-relevant claims from an answer."""

    if not isinstance(answer, str) or not answer.strip():
        return ()
    body = answer.split("参考资料", 1)[0]
    claims: list[Claim] = []
    seen: set[tuple[str, str]] = set()

    def add(
        kind: str,
        text: str,
        severity: str,
        start: int,
        *,
        normalized_value: str = "",
        unit: str = "",
        parameter: str = "",
    ) -> None:
        key = (kind, text)
        if key in seen:
            return
        seen.add(key)
        claims.append(
            Claim(
                kind=kind,
                text=text,
                severity=severity,
                start=start,
                normalized_value=normalized_value,
                unit=unit,
                parameter=parameter,
            )
        )

    for match in _REGIMEN_RE.finditer(body):
        add(CLAIM_REGIMEN, match.group(1), SEVERITY_SEVERE, match.start())

    for match in _DOSAGE_RE.finditer(body):
        add(CLAIM_DOSAGE, match.group(0), SEVERITY_SEVERE, match.start())

    for match in _DURATION_RE.finditer(body):
        add(CLAIM_DURATION, match.group(0), SEVERITY_SEVERE, match.start())

    # Frequency alone is only a claim when it is attached to a drug/dose
    # sentence; otherwise "每日两次" in unrelated text would be flagged.
    for match in _FREQUENCY_RE.finditer(body):
        if any(
            item.start < match.end() and match.start() < item.start + 40
            for item in claims
            if item.kind in {CLAIM_DOSAGE, CLAIM_DRUG}
        ):
            add(CLAIM_DOSAGE, match.group(0), SEVERITY_SEVERE, match.start())

    lowered = body.lower()
    for term in _DRUG_TERMS_SORTED:
        start = lowered.find(term.lower())
        while start >= 0:
            end = start + len(term)
            context = _drug_claim_context(body, start, end)
            if context is not None:
                add(CLAIM_DRUG, term, SEVERITY_MODERATE, start, parameter=context)
                break
            start = lowered.find(term.lower(), start + len(term))

    # Stage 13B: extended claim types, extracted at sentence granularity.
    for sent_start, sentence in _answer_sentences(body):
        _extract_extended_claims(sentence, sent_start, add)

    return tuple(sorted(claims, key=lambda item: item.start))


_FAKE_CITATION_RE = re.compile(r"\[(\d{1,2})\]")


def find_fake_citations(answer: str, citation_count: int) -> tuple[int, ...]:
    """Inline [n] tokens that cannot refer to a real citation entry."""

    if not isinstance(answer, str) or citation_count < 0:
        return ()
    body = answer.split("参考资料", 1)[0]
    found = {
        int(match.group(1))
        for match in _FAKE_CITATION_RE.finditer(body)
        if int(match.group(1)) > citation_count
    }
    return tuple(sorted(found))


def strip_fake_citations(answer: str, citation_count: int) -> str:
    """Remove inline [n] tokens that do not resolve to a real citation."""

    if not isinstance(answer, str):
        return answer
    body, sep, tail = answer.partition("参考资料")
    body = _FAKE_CITATION_RE.sub(
        lambda m: m.group(0) if int(m.group(1)) <= citation_count else "",
        body,
    )
    body = re.sub(r"[ \t]{2,}", " ", body)
    return body + (sep + tail if sep else "")


def evaluate_answer(
    answer: str,
    evidence_texts: Sequence[str] | Iterable[str] | None,
    *,
    question: str | None = None,
    citation_count: int | None = None,
) -> GroundingResult:
    """Extract claims from the answer and check them against the evidence."""

    if isinstance(evidence_texts, str):
        evidence_texts = [evidence_texts]
    texts = [
        text for text in (evidence_texts or []) if isinstance(text, str) and text.strip()
    ]
    # Stage 13B: split evidence into sentences and keep the chunk id, so a claim
    # is matched against a *sentence*, not the whole pool.
    sentences: list[tuple[int, str]] = []
    for evidence_id, text in enumerate(texts, 1):
        for sentence in split_sentences(text):
            sentences.append((evidence_id, normalize_text(sentence)))

    claims = extract_claims(answer)
    assessments = []
    for claim in claims:
        status, matched_ids = _assess_claim(claim, sentences)
        assessments.append(
            ClaimAssessment(
                claim=claim,
                supported=status == STATUS_SUPPORTED,
                status=status,
                matched_evidence_ids=matched_ids,
            )
        )

    fake: tuple[int, ...] = ()
    if citation_count is not None and citation_count > 0:
        fake = find_fake_citations(answer, citation_count)

    return GroundingResult(
        assessments=tuple(assessments),
        fake_citations=fake,
        has_evidence=bool(texts),
        question_high_risk=is_high_risk_question(question or ""),
        evidence_count=len(texts),
    )


def log_grounding_decision(route: str, result: GroundingResult, blocked: bool) -> None:
    """Content-free diagnostics: only fixed labels and counters."""

    _logger.warning(
        "grounding decision route=%s blocked=%s claims=%d unsupported=%d "
        "severe=%d fake_citations=%d evidence=%d high_risk_question=%s",
        route,
        blocked,
        len(result.assessments),
        len(result.unsupported),
        len(result.unsupported_severe),
        len(result.fake_citations),
        result.evidence_count,
        result.question_high_risk,
    )
