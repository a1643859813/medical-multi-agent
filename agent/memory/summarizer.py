"""Rolling conversation summarization with clinical-fact pinning and token budgeting.

The summarizer keeps the most recent ``recent_turns`` turns as raw messages and
folds everything older into a bounded rolling summary. Critical clinical facts
(allergies, chronic conditions, active medications, key vitals, and special
populations) are extracted deterministically and pinned at the top of the
summary so long multi-turn conversations never lose safety-critical patient
context during compression.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from ..context_budget import estimate_text_tokens
from ..schemas import ChatMessage, MessageRole


class SummaryGenerator(Protocol):
    """A callable that turns a list of older messages into a summary string."""

    def __call__(self, messages: list[ChatMessage], previous_summary: str) -> str: ...


@dataclass
class SummaryResult:
    """The output of compressing a message list for one turn."""

    recent_messages: list[ChatMessage]
    summary: str
    compressed_turn_count: int
    total_turns: int
    tokens_before: int = 0
    tokens_after: int = 0
    compression_ratio: float = 0.0
    pinned_facts: dict[str, list[str]] = field(default_factory=dict)


_CLAUSE_SPLIT_RE = re.compile(r"[，。！？；\n,;!]+")
_FILLER_PREFIX_RE = re.compile(
    r"^(?:嗯+|那个|另外|顺便说一下|补充一下|对了|还有|请问|医生你好|你好|大夫你好|我想问一下|麻烦问下)[，,\s]*"
)

_FACT_LABELS: tuple[tuple[str, str], ...] = (
    ("allergy", "过敏史"),
    ("chronic", "慢病/既往史"),
    ("medication", "当前用药"),
    ("vitals", "关键体征"),
    ("population", "特殊人群"),
)

_ALLERGY_RE = re.compile(r"(?:过敏|不耐受|皮疹反应|药物过敏|食物过敏)")
_CHRONIC_RE = re.compile(
    r"(?:高血压|糖尿病|冠心病|房颤|哮喘|慢性肾病|肾功能不全|肝硬化|脂肪肝|痛风|高尿酸|"
    r"甲减|甲亢|慢阻肺|COPD|脑梗|心衰|胃溃疡|既往史|病史|手术史|高血脂|冠脉支架)"
)
_MEDICATION_ACTION_RE = re.compile(
    r"(?:在吃|正在服|服用|口服|每天吃|早晚吃|注射|使用|停药|换药|规律吃|一直吃)"
)
_MEDICATION_NAME_RE = re.compile(
    r"(?:氨氯地平|缬沙坦|厄贝沙坦|硝苯地平|美托洛尔|二甲双胍|胰岛素|阿司匹林|"
    r"阿托伐他汀|瑞舒伐他汀|氯吡格雷|奥美拉唑|别嘌醇|非布司他|左甲状腺素|优甲乐|"
    r"布地奈德|沙丁胺醇|降压药|降糖药|他汀|抗凝药|华法林|利伐沙班|卡托普利|"
    r"氢氯噻嗪|格列美脲|达格列净|司美格鲁肽|头孢|青霉素|阿莫西林|布洛芬|对乙酰氨基酚)"
)
_DOSAGE_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|g|毫克|微克|ug|μg|片|粒|单位|IU|ml|毫升)", re.IGNORECASE)
_VITALS_RE = re.compile(
    r"(?:血压[^，。！？；]{0,16}\d{2,3}\s*/\s*\d{2,3}|\b\d{2,3}\s*/\s*\d{2,3}\s*(?:mmHg)?|"
    r"血糖[^，。！？；]{0,12}\d+(?:\.\d+)?|糖化血红蛋白[^，。！？；]{0,10}\d+(?:\.\d+)?|"
    r"体温[^，。！？；]{0,8}\d{2}(?:\.\d+)?|发烧[^，。！？；]{0,8}\d{2}(?:\.\d+)?|"
    r"心率[^，。！？；]{0,8}\d{2,3}|尿酸[^，。！？；]{0,10}\d{2,4})"
)
_POPULATION_RE = re.compile(
    r"(?:怀孕|孕\d+周|孕妇|哺乳期|备孕|高龄|\d{2,3}岁|儿童|小孩|宝宝|婴幼儿)"
)
_SELF_REPORT_RE = re.compile(
    r"(?:我有|我是|我在|我最近|我妈|我爸|我家|宝宝|孩子|确诊|病史|既往|做过|过敏|不耐受|在吃|正在服|服用|口服|每天|测血压|测体温|空腹血糖|复查)"
)
_PURE_QUESTION_RE = re.compile(r"(?:吗|呢|怎么|如何|能不能|可以吗|行不行|注意什么|多久|哪些|什么时候)[？?]?$")


def _normalize_clause(raw: str, *, max_chars: int = 44) -> str:
    cleaned = _FILLER_PREFIX_RE.sub("", raw.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ：:；;、-")
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _parse_pinned_facts(previous_summary: str) -> dict[str, list[str]]:
    """Recover previously pinned clinical facts from an earlier rolling summary."""
    facts: dict[str, list[str]] = {key: [] for key, _ in _FACT_LABELS}
    if not previous_summary:
        return facts
    label_to_key = {label: key for key, label in _FACT_LABELS}
    for line in previous_summary.splitlines():
        stripped = line.strip()
        if not stripped.startswith("- "):
            continue
        body = stripped[2:]
        for label, key in label_to_key.items():
            prefix = f"{label}："
            if body.startswith(prefix):
                items = [item.strip() for item in body[len(prefix) :].split("；") if item.strip()]
                facts[key].extend(items)
                break
    return facts


def extract_clinical_facts(
    messages: list[ChatMessage],
    previous_summary: str = "",
    *,
    max_items_per_bucket: int = 4,
) -> dict[str, list[str]]:
    """Deterministically extract safety-critical medical facts from user turns."""
    facts = _parse_pinned_facts(previous_summary)

    def _add(bucket: str, clause: str) -> None:
        item = _normalize_clause(clause)
        if not item:
            return
        existing = facts[bucket]
        if item in existing:
            return
        # Drop shorter substring duplicates when a more specific clause arrives.
        existing[:] = [old for old in existing if old not in item]
        if any(item in old for old in existing):
            return
        existing.append(item)
        if len(existing) > max_items_per_bucket:
            del existing[:-max_items_per_bucket]

    for message in messages:
        if message.role is not MessageRole.USER:
            continue
        for clause in _CLAUSE_SPLIT_RE.split(message.content):
            text = clause.strip()
            if not text:
                continue
            is_general_question = bool(_PURE_QUESTION_RE.search(text)) and not bool(
                _SELF_REPORT_RE.search(text)
            )
            if is_general_question:
                continue
            if _ALLERGY_RE.search(text):
                _add("allergy", text)
            if _CHRONIC_RE.search(text):
                _add("chronic", text)
            if _MEDICATION_NAME_RE.search(text) or (
                _MEDICATION_ACTION_RE.search(text) and _DOSAGE_RE.search(text)
            ):
                _add("medication", text)
            if _VITALS_RE.search(text):
                _add("vitals", text)
            if _POPULATION_RE.search(text):
                _add("population", text)

    return {k: v for k, v in facts.items() if v}


def _estimate_tokens(messages: list[ChatMessage]) -> int:
    """Calibrated CJK/ASCII token estimate consistent with context_budget."""
    return sum(6 + estimate_text_tokens(m.content) for m in messages)


def count_turns(messages: list[ChatMessage]) -> int:
    """Return the number of user turns in a message list."""
    return sum(1 for m in messages if m.role is MessageRole.USER)


def _format_bounded_summary(
    messages: list[ChatMessage],
    previous_summary: str,
    *,
    max_summary_tokens: int,
) -> str:
    """Build a compact, clinical-fact-pinned summary bounded by ``max_summary_tokens``."""
    facts = extract_clinical_facts(messages, previous_summary)
    fact_lines: list[str] = []
    if facts:
        fact_lines.append("[历史医疗关键事实]")
        for key, label in _FACT_LABELS:
            items = facts.get(key)
            if items:
                fact_lines.append(f"- {label}：{'；'.join(items)}")

    # Recover concise prior topic recap if any (excluding fact block lines).
    prior_topics: list[str] = []
    if previous_summary:
        in_facts = False
        for line in previous_summary.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped == "[历史医疗关键事实]":
                in_facts = True
                continue
            if stripped == "[历史对话要点]":
                in_facts = False
                continue
            if in_facts and stripped.startswith("- "):
                continue
            in_facts = False
            prior_topics.append(stripped.lstrip("- ").strip())

    # Fold new older user turns into concise topic snippets (deduplicated).
    new_topics: list[str] = []
    for m in messages:
        if m.role is not MessageRole.USER:
            continue
        first_clause = _CLAUSE_SPLIT_RE.split(m.content.strip())[0]
        snippet = _normalize_clause(first_clause or m.content.strip(), max_chars=26)
        if snippet and snippet not in new_topics and snippet not in prior_topics:
            new_topics.append(snippet)

    combined_topics = (prior_topics + new_topics)[-4:]

    # If no clinical facts exist (e.g. generic or short test messages), keep a clean compact recap.
    if not fact_lines:
        recap = "；".join(combined_topics)
        return _truncate_to_token_cap(recap, max_summary_tokens)

    fact_block = "\n".join(fact_lines)
    if not combined_topics:
        return _truncate_to_token_cap(fact_block, max_summary_tokens)

    remaining_tokens = max_summary_tokens - estimate_text_tokens(fact_block) - 10
    if remaining_tokens <= 8:
        return _truncate_to_token_cap(fact_block, max_summary_tokens)

    topic_line = _truncate_to_token_cap("；".join(combined_topics), remaining_tokens)
    if not topic_line:
        return fact_block
    return f"{fact_block}\n[历史对话要点]\n- {topic_line}"


def _truncate_to_token_cap(text: str, max_tokens: int) -> str:
    if not text or max_tokens <= 0:
        return ""
    if estimate_text_tokens(text) <= max_tokens:
        return text
    lo, hi = 1, len(text)
    best = text[:1]
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + "…"
        if estimate_text_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


class ConversationSummarizer:
    """Rolling, budget-aware summarizer over a bounded message history.

    Parameters
    ----------
    generator:
        Injectable summary producer. Defaults to a deterministic clinical-fact
        preserving compressor so the class is safe to use offline without a
        model client; inject a real LLM-backed callable in production.
    recent_turns:
        Number of most recent user turns kept verbatim.
    max_tokens:
        Soft token budget for the recent verbatim window. When exceeded,
        older history is compressed first and excess recent messages are
        trimmed as a last resort.
    max_summary_tokens:
        Hard token ceiling for the rolled summary itself so multi-turn
        compression remains strictly bounded.
    """

    def __init__(
        self,
        generator: SummaryGenerator | None = None,
        *,
        recent_turns: int = 4,
        max_tokens: int = 2000,
        max_summary_tokens: int = 240,
    ) -> None:
        if isinstance(recent_turns, bool) or not isinstance(recent_turns, int) or recent_turns < 0:
            raise ValueError("recent_turns must be a non-negative integer")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if (
            isinstance(max_summary_tokens, bool)
            or not isinstance(max_summary_tokens, int)
            or max_summary_tokens <= 0
        ):
            raise ValueError("max_summary_tokens must be a positive integer")
        self.recent_turns = recent_turns
        self.max_tokens = max_tokens
        self.max_summary_tokens = max_summary_tokens
        self.generator = generator or self._default_generator

    def _default_generator(self, messages: list[ChatMessage], previous_summary: str) -> str:
        """Clinical-fact-preserving bounded compressor."""
        return _format_bounded_summary(
            messages,
            previous_summary,
            max_summary_tokens=self.max_summary_tokens,
        )

    def summarize(
        self,
        messages: list[ChatMessage],
        previous_summary: str = "",
    ) -> SummaryResult:
        """Split ``messages`` into a recent verbatim window plus a rolled summary.

        The returned ``recent_messages`` are the raw tail of the conversation;
        ``summary`` folds the older portion (merged with ``previous_summary``).
        The budget check trims the *recent* window only after the older history
        is already compressed into the summary.
        """
        if not isinstance(messages, list) or any(not isinstance(m, ChatMessage) for m in messages):
            raise TypeError("messages must be a list of ChatMessage")

        tokens_before = _estimate_tokens(messages) + (
            estimate_text_tokens(previous_summary) if previous_summary else 0
        )
        user_turns = count_turns(messages)
        recent = _recent_window(messages, self.recent_turns)
        older = messages[: len(messages) - len(recent)]

        summary = previous_summary
        if older:
            summary = self.generator(older, previous_summary or "")

        recent = _enforce_budget(recent, self.max_tokens)
        compressed = count_turns(older)
        pinned_facts = extract_clinical_facts(older, previous_summary) if older else _parse_pinned_facts(previous_summary)
        pinned_facts = {k: v for k, v in pinned_facts.items() if v}

        tokens_after = _estimate_tokens(recent) + (
            estimate_text_tokens(summary) if summary else 0
        )
        ratio = (
            max(0.0, min(1.0, (tokens_before - tokens_after) / tokens_before))
            if tokens_before > 0
            else 0.0
        )
        return SummaryResult(
            recent_messages=recent,
            summary=summary,
            compressed_turn_count=compressed,
            total_turns=user_turns,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            compression_ratio=round(ratio, 4),
            pinned_facts=pinned_facts,
        )


def _recent_window(messages: list[ChatMessage], recent_turns: int) -> list[ChatMessage]:
    """Keep the last ``recent_turns`` user turns (and interleaved replies) verbatim."""
    if recent_turns == 0:
        return []
    kept: list[ChatMessage] = []
    user_seen = 0
    for message in reversed(messages):
        kept.append(message)
        if message.role is MessageRole.USER:
            user_seen += 1
            if user_seen >= recent_turns:
                break
    kept.reverse()
    return kept


def _enforce_budget(messages: list[ChatMessage], max_tokens: int) -> list[ChatMessage]:
    """Drop the oldest messages until the estimated token count fits the budget.

    Keeps at least the single most recent message so the current turn is never
    discarded even if a single message is oversized.
    """
    if _estimate_tokens(messages) <= max_tokens:
        return list(messages)
    trimmed = list(messages)
    while len(trimmed) > 1 and _estimate_tokens(trimmed) > max_tokens:
        trimmed = trimmed[1:]
    return trimmed
