"""Strict isolation formatter for user-reported long-term memories.

Guarantees that user memories are explicitly tagged as non-authoritative
personal history and strips any synthetic citation markers (e.g. ``[1]``) so a
saved memory can NEVER masquerade as a verified clinical guideline citation in
downstream RAG / OutputGuard checks.
"""

from __future__ import annotations

import re

CONTEXT_NOTICE = (
    "【个人历史记忆 · 非医学指南引用】以下是用户过去明确授权保存的历史自述或偏好，"
    "仅作为个性化上下文参考，不代表医学验证、诊断依据或权威指南出处，严禁将其作为引用编号 [n] 输出。"
)

_CITATION_MARKER_RE = re.compile(r"\[(\d{1,4})\]")


def sanitize_memory_value(value: str) -> str:
    """Neutralize bracketed citation markers so memories cannot spoof RAG citations."""
    return _CITATION_MARKER_RE.sub(r"(\1)", str(value or "")).strip()


def build_context(records, max_memories: int = 5, max_context_chars: int = 1200) -> str:
    records = list(records)[:max_memories]
    lines = [CONTEXT_NOTICE]
    for r in records:
        safe_val = sanitize_memory_value(r.value)
        slot = getattr(r, "key", "")
        slot_suffix = f"/{slot}" if slot else ""
        text = f"- {r.memory_type.value}{slot_suffix}（来源：{r.source_type.value}）：{safe_val}"
        if sum(len(x) + 1 for x in lines) + len(text) > max_context_chars:
            break
        lines.append(text)
    return "\n".join(lines) if len(lines) > 1 else ""
