"""Deterministic ICD-10 candidate matching; it never diagnoses a user."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .schemas import ICD10Candidate, ICD10Entry


def _text(value: str) -> str:
    return re.sub(r"[\s\-_.，。；;、/]+", "", value.strip().lower())


def _code(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


class ICD10SearchIndex:
    def __init__(self, entries: list[ICD10Entry]) -> None:
        if not isinstance(entries, list) or any(not isinstance(item, ICD10Entry) for item in entries):
            raise TypeError("entries must be a list of ICD10Entry")
        self.entries = list(entries)

    def search(self, query: str, top_k: int = 5) -> list[ICD10Candidate]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query_text = _text(query)
        embedded_codes = {
            _code(value) for value in re.findall(r"(?i)(?<![A-Z0-9])[A-Z]\d{2}(?:\.\d{1,4})?(?![A-Z0-9])", query)
        }
        whole_query_code = _code(query)
        scored: list[ICD10Candidate] = []
        for entry in self.entries:
            match_type, score = self._score(
                entry, query_text, whole_query_code, embedded_codes
            )
            if score < 0.45:
                continue
            hierarchy = tuple(dict.fromkeys(value for value in (entry.category, entry.parent_code, entry.code) if value))
            scored.append(ICD10Candidate(
                entry.code, entry.name, entry.category, entry.parent_code,
                hierarchy, match_type, score,
            ))
        scored.sort(key=lambda item: (-item.score, item.code, item.name))
        return scored[:top_k]

    @staticmethod
    def _score(
        entry: ICD10Entry,
        query_text: str,
        whole_query_code: str,
        embedded_codes: set[str],
    ) -> tuple[str, float]:
        entry_code = _code(entry.code)
        if entry_code == whole_query_code or entry_code in embedded_codes:
            return "code_exact", 1.0
        name = _text(entry.name)
        aliases = [_text(alias) for alias in entry.aliases]
        if query_text == name:
            return "name_exact", 0.98
        if query_text in aliases:
            return "alias_exact", 0.96
        fields = [name, *aliases, _text(entry.description)]
        if any(query_text in field or field in query_text for field in fields if field):
            return "keyword", 0.86
        ratio = max((SequenceMatcher(None, query_text, field).ratio() for field in fields if field), default=0.0)
        return "fuzzy", round(0.75 * ratio, 6)


def search_icd10(
    query: str, top_k: int = 5, entries: list[ICD10Entry] | None = None
) -> list[ICD10Candidate]:
    return ICD10SearchIndex(list(entries or [])).search(query, top_k)
