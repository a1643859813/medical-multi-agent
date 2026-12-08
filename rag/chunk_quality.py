"""Deterministic chunk-boundary quality signals.

The scorer is an engineering heuristic.  It does not assess medical truth and
never stores source text in its result objects.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .schemas import DocumentChunk, SourceDocument


@dataclass(frozen=True)
class ChunkQualityConfig:
    short_chars: int = 200
    long_chars: int = 1200
    suspicious_threshold: float = 0.45
    repeated_line_min_occurrences: int = 3

    def __post_init__(self) -> None:
        for name in ("short_chars", "long_chars", "repeated_line_min_occurrences"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.short_chars <= 0 or self.long_chars <= self.short_chars:
            raise ValueError("chunk quality lengths must satisfy 0 < short < long")
        if self.repeated_line_min_occurrences < 2:
            raise ValueError("repeated_line_min_occurrences must be at least 2")
        if isinstance(self.suspicious_threshold, bool) or not isinstance(
            self.suspicious_threshold, (int, float)
        ):
            raise TypeError("suspicious_threshold must be numeric")
        if not 0 < float(self.suspicious_threshold) <= 1:
            raise ValueError("suspicious_threshold must be in (0, 1]")


@dataclass(frozen=True)
class ChunkQualityResult:
    chunk_id: str
    score: float
    issue_codes: tuple[str, ...]
    suspicious: bool


class ChunkQualityScorer:
    """Score local structural symptoms without calling a model."""

    _COMPLETE_ENDINGS = frozenset("。！？!?；;：:\n）】》\"'”’")
    _INCOMPLETE_START = re.compile(r"^(?:[，,、；;：:）)】》]|且|并且|但是|其中|此外|因此)")
    _LIST_MARKER_AT_END = re.compile(r"(?:^|\n)\s*(?:\d+|[一二三四五六七八九十]+)[.、）)]\s*$")

    def __init__(self, config: ChunkQualityConfig | None = None) -> None:
        self.config = config or ChunkQualityConfig()

    def score(
        self,
        document: SourceDocument,
        chunks: list[DocumentChunk],
    ) -> list[ChunkQualityResult]:
        if not isinstance(document, SourceDocument):
            raise TypeError("document must be a SourceDocument")
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("chunks must be a non-empty list")
        repeated_lines = self._repeated_lines(document.text)
        results: list[ChunkQualityResult] = []
        previous_end: int | None = None
        for chunk in chunks:
            self._validate_chunk(document, chunk)
            issues: list[str] = []
            score = 0.0
            length = len(chunk.text)
            if length < self.config.short_chars:
                issues.append("TOO_SHORT")
                score += 0.35
            if length > self.config.long_chars:
                issues.append("TOO_LONG")
                score += 0.50
            stripped = chunk.text.strip()
            if chunk.char_start > 0 and self._INCOMPLETE_START.match(stripped):
                issues.append("INCOMPLETE_START")
                score += 0.20
            if (
                chunk.char_end < len(document.text)
                and stripped
                and stripped[-1] not in self._COMPLETE_ENDINGS
            ):
                issues.append("INCOMPLETE_END")
                score += 0.25
            if repeated_lines and any(
                line.strip() in repeated_lines
                for line in chunk.text.splitlines()
                if line.strip()
            ):
                issues.append("HEADER_FOOTER_NOISE")
                score += 0.25
            if self._has_table_boundary(chunk.text):
                issues.append("TABLE_BOUNDARY")
                score += 0.25
            if self._LIST_MARKER_AT_END.search(stripped):
                issues.append("NUMBERED_ITEM_SPLIT")
                score += 0.20
            if not chunk.section_path and re.search(r"(?m)^#{1,3}\s+", document.text):
                issues.append("SECTION_CONTEXT_MISSING")
                score += 0.10
            if previous_end is not None:
                overlaps_previous = previous_end > chunk.char_start
                omitted_text = (
                    document.text[previous_end:chunk.char_start]
                    if previous_end < chunk.char_start
                    else ""
                )
                if overlaps_previous or (
                    omitted_text.strip()
                    and not self._only_structural_headings(omitted_text)
                ):
                    issues.append("BOUNDARY_DISCONTINUITY")
                    score += 0.20
            previous_end = chunk.char_end
            bounded = round(min(score, 1.0), 3)
            results.append(ChunkQualityResult(
                chunk_id=chunk.chunk_id,
                score=bounded,
                issue_codes=tuple(issues),
                suspicious=bounded >= float(self.config.suspicious_threshold),
            ))
        return results

    @staticmethod
    def _only_structural_headings(text: str) -> bool:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return bool(lines) and all(
            re.fullmatch(r"#{1,6}\s+\S.*", line) is not None
            for line in lines
        )

    def _repeated_lines(self, text: str) -> set[str]:
        counts = Counter(
            line.strip()
            for line in text.splitlines()
            if 4 <= len(line.strip()) <= 120 and not line.lstrip().startswith("#")
        )
        return {
            line for line, count in counts.items()
            if count >= self.config.repeated_line_min_occurrences
        }

    @staticmethod
    def _has_table_boundary(text: str) -> bool:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        table_lines = [line for line in lines if line.count("|") >= 2 or line.count("\t") >= 2]
        return bool(table_lines) and len(table_lines) != len(lines)

    @staticmethod
    def _validate_chunk(document: SourceDocument, chunk: DocumentChunk) -> None:
        if not isinstance(chunk, DocumentChunk):
            raise TypeError("chunks must contain DocumentChunk objects")
        if chunk.doc_id != document.doc_id:
            raise ValueError("chunk belongs to a different document")
        if chunk.text != document.text[chunk.char_start:chunk.char_end]:
            raise ValueError("chunk must be an exact source slice")
