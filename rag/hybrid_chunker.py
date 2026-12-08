"""Offline rule-first chunking with local quality annotations."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .chunk_quality import ChunkQualityConfig, ChunkQualityScorer
from .chunkers import SectionAwareChunker
from .schemas import DocumentChunk, SourceDocument


class BaselineChunker(Protocol):
    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        ...


@dataclass(frozen=True)
class HybridChunkingConfig:
    min_chunk_chars: int = 400
    target_chunk_chars: int = 800
    max_chunk_chars: int = 1200
    quality_threshold: float = 0.45

    def __post_init__(self) -> None:
        for name in ("min_chunk_chars", "target_chunk_chars", "max_chunk_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if not 1 <= self.min_chunk_chars <= self.target_chunk_chars <= self.max_chunk_chars:
            raise ValueError("chunk sizes must satisfy 1 <= min <= target <= max")
        if isinstance(self.quality_threshold, bool) or not isinstance(
            self.quality_threshold, (int, float)
        ):
            raise TypeError("quality_threshold must be numeric")
        if not 0 < float(self.quality_threshold) <= 1:
            raise ValueError("quality_threshold must be in (0, 1]")


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    section_path: tuple[str, ...]
    source_chunk_ids: tuple[str, ...]


class HybridChunker:
    """Keep deterministic boundaries and repair only safe short tails locally."""

    name = "hybrid_rule_quality_v1"

    def __init__(
        self,
        config: HybridChunkingConfig | None = None,
        *,
        baseline_chunker: BaselineChunker | None = None,
    ) -> None:
        self.config = config or HybridChunkingConfig()
        self.baseline = baseline_chunker or SectionAwareChunker(
            max_chars=self.config.max_chunk_chars,
            overlap_chars=0,
            min_chunk_chars=self.config.min_chunk_chars,
        )
        self.scorer = ChunkQualityScorer(ChunkQualityConfig(
            short_chars=self.config.min_chunk_chars,
            long_chars=self.config.max_chunk_chars,
            suspicious_threshold=self.config.quality_threshold,
        ))
        self.last_report: dict[str, object] = {}

    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        if not isinstance(document, SourceDocument):
            raise TypeError("document must be a SourceDocument")
        baseline = self.baseline.chunk(document)
        spans = self._baseline_spans(document, baseline)
        merged = self._merge_short_tails(spans)
        chunks = self._materialize(document, merged)
        quality = self.scorer.score(document, chunks)
        issue_counts = Counter(
            issue
            for result in quality
            for issue in result.issue_codes
        )
        self.last_report = {
            "status": "offline_rule_quality",
            "baseline_chunk_count": len(baseline),
            "chunk_count": len(chunks),
            "merged_short_tail_count": len(baseline) - len(chunks),
            "suspicious_chunk_count": sum(item.suspicious for item in quality),
            "issue_code_counts": dict(sorted(issue_counts.items())),
            "api_calls": 0,
            "llm_repairs": 0,
            "embedding_calls": 0,
            "chunking_method": self.name,
        }
        return chunks

    @staticmethod
    def _baseline_spans(
        document: SourceDocument,
        chunks: list[DocumentChunk],
    ) -> list[_Span]:
        if not chunks:
            raise ValueError("baseline chunker produced no chunks")
        ordered = sorted(chunks, key=lambda item: (item.char_start, item.char_end))
        spans: list[_Span] = []
        for chunk in ordered:
            if chunk.doc_id != document.doc_id:
                raise ValueError("baseline chunk belongs to a different document")
            if chunk.text != document.text[chunk.char_start:chunk.char_end]:
                raise ValueError("baseline chunk must be an exact source slice")
            spans.append(_Span(
                chunk.char_start,
                chunk.char_end,
                tuple(chunk.section_path),
                (chunk.chunk_id,),
            ))
        return spans

    def _merge_short_tails(self, spans: list[_Span]) -> list[_Span]:
        merged: list[_Span] = []
        for span in spans:
            if (
                span.end - span.start < self.config.min_chunk_chars
                and merged
                and merged[-1].end == span.start
                and merged[-1].section_path == span.section_path
                and span.end - merged[-1].start <= self.config.max_chunk_chars
            ):
                previous = merged.pop()
                merged.append(_Span(
                    previous.start,
                    span.end,
                    previous.section_path,
                    previous.source_chunk_ids + span.source_chunk_ids,
                ))
            else:
                merged.append(span)
        return merged

    def _materialize(
        self,
        document: SourceDocument,
        spans: list[_Span],
    ) -> list[DocumentChunk]:
        sections = SectionAwareChunker._sections(document.text)
        source_metadata = {
            **document.metadata,
            "source_type": document.source_type,
            "publisher": document.publisher,
            "source_url": document.source_url,
            "publish_date": document.publish_date,
            "version": document.version,
            "license_note": document.license_note,
        }
        chunks: list[DocumentChunk] = []
        for index, span in enumerate(spans):
            text = document.text[span.start:span.end]
            parent_path, parent_start, parent_end = self._parent_section(
                sections, span.start, len(document.text)
            )
            parent_id = self._parent_id(
                document.doc_id, parent_path, parent_start, parent_end
            )
            payload = json.dumps(
                [self.name, document.doc_id, index, span.start, span.end, parent_id, text],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            metadata = {
                **source_metadata,
                "chunking_method": self.name,
                "parent_section_id": parent_id,
                "parent_char_start": parent_start,
                "parent_char_end": parent_end,
                "source_chunk_ids": list(span.source_chunk_ids),
            }
            chunks.append(DocumentChunk(
                chunk_id=hashlib.sha256(payload).hexdigest(),
                doc_id=document.doc_id,
                text=text,
                title=document.title,
                section_path=list(span.section_path),
                chunk_index=index,
                char_start=span.start,
                char_end=span.end,
                metadata=metadata,
            ))
        if not chunks:
            raise ValueError("hybrid chunker produced no chunks")
        return chunks

    @staticmethod
    def _parent_section(
        sections: list[tuple[list[str], int, int]],
        position: int,
        document_end: int,
    ) -> tuple[list[str], int, int]:
        for path, start, end in sections:
            if start <= position < end:
                return list(path), start, end
        return [], 0, document_end

    @staticmethod
    def _parent_id(
        doc_id: str,
        section_path: list[str],
        start: int,
        end: int,
    ) -> str:
        payload = json.dumps(
            ["parent_section_v1", doc_id, section_path, start, end],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
