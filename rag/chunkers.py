"""Deterministic, local document chunkers."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from typing import Callable, Protocol

from .schemas import DocumentChunk, SourceDocument


class Chunker(Protocol):
    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        ...


class LLMChunkerProtocol(Protocol):
    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        ...


def stable_chunk_id(
    doc_id: str,
    chunk_index: int,
    section_path: list[str],
    text: str,
) -> str:
    payload = json.dumps(
        [doc_id, chunk_index, section_path, text],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class SectionAwareChunker:
    """Split Markdown sections into bounded, overlapping character spans."""

    name = "section_aware"

    def __init__(
        self,
        max_chars: int = 600,
        overlap_chars: int = 80,
        min_chunk_chars: int = 80,
    ) -> None:
        for value, name in (
            (max_chars, "max_chars"),
            (overlap_chars, "overlap_chars"),
            (min_chunk_chars, "min_chunk_chars"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
        if min_chunk_chars <= 0 or min_chunk_chars > max_chars:
            raise ValueError("min_chunk_chars must satisfy 0 < min_chunk_chars <= max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.min_chunk_chars = min_chunk_chars

    @property
    def config(self) -> dict[str, int]:
        return {
            "max_chars": self.max_chars,
            "overlap_chars": self.overlap_chars,
            "min_chunk_chars": self.min_chunk_chars,
        }

    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        if not isinstance(document, SourceDocument):
            raise TypeError("document must be a SourceDocument")
        spans: list[tuple[list[str], int, int]] = []
        for section_path, start, end in self._sections(document.text):
            spans.extend(self._chunk_section(document.text, section_path, start, end))
        chunks: list[DocumentChunk] = []
        source_metadata = {
            **document.metadata,
            "source_type": document.source_type,
            "publisher": document.publisher,
            "source_url": document.source_url,
            "publish_date": document.publish_date,
            "version": document.version,
            "license_note": document.license_note,
        }
        for index, (section_path, start, end) in enumerate(spans):
            text = document.text[start:end]
            if not text.strip():
                continue
            chunks.append(DocumentChunk(
                chunk_id=stable_chunk_id(document.doc_id, index, section_path, text),
                doc_id=document.doc_id,
                text=text,
                title=document.title,
                section_path=section_path,
                chunk_index=index,
                char_start=start,
                char_end=end,
                metadata=source_metadata,
            ))
        if not chunks:
            raise ValueError("chunker produced no non-empty chunks")
        return chunks

    @staticmethod
    def _sections(text: str) -> list[tuple[list[str], int, int]]:
        sections: list[tuple[list[str], int, int]] = []
        path: list[str] = []
        content_start = 0
        offset = 0
        for line in text.splitlines(keepends=True):
            line_start = offset
            offset += len(line)
            match = re.match(r"^(#{1,3})[ \t]+(.+?)[ \t]*(?:\r?\n)?$", line)
            if not match:
                continue
            if line_start > content_start:
                sections.append((list(path), content_start, line_start))
            level = len(match.group(1))
            title = match.group(2).strip()
            path = path[: level - 1]
            path.append(title)
            content_start = offset
        if content_start < len(text):
            sections.append((list(path), content_start, len(text)))
        return sections or [([], 0, len(text))]

    def _chunk_section(
        self,
        text: str,
        section_path: list[str],
        start: int,
        end: int,
    ) -> list[tuple[list[str], int, int]]:
        start, end = self._trim_span(text, start, end)
        if end <= start:
            return []
        spans: list[tuple[list[str], int, int]] = []
        cursor = start
        while cursor < end:
            remaining = end - cursor
            if remaining <= self.max_chars:
                chunk_end = end
            else:
                target = cursor + self.max_chars
                if end - target < self.min_chunk_chars:
                    target = max(cursor + 1, end - self.min_chunk_chars)
                chunk_end = self._find_boundary(text, cursor, target)
                if chunk_end <= cursor:
                    chunk_end = min(cursor + self.max_chars, end)
            chunk_start, chunk_end = self._trim_span(text, cursor, chunk_end)
            if chunk_end > chunk_start:
                spans.append((list(section_path), chunk_start, chunk_end))
            if chunk_end >= end:
                break
            next_cursor = max(cursor + 1, chunk_end - self.overlap_chars)
            while next_cursor < end and text[next_cursor].isspace():
                next_cursor += 1
            cursor = next_cursor
        return spans

    def _find_boundary(self, text: str, start: int, target: int) -> int:
        minimum = min(target, start + self.min_chunk_chars)
        best = -1
        for delimiter in ("\n\n", "。", "！", "？", "；", ";", "\n"):
            position = text.rfind(delimiter, minimum, target + 1)
            if position >= 0:
                candidate = position + len(delimiter)
                best = max(best, candidate)
        return best if best > start else target

    @staticmethod
    def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end


class CallbackLLMChunker:
    """Adapter for a future caller-supplied chunker; it never invokes a model itself."""

    name = "callback_llm"

    def __init__(self, callback: Callable[[SourceDocument], list[DocumentChunk]]) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        self.callback = callback

    @property
    def config(self) -> dict[str, str]:
        return {"adapter": "caller_supplied_callback"}

    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        raw_chunks = self.callback(document)
        if not isinstance(raw_chunks, list) or not raw_chunks:
            raise ValueError("callback must return a non-empty chunk list")
        normalized: list[DocumentChunk] = []
        for index, chunk in enumerate(raw_chunks):
            if not isinstance(chunk, DocumentChunk):
                raise TypeError("callback entries must be DocumentChunk objects")
            if chunk.doc_id != document.doc_id:
                raise ValueError("callback chunk belongs to a different document")
            normalized.append(replace(
                chunk,
                chunk_id=stable_chunk_id(document.doc_id, index, chunk.section_path, chunk.text),
                chunk_index=index,
            ))
        return normalized
