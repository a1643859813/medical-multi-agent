"""Serializable data structures for the standalone RAG core."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any


def _non_blank(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _string(value: str, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")


@dataclass
class SourceDocument:
    doc_id: str
    title: str
    text: str
    source_type: str = ""
    publisher: str = ""
    source_url: str = ""
    publish_date: str = ""
    version: str = ""
    license_note: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _non_blank(self.doc_id, "doc_id")
        _non_blank(self.title, "title")
        _non_blank(self.text, "text")
        for name in (
            "source_type", "publisher", "source_url", "publish_date", "version", "license_note"
        ):
            _string(getattr(self, name), name)
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dict")
        self.metadata = copy.deepcopy(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    text: str
    title: str
    section_path: list[str]
    chunk_index: int
    char_start: int
    char_end: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("chunk_id", "doc_id", "text", "title"):
            _non_blank(getattr(self, name), name)
        if not isinstance(self.section_path, list) or not all(
            isinstance(item, str) and item.strip() for item in self.section_path
        ):
            if self.section_path != []:
                raise ValueError("section_path must be a list of non-empty strings")
        if isinstance(self.chunk_index, bool) or not isinstance(self.chunk_index, int) or self.chunk_index < 0:
            raise ValueError("chunk_index must be a non-negative integer")
        if isinstance(self.char_start, bool) or not isinstance(self.char_start, int) or self.char_start < 0:
            raise ValueError("char_start must be a non-negative integer")
        if isinstance(self.char_end, bool) or not isinstance(self.char_end, int) or self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dict")
        self.section_path = list(self.section_path)
        self.metadata = copy.deepcopy(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DocumentChunk":
        if not isinstance(value, dict):
            raise TypeError("chunk data must be an object")
        return cls(**value)


@dataclass
class SearchHit:
    chunk: DocumentChunk
    score: float
    rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.chunk, DocumentChunk):
            raise TypeError("chunk must be a DocumentChunk")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise TypeError("score must be numeric")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("rank must start from 1")
        self.score = float(self.score)

    def to_dict(self) -> dict[str, Any]:
        return {"chunk": self.chunk.to_dict(), "score": self.score, "rank": self.rank}


@dataclass
class IndexManifest:
    index_version: str
    created_at: str
    embedding_backend: str
    embedding_model: str
    embedding_dimension: int
    chunker_name: str
    chunker_config: dict[str, Any]
    document_count: int
    chunk_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "index_version", "created_at", "embedding_backend", "embedding_model", "chunker_name"
        ):
            _non_blank(getattr(self, name), name)
        for name in ("embedding_dimension", "document_count", "chunk_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.embedding_dimension == 0:
            raise ValueError("embedding_dimension must be positive")
        if not isinstance(self.chunker_config, dict) or not isinstance(self.metadata, dict):
            raise TypeError("chunker_config and metadata must be dicts")
        self.chunker_config = copy.deepcopy(self.chunker_config)
        self.metadata = copy.deepcopy(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "IndexManifest":
        if not isinstance(value, dict):
            raise TypeError("manifest data must be an object")
        return cls(**value)
