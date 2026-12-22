"""Pure-Python Okapi BM25 sparse index for medical DocumentChunks.

Zero external dependencies; supports in-memory construction from existing
DocumentChunk lists (including already-loaded FaissVectorStore chunks) as well
as optional JSON persistence alongside a FAISS index directory.
"""

from __future__ import annotations

import copy
import json
import math
from collections import Counter
from pathlib import Path
from typing import Callable

from .medical_tokenizer import tokenize_medical
from .schemas import DocumentChunk, SearchHit


class BM25Store:
    """Okapi BM25 inverted index over DocumentChunk objects."""

    backend_name = "bm25"

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize_medical,
        title_boost: int = 2,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be in [0, 1]")
        if title_boost < 0:
            raise ValueError("title_boost must be non-negative")
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer = tokenizer
        self.title_boost = int(title_boost)

        self._chunks: list[DocumentChunk] = []
        self._chunk_ids: set[str] = set()
        self._doc_lengths: list[int] = []
        self._total_length: int = 0
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._df: dict[str, int] = {}

    @property
    def count(self) -> int:
        return len(self._chunks)

    @property
    def avg_doc_length(self) -> float:
        return (self._total_length / len(self._chunks)) if self._chunks else 0.0

    def _chunk_tokens(self, chunk: DocumentChunk) -> list[str]:
        parts: list[str] = []
        if self.title_boost > 0:
            header = " ".join(filter(None, [chunk.title, *chunk.section_path]))
            if header:
                header_tokens = self.tokenizer(header)
                for _ in range(self.title_boost):
                    parts.extend(header_tokens)
        parts.extend(self.tokenizer(chunk.text))
        return parts

    def add(self, chunks: list[DocumentChunk]) -> None:
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")
        if not chunks:
            return
        for chunk in chunks:
            if not isinstance(chunk, DocumentChunk):
                raise TypeError("all chunks must be DocumentChunk objects")
            if chunk.chunk_id in self._chunk_ids:
                raise ValueError(f"duplicate chunk_id in BM25Store: {chunk.chunk_id}")
            doc_idx = len(self._chunks)
            stored = copy.deepcopy(chunk)
            self._chunks.append(stored)
            self._chunk_ids.add(stored.chunk_id)

            tokens = self._chunk_tokens(stored)
            doc_len = len(tokens)
            self._doc_lengths.append(doc_len)
            self._total_length += doc_len

            tf = Counter(tokens)
            for term, freq in tf.items():
                self._postings.setdefault(term, []).append((doc_idx, freq))
                self._df[term] = self._df.get(term, 0) + 1

    @classmethod
    def from_chunks(
        cls,
        chunks: list[DocumentChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize_medical,
        title_boost: int = 2,
    ) -> "BM25Store":
        store = cls(k1=k1, b=b, tokenizer=tokenizer, title_boost=title_boost)
        store.add(chunks)
        return store

    def _idf(self, term: str) -> float:
        n_docs = len(self._chunks)
        df = self._df.get(term, 0)
        if n_docs == 0 or df == 0:
            return 0.0
        # Standard Lucene/Okapi smoothed IDF (strictly positive)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if not self._chunks:
            return []

        q_tokens = self.tokenizer(query)
        if not q_tokens:
            return []

        q_tf = Counter(q_tokens)
        avgdl = self.avg_doc_length or 1.0
        scores: dict[int, float] = {}

        for term, q_weight in q_tf.items():
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            if idf <= 0.0:
                continue
            for doc_idx, tf in postings:
                dl = self._doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                contrib = idf * ((tf * (self.k1 + 1.0)) / denom) * q_weight
                scores[doc_idx] = scores.get(doc_idx, 0.0) + contrib

        if not scores:
            return []

        ranked = sorted(
            (
                (self._chunks[idx].chunk_id, score, self._chunks[idx])
                for idx, score in scores.items()
                if score > 0.0
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return [
            SearchHit(copy.deepcopy(chunk), score, rank)
            for rank, (_, score, chunk) in enumerate(ranked[:top_k], 1)
        ]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "bm25-v1",
            "k1": self.k1,
            "b": self.b,
            "title_boost": self.title_boost,
            "chunks": [c.to_dict() for c in self._chunks],
        }
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        tokenizer: Callable[[str], list[str]] = tokenize_medical,
    ) -> "BM25Store":
        target = Path(path)
        payload = json.loads(target.read_text(encoding="utf-8"))
        chunks = [DocumentChunk.from_dict(item) for item in payload.get("chunks", [])]
        return cls.from_chunks(
            chunks,
            k1=float(payload.get("k1", 1.5)),
            b=float(payload.get("b", 0.75)),
            tokenizer=tokenizer,
            title_boost=int(payload.get("title_boost", 2)),
        )
