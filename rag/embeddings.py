"""Embedding interfaces and offline/test adapters.

DeterministicHashEmbedder validates the RAG engineering flow only. It is not a
semantic embedding model and does not demonstrate retrieval or medical quality.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Protocol


class Embedder(Protocol):
    @property
    def dimension(self) -> int:
        ...

    @property
    def model_name(self) -> str:
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


def _validate_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("embedding text must be a non-empty string")
    return text.strip()


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        raise ValueError("embedding vector has zero norm")
    return [float(value / norm) for value in vector]


class DeterministicHashEmbedder:
    """Stable lexical hashing for offline plumbing tests, not semantic search."""

    model_name = "deterministic-hash-v1"

    def __init__(self, dimension: int = 128) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list")
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        clean = _validate_text(text).lower()
        vector = [0.0] * self.dimension
        for token in self._tokens(clean):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:8], "big") % self.dimension
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[bucket] += sign
        return _normalize(vector)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        tokens: list[str] = []
        for group in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text):
            if re.fullmatch(r"[\u3400-\u9fff]+", group):
                tokens.extend(group)
                tokens.extend(group[index:index + 2] for index in range(len(group) - 1))
            else:
                tokens.append(group)
        return tokens or [text]


class SentenceTransformerEmbedder:
    """Lazy adapter for a caller-provided local path or explicit model name."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        if not isinstance(model_name_or_path, str) or not model_name_or_path.strip():
            raise ValueError("model_name_or_path must be explicitly provided")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(normalize_embeddings, bool):
            raise TypeError("normalize_embeddings must be boolean")
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model: Any = None
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        return self.model_name_or_path

    @property
    def dimension(self) -> int:
        model = self._ensure_model()
        if self._dimension is None:
            value = model.get_sentence_embedding_dimension()
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise RuntimeError("sentence-transformers returned an invalid dimension")
            self._dimension = value
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list")
        clean = [_validate_text(text) for text in texts]
        if not clean:
            return []
        model = self._ensure_model()
        encoded = model.encode(
            clean,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        values = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        vectors = [[float(item) for item in row] for row in values]
        self._validate_vectors(vectors)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        return vectors[0]

    def _ensure_model(self) -> Any:
        if self._model is None:
            from pathlib import Path
            model_path = Path(self.model_name_or_path)
            if not model_path.is_dir():
                raise RuntimeError("local embedding model path does not exist; automatic download is disabled")
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for a local embedding model; use hash backend for tests"
                ) from exc
            try:
                self._model = SentenceTransformer(str(model_path), device=self.device, local_files_only=True)
            except TypeError:
                self._model = SentenceTransformer(str(model_path), device=self.device)
        return self._model

    def _validate_vectors(self, vectors: list[list[float]]) -> None:
        if not vectors:
            return
        dimension = len(vectors[0])
        if dimension <= 0 or any(len(vector) != dimension for vector in vectors):
            raise RuntimeError("sentence-transformers returned inconsistent dimensions")
        if self._dimension is not None and dimension != self._dimension:
            raise RuntimeError("sentence-transformers dimension changed")
        self._dimension = dimension
