"""Vector-store interfaces and explicit memory/FAISS backends."""

from __future__ import annotations

import copy
import json
import math
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol

from .schemas import DocumentChunk, IndexManifest, SearchHit


@contextmanager
def _faiss_openable_target(path: str | Path) -> Iterator[str]:
    """Yield a FAISS-openable ``index.faiss`` path, copying to ASCII temp if needed.

    Never mutates the source file.  When the source is already ASCII the source
    path itself is yielded and nothing is copied.  A temporary copy is removed
    after the context exits.
    """
    path = Path(path)
    try:
        path.as_posix().encode("ascii")
    except UnicodeEncodeError:
        ascii_dir = Path(tempfile.gettempdir()) / "faiss_ascii_staging"
        ascii_dir.mkdir(parents=True, exist_ok=True)
        staging = ascii_dir / path.name
        try:
            shutil.copy2(path, staging)
            yield str(staging)
        finally:
            try:
                staging.unlink(missing_ok=True)
            except OSError:
                pass
    else:
        yield str(path)


class VectorStore(Protocol):
    @property
    def count(self) -> int:
        ...

    @property
    def dimension(self) -> int | None:
        ...

    def add(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        ...

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        ...

    def save(self, index_dir: str | Path) -> None:
        ...


def _validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")


def _validate_vector(vector: list[float], dimension: int | None = None) -> list[float]:
    if not isinstance(vector, list) or not vector:
        raise ValueError("embedding must be a non-empty list")
    values: list[float] = []
    for item in vector:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError("embedding values must be finite numbers")
        values.append(float(item))
    if dimension is not None and len(values) != dimension:
        raise ValueError("embedding dimension mismatch")
    return values


def _cosine(left: list[float], right: list[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("cosine similarity does not accept zero vectors")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


class InMemoryVectorStore:
    """Small deterministic cosine store; vectors never appear in search output."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._embeddings: list[list[float]] = []
        self._dimension: int | None = None

    @property
    def count(self) -> int:
        return len(self._chunks)

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def add(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if not isinstance(chunks, list) or not isinstance(embeddings, list):
            raise TypeError("chunks and embeddings must be lists")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length")
        if not chunks:
            return
        existing_ids = {chunk.chunk_id for chunk in self._chunks}
        prepared: list[list[float]] = []
        dimension = self._dimension
        for chunk, vector in zip(chunks, embeddings):
            if not isinstance(chunk, DocumentChunk):
                raise TypeError("all chunks must be DocumentChunk objects")
            if chunk.chunk_id in existing_ids:
                raise ValueError("duplicate chunk_id in vector store")
            existing_ids.add(chunk.chunk_id)
            values = _validate_vector(vector, dimension)
            if dimension is None:
                dimension = len(values)
            prepared.append(values)
        self._dimension = dimension
        self._chunks.extend(copy.deepcopy(chunks))
        self._embeddings.extend(copy.deepcopy(prepared))

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        _validate_top_k(top_k)
        if not self._chunks:
            _validate_vector(query_embedding)
            return []
        query = _validate_vector(query_embedding, self._dimension)
        scored = [
            (chunk.chunk_id, _cosine(query, vector), chunk)
            for chunk, vector in zip(self._chunks, self._embeddings)
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [
            SearchHit(copy.deepcopy(chunk), score, rank)
            for rank, (_, score, chunk) in enumerate(scored[:top_k], 1)
        ]

    def save(self, index_dir: str | Path) -> None:
        raise NotImplementedError("InMemoryVectorStore is intentionally non-persistent")

    @classmethod
    def load(cls, index_dir: str | Path) -> "InMemoryVectorStore":
        raise NotImplementedError("InMemoryVectorStore is intentionally non-persistent")


class FaissVectorStore:
    """Optional persistent FAISS backend using normalized inner-product search."""

    backend_name = "faiss"

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._dimension: int | None = None
        self._index = None
        self._manifest: IndexManifest | None = None

    @property
    def count(self) -> int:
        return len(self._chunks)

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @property
    def manifest(self) -> IndexManifest | None:
        return copy.deepcopy(self._manifest)

    def set_manifest(self, manifest: IndexManifest) -> None:
        if not isinstance(manifest, IndexManifest):
            raise TypeError("manifest must be an IndexManifest")
        self._manifest = copy.deepcopy(manifest)

    @staticmethod
    def _dependencies():
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("faiss and numpy are required for the faiss vector-store backend") from exc
        return faiss, np

    def add(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if not isinstance(chunks, list) or not isinstance(embeddings, list):
            raise TypeError("chunks and embeddings must be lists")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length")
        if not chunks:
            return
        existing_ids = {chunk.chunk_id for chunk in self._chunks}
        dimension = self._dimension
        prepared: list[list[float]] = []
        for chunk, vector in zip(chunks, embeddings):
            if not isinstance(chunk, DocumentChunk):
                raise TypeError("all chunks must be DocumentChunk objects")
            if chunk.chunk_id in existing_ids:
                raise ValueError("duplicate chunk_id in vector store")
            existing_ids.add(chunk.chunk_id)
            values = _validate_vector(vector, dimension)
            if dimension is None:
                dimension = len(values)
            prepared.append(values)
        faiss, np = self._dependencies()
        matrix = np.asarray(prepared, dtype="float32")
        faiss.normalize_L2(matrix)
        if self._index is None:
            self._index = faiss.IndexFlatIP(dimension)
            self._dimension = dimension
        self._index.add(matrix)
        self._chunks.extend(copy.deepcopy(chunks))

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        _validate_top_k(top_k)
        if not self._chunks:
            _validate_vector(query_embedding)
            return []
        query = _validate_vector(query_embedding, self._dimension)
        faiss, np = self._dependencies()
        matrix = np.asarray([query], dtype="float32")
        faiss.normalize_L2(matrix)
        scores, indices = self._index.search(matrix, min(top_k, self.count))
        values = [
            (self._chunks[int(index)].chunk_id, float(score), self._chunks[int(index)])
            for score, index in zip(scores[0], indices[0])
            if int(index) >= 0
        ]
        values.sort(key=lambda item: (-item[1], item[0]))
        return [
            SearchHit(copy.deepcopy(chunk), score, rank)
            for rank, (_, score, chunk) in enumerate(values, 1)
        ]

    def save(self, index_dir: str | Path) -> None:
        if self._index is None or self._dimension is None or self._manifest is None:
            raise ValueError("faiss index, dimension and manifest must exist before saving")
        root = Path(index_dir)
        if not root.is_dir() or any(root.iterdir()):
            raise ValueError("index_dir must be an existing empty directory")
        faiss, _ = self._dependencies()
        target = root / "index.faiss"
        try:
            target.as_posix().encode("ascii")
        except UnicodeEncodeError:
            # FAISS cannot write a non-ASCII path: write to ASCII staging then
            # move the bytes into place.  The source index is never touched.
            ascii_dir = Path(tempfile.gettempdir()) / "faiss_ascii_staging"
            ascii_dir.mkdir(parents=True, exist_ok=True)
            staging = ascii_dir / f"write_{id(self)}.faiss"
            try:
                faiss.write_index(self._index, str(staging))
                shutil.move(str(staging), target)
            finally:
                try:
                    staging.unlink(missing_ok=True)
                except OSError:
                    pass
        else:
            faiss.write_index(self._index, str(target))
        with (root / "chunks.jsonl").open("w", encoding="utf-8") as handle:
            for chunk in self._chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        (root / "manifest.json").write_text(
            json.dumps(self._manifest.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_dir: str | Path) -> "FaissVectorStore":
        root = Path(index_dir)
        for name in ("index.faiss", "chunks.jsonl", "manifest.json"):
            if not (root / name).is_file():
                raise FileNotFoundError(f"missing FAISS index file: {name}")
        try:
            manifest = IndexManifest.from_dict(
                json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            )
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError("invalid index manifest") from exc
        if manifest.index_version != "rag-index-v1":
            raise ValueError("unsupported index manifest version")
        chunks: list[DocumentChunk] = []
        with (root / "chunks.jsonl").open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    chunks.append(DocumentChunk.from_dict(json.loads(line)))
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    raise ValueError(f"invalid chunk record at line {line_number}") from exc
        faiss, _ = cls._dependencies()
        with _faiss_openable_target(root / "index.faiss") as faiss_path:
            index = faiss.read_index(faiss_path)
        if int(index.d) != manifest.embedding_dimension:
            raise ValueError("FAISS dimension does not match manifest")
        if int(index.ntotal) != len(chunks) or len(chunks) != manifest.chunk_count:
            raise ValueError("FAISS chunk count does not match manifest")
        store = cls()
        store._index = index
        store._dimension = manifest.embedding_dimension
        store._chunks = chunks
        store._manifest = manifest
        return store
