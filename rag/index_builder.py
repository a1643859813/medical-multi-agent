"""Build a standalone retrieval index from injected components."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .chunkers import Chunker
from .embeddings import DeterministicHashEmbedder, Embedder, SentenceTransformerEmbedder
from .schemas import IndexManifest, SourceDocument
from .vector_store import FaissVectorStore, InMemoryVectorStore, VectorStore


def build_index(
    documents: list[SourceDocument],
    chunker: Chunker,
    embedder: Embedder,
    vector_store: VectorStore,
    index_dir: str | Path | None = None,
) -> tuple[VectorStore, IndexManifest]:
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a non-empty list")
    if any(not isinstance(document, SourceDocument) for document in documents):
        raise TypeError("all documents must be SourceDocument objects")
    doc_ids = [document.doc_id for document in documents]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("duplicate doc_id")
    chunks = []
    for document in documents:
        produced = chunker.chunk(document)
        if not isinstance(produced, list) or not produced:
            raise ValueError(f"chunker produced no chunks for doc_id: {document.doc_id}")
        chunks.extend(produced)
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("duplicate chunk_id")
    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
    if len(embeddings) != len(chunks):
        raise ValueError("embedder output count does not match chunks")
    if not embeddings or any(len(vector) != embedder.dimension for vector in embeddings):
        raise ValueError("embedder output dimension is invalid")
    vector_store.add(chunks, embeddings)
    if vector_store.count != len(chunks) or vector_store.dimension != embedder.dimension:
        raise ValueError("vector store count or dimension is inconsistent")
    manifest = IndexManifest(
        index_version="rag-index-v1",
        created_at=datetime.now(timezone.utc).isoformat(),
        embedding_backend=_embedding_backend(embedder),
        embedding_model=embedder.model_name,
        embedding_dimension=embedder.dimension,
        chunker_name=getattr(chunker, "name", type(chunker).__name__),
        chunker_config=dict(getattr(chunker, "config", {})),
        document_count=len(documents),
        chunk_count=len(chunks),
        metadata={"vector_store": getattr(vector_store, "backend_name", type(vector_store).__name__)},
    )
    if index_dir is not None:
        if isinstance(vector_store, InMemoryVectorStore):
            raise ValueError("memory vector store is non-persistent; omit index_dir")
        root = Path(index_dir)
        if root.exists():
            raise FileExistsError("index_dir already exists; refusing to overwrite")
        root.mkdir(parents=True, exist_ok=False)
        if hasattr(vector_store, "set_manifest"):
            vector_store.set_manifest(manifest)  # type: ignore[attr-defined]
        vector_store.save(root)
    return vector_store, manifest


def _embedding_backend(embedder: Embedder) -> str:
    if isinstance(embedder, DeterministicHashEmbedder):
        return "hash"
    if isinstance(embedder, SentenceTransformerEmbedder):
        return "sentence-transformers"
    return type(embedder).__name__
