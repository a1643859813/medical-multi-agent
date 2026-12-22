"""Strict assembly for a persisted local sentence-transformer/FAISS retriever."""

from __future__ import annotations

from pathlib import Path

from project_paths import resolve_project_path
from .api_embeddings import OpenAICompatibleEmbedder
from .embeddings import SentenceTransformerEmbedder
from .retriever import Retriever
from .reranker import Reranker
from .vector_store import FaissVectorStore


class RAGRuntimeError(RuntimeError):
    """Raised when persisted index and local embedding configuration disagree."""


def _resolved_local_path(value: str | Path, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be an explicit local path")
    path = resolve_project_path(value)
    if not path.exists():
        raise FileNotFoundError(f"{name} does not exist locally")
    return path


def create_retriever(
    index_dir: str | Path,
    embedding_model_path: str | Path,
    device: str = "cpu",
    batch_size: int = 16,
    *,
    retrieval_mode: str = "dense",
    rrf_k: int = 60,
) -> Retriever:
    """Load a compatible FAISS index and its explicitly local embedding model."""

    root = _resolved_local_path(index_dir, "index_dir")
    if not root.is_dir():
        raise NotADirectoryError("index_dir must be a directory")
    for name in ("manifest.json", "chunks.jsonl", "index.faiss"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"missing persisted index file: {name}")

    model_path = _resolved_local_path(embedding_model_path, "embedding_model_path")
    store = FaissVectorStore.load(root)
    manifest = store.manifest
    if manifest is None:
        raise RAGRuntimeError("persisted index manifest is missing")
    if manifest.index_version != "rag-index-v1":
        raise RAGRuntimeError("persisted index version is incompatible")
    if manifest.embedding_backend != "sentence-transformers":
        raise RAGRuntimeError("persisted index embedding backend is incompatible")
    try:
        manifest_model = resolve_project_path(manifest.embedding_model)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RAGRuntimeError("persisted embedding model path is invalid") from exc
    if manifest_model != model_path:
        raise RAGRuntimeError("embedding model path does not match persisted index")
    if store.count != manifest.chunk_count:
        raise RAGRuntimeError("persisted chunk count does not match manifest")
    if store.dimension != manifest.embedding_dimension:
        raise RAGRuntimeError("persisted embedding dimension does not match manifest")

    embedder = SentenceTransformerEmbedder(
        str(model_path),
        device=device,
        batch_size=batch_size,
    )
    if embedder.dimension != manifest.embedding_dimension:
        raise RAGRuntimeError("local embedding model dimension does not match persisted index")
    return Retriever(
        embedder,
        store,
        retrieval_mode=retrieval_mode,
        rrf_k=rrf_k,
    )


def create_openai_compatible_retriever(
    index_dir: str | Path,
    *,
    base_url: str,
    model: str,
    api_key_env: str,
    cache_path: str | Path,
    dimensions: int,
    batch_size: int = 10,
    timeout_seconds: float = 60.0,
    max_retries: int = 1,
    reranker: Reranker | None = None,
    reranker_candidate_k: int = 20,
    cache_only: bool = False,
    retrieval_mode: str = "dense",
    rrf_k: int = 60,
) -> Retriever:
    """Load a persisted FAISS index backed by an embedding API.

    Construction validates local index compatibility but does not submit an
    embedding request. The API is contacted only when the returned retriever
    later embeds a query.

    With ``cache_only=True`` the embedder opens the existing cache strictly
    read-only: it never creates the file or its directory, never writes, never
    contacts the network, and raises on the first cache miss instead of falling
    back to the API. The index, model and dimension are validated exactly as in
    the default mode, so both modes share one compatibility contract.
    """

    root = _resolved_local_path(index_dir, "index_dir")
    if not root.is_dir():
        raise NotADirectoryError("index_dir must be a directory")
    for name in ("manifest.json", "chunks.jsonl", "index.faiss"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"missing persisted index file: {name}")

    store = FaissVectorStore.load(root)
    manifest = store.manifest
    if manifest is None:
        raise RAGRuntimeError("persisted index manifest is missing")
    if manifest.index_version != "rag-index-v1":
        raise RAGRuntimeError("persisted index version is incompatible")
    if manifest.embedding_backend != "openai-compatible":
        raise RAGRuntimeError("persisted index embedding backend is incompatible")
    if manifest.embedding_model != model:
        raise RAGRuntimeError("embedding model does not match persisted index")
    if manifest.embedding_dimension != dimensions:
        raise RAGRuntimeError("embedding dimension does not match persisted index")
    if store.count != manifest.chunk_count:
        raise RAGRuntimeError("persisted chunk count does not match manifest")
    if store.dimension != manifest.embedding_dimension:
        raise RAGRuntimeError("persisted embedding dimension does not match manifest")

    embedder = OpenAICompatibleEmbedder(
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        dimensions=dimensions,
        batch_size=batch_size,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        cache_path=resolve_project_path(cache_path),
        cache_only=cache_only,
    )
    if embedder.dimension != manifest.embedding_dimension:
        raise RAGRuntimeError("API embedding dimension does not match persisted index")
    if embedder.model_name != manifest.embedding_model:
        raise RAGRuntimeError("API embedding model does not match persisted index")
    return Retriever(
        embedder,
        store,
        reranker=reranker,
        reranker_candidate_k=reranker_candidate_k,
        retrieval_mode=retrieval_mode,
        rrf_k=rrf_k,
    )
