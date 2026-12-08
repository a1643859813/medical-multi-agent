"""Build a persistent index from already-approved RAG chunks.

This path deliberately does not load source PDFs or run a chunker. It keeps
the selected chunk identifiers and provenance unchanged, embeds the exact
stored text, and delegates persistence to the existing vector-store backend.

``--cache-only`` additionally requires every chunk vector to be present in the
existing embedding cache. The cache is opened strictly read-only, nothing is
created or extended, and the whole corpus is inspected before the first chunk is
embedded, so an incomplete cache fails without leaving a partial index behind.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .schemas import DocumentChunk, IndexManifest


def load_precomputed_chunks(path: str | Path) -> list[DocumentChunk]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError("precomputed chunk file does not exist")
    chunks: list[DocumentChunk] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                chunk = DocumentChunk.from_dict(json.loads(line))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid chunk record at line {line_number}") from exc
            if chunk.chunk_id in seen:
                raise ValueError(f"duplicate chunk_id at line {line_number}")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    if not chunks:
        raise ValueError("precomputed chunk file is empty")
    return chunks


def build_precomputed_index(
    chunks: list[DocumentChunk],
    embedder: Any,
    vector_store: Any,
    index_dir: str | Path,
    *,
    group_size: int = 100,
    progress: Callable[[int, int], None] | None = None,
) -> IndexManifest:
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks must be a non-empty list")
    if any(not isinstance(chunk, DocumentChunk) for chunk in chunks):
        raise TypeError("all chunks must be DocumentChunk objects")
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("duplicate chunk_id")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError("group_size must be a positive integer")

    output = Path(index_dir)
    if output.exists():
        raise FileExistsError("index_dir already exists; refusing to overwrite")

    total = len(chunks)
    for start in range(0, total, group_size):
        group = chunks[start : start + group_size]
        vectors = embedder.embed_documents([chunk.text for chunk in group])
        if not isinstance(vectors, list) or len(vectors) != len(group):
            raise ValueError("embedder output count does not match chunks")
        if any(not isinstance(vector, list) or len(vector) != embedder.dimension for vector in vectors):
            raise ValueError("embedder output dimension is invalid")
        vector_store.add(group, vectors)
        if progress is not None:
            progress(min(start + len(group), total), total)

    if vector_store.count != total or vector_store.dimension != embedder.dimension:
        raise ValueError("vector store count or dimension is inconsistent")

    manifest = IndexManifest(
        index_version="rag-index-v1",
        created_at=datetime.now(timezone.utc).isoformat(),
        embedding_backend="openai-compatible",
        embedding_model=embedder.model_name,
        embedding_dimension=embedder.dimension,
        chunker_name="precomputed-semantic",
        chunker_config={"preserve_chunk_ids": True},
        document_count=len({chunk.doc_id for chunk in chunks}),
        chunk_count=total,
        metadata={"vector_store": getattr(vector_store, "backend_name", type(vector_store).__name__)},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    vector_store.set_manifest(manifest)
    vector_store.save(output)
    return manifest


def _cache_precheck(
    chunks: list[DocumentChunk],
    *,
    cache_path: str | Path,
    model: str,
    dimension: int,
    inspect_cache: Any,
) -> dict[str, Any]:
    """Prove every chunk is already cached before a single byte of index is written.

    A cache-only build may not embed anything new. Checking the whole corpus up
    front turns a mid-build miss into a read-only failure with no partial output.
    """

    inspection = inspect_cache(
        [chunk.text for chunk in chunks],
        cache_path,
        model,
        dimension,
        scope="index_chunks",
    )
    summary = inspection.to_dict()
    summary.pop("missing_keys", None)
    summary.pop("invalid_keys", None)
    summary.pop("duplicate_keys", None)
    return {"ok": inspection.ok, "detail": summary}


def main(
    argv: list[str] | None = None,
    *,
    embedder_cls: Any = None,
    store_cls: Any = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Embed approved precomputed chunks and persist a FAISS index",
    )
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="SEMANTIC_CHUNK_API_KEY")
    parser.add_argument("--dimensions", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--group-size", type=int, default=100)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="require every chunk vector in the cache; never call the API or write the cache",
    )
    args = parser.parse_args(argv)

    if embedder_cls is None:
        from .api_embeddings import OpenAICompatibleEmbedder

        embedder_cls = OpenAICompatibleEmbedder
    if store_cls is None:
        from .vector_store import FaissVectorStore

        store_cls = FaissVectorStore

    try:
        chunks = load_precomputed_chunks(args.chunks)
        precheck = None
        if args.cache_only:
            from .api_embeddings import inspect_cache

            precheck = _cache_precheck(
                chunks,
                cache_path=args.cache,
                model=args.model,
                dimension=args.dimensions,
                inspect_cache=inspect_cache,
            )
            if not precheck["ok"]:
                print(json.dumps({
                    "cache_only": True,
                    "status": "CACHE_INCOMPLETE",
                    "cache_precheck": precheck["detail"],
                    "index_dir": args.index_dir,
                    "chunk_count": len(chunks),
                }, ensure_ascii=False, indent=2))
                return 1
        options = dict(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            dimensions=args.dimensions,
            batch_size=args.batch_size,
            timeout_seconds=args.timeout_seconds,
            max_retries=args.max_retries,
            cache_path=args.cache,
        )
        if args.cache_only:
            options["cache_only"] = True
        embedder = embedder_cls(**options)
        store = store_cls()
        manifest = build_precomputed_index(
            chunks,
            embedder,
            store,
            args.index_dir,
            group_size=args.group_size,
            progress=lambda done, total: print(f"[progress] chunks={done}/{total}", flush=True),
        )
    except Exception as exc:
        print(f"建库未完成：{type(exc).__name__}")
        return 1

    print(json.dumps({
        "document_count": manifest.document_count,
        "chunk_count": manifest.chunk_count,
        "embedding_model": manifest.embedding_model,
        "embedding_dimension": manifest.embedding_dimension,
        "index_dir": args.index_dir,
        "cache_only": args.cache_only,
        "cache_precheck": precheck["detail"] if precheck else None,
        "api_calls": getattr(embedder, "api_calls", None),
        "cache_hits": getattr(embedder, "cache_hits", None),
        "cache_writes": getattr(embedder, "cache_writes", None),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
