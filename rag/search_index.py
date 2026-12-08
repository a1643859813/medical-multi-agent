"""CLI for querying a persisted FAISS RAG index."""

from __future__ import annotations

import argparse
import json

from .embeddings import DeterministicHashEmbedder, SentenceTransformerEmbedder
from .retriever import Retriever
from .vector_store import FaissVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="查询本地FAISS索引；只返回来源片段，不生成医疗回答")
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--score-threshold", type=float)
    parser.add_argument("--embedding-backend", choices=("hash", "sentence-transformers"), required=True)
    parser.add_argument(
        "--embedding-model",
        help="sentence-transformers模式必填；远程模型名可能触发下载，优先使用显式本地路径",
    )
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.embedding_backend == "sentence-transformers" and not args.embedding_model:
        print("查询未完成：sentence-transformers模式需要--embedding-model")
        return 2
    try:
        store = FaissVectorStore.load(args.index_dir)
        manifest = store.manifest
        if manifest is None or manifest.embedding_backend != args.embedding_backend:
            raise ValueError("embedding backend does not match index manifest")
        embedder = (
            DeterministicHashEmbedder(manifest.embedding_dimension)
            if args.embedding_backend == "hash"
            else SentenceTransformerEmbedder(args.embedding_model, device=args.device)
        )
        if embedder.dimension != manifest.embedding_dimension:
            raise ValueError("query embedding dimension does not match index")
        hits = Retriever(embedder, store).retrieve(
            args.query,
            top_k=args.top_k,
            score_threshold=args.score_threshold,
        )
    except Exception as exc:
        print(f"查询未完成：{type(exc).__name__}")
        return 1
    output = []
    for hit in hits:
        metadata = hit.chunk.metadata
        output.append({
            "rank": hit.rank,
            "score": hit.score,
            "chunk_id": hit.chunk.chunk_id,
            "doc_id": hit.chunk.doc_id,
            "title": hit.chunk.title,
            "section_path": hit.chunk.section_path,
            "text_preview": hit.chunk.text[:200],
            "source_url": metadata.get("source_url", ""),
            "publisher": metadata.get("publisher", ""),
            "publish_date": metadata.get("publish_date", ""),
        })
    print(json.dumps(output, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
