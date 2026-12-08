"""CLI for building an explicitly configured local RAG index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chunkers import SectionAwareChunker
from .embeddings import DeterministicHashEmbedder, SentenceTransformerEmbedder
from .index_builder import build_index
from .loaders import load_documents
from .vector_store import FaissVectorStore, InMemoryVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建独立RAG索引；不生成医疗回答或准确率")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--index-dir")
    parser.add_argument("--chunker", choices=("section",), default="section")
    parser.add_argument("--max-chars", type=int, default=600)
    parser.add_argument("--overlap-chars", type=int, default=80)
    parser.add_argument("--min-chunk-chars", type=int, default=80)
    parser.add_argument("--embedding-backend", choices=("hash", "sentence-transformers"), default="hash")
    parser.add_argument(
        "--embedding-model",
        help="远程模型名可能触发下载，因此本工具禁止；必须使用显式本地路径，不自动下载模型",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--vector-store", choices=("memory", "faiss"), default="memory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_path: Path | None = None
    if args.embedding_backend == "sentence-transformers":
        if not args.embedding_model:
            print("建库未完成：sentence-transformers模式需要--embedding-model")
            return 2
        model_path = Path(args.embedding_model).expanduser().resolve()
        if not model_path.exists():
            print("建库未完成：embedding-model必须是已存在的本地路径")
            return 2
    if args.vector_store == "faiss" and not args.index_dir:
        print("建库未完成：faiss模式需要--index-dir")
        return 2
    if args.vector_store == "memory" and args.index_dir:
        print("建库未完成：memory模式不持久化，请省略--index-dir")
        return 2
    try:
        documents = load_documents(args.manifest)
        chunker = SectionAwareChunker(args.max_chars, args.overlap_chars, args.min_chunk_chars)
        embedder = (
            DeterministicHashEmbedder()
            if args.embedding_backend == "hash"
            else SentenceTransformerEmbedder(
                str(model_path), device=args.device, batch_size=args.batch_size
            )
        )
        store = InMemoryVectorStore() if args.vector_store == "memory" else FaissVectorStore()
        _, manifest = build_index(documents, chunker, embedder, store, args.index_dir)
    except Exception as exc:
        print(f"建库未完成：{type(exc).__name__}")
        return 1
    print(json.dumps({
        "document_count": manifest.document_count,
        "chunk_count": manifest.chunk_count,
        "embedding_backend": manifest.embedding_backend,
        "embedding_model": manifest.embedding_model,
        "embedding_dimension": manifest.embedding_dimension,
        "vector_store": args.vector_store,
        "index_dir": args.index_dir,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
