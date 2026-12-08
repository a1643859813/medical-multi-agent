"""Export the fixed SectionAware Core39 retrieval baseline offline."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Sequence

from .chunkers import SectionAwareChunker
from .loaders import load_documents
from .schemas import DocumentChunk, SourceDocument


_CHUNKER_CONFIG = {
    "max_chars": 600,
    "overlap_chars": 80,
    "min_chunk_chars": 80,
}


def _resolve_input(root: Path, raw: str, label: str) -> Path:
    path = Path(raw)
    resolved = (path if path.is_absolute() else root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError(f"{label} must stay inside project_root") from None
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved.name}")
    return resolved


def _resolve_output(root: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("output_dir must be a safe project-relative path")
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError("output_dir must be a safe project-relative path") from None
    return resolved


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_selection(path: Path) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid selection JSON at line {line_number}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"selection line {line_number} must be an object")
        doc_id = value.get("document_id") or value.get("doc_id")
        if not doc_id and isinstance(value.get("candidate_id"), str):
            doc_id = f"doc_{value['candidate_id']}"
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"selection line {line_number} has no document id")
        if doc_id in seen:
            raise ValueError(f"duplicate selected document: {doc_id}")
        seen.add(doc_id)
        selected.append(doc_id)
    if not selected:
        raise ValueError("selection manifest contains no documents")
    return selected


def _select_documents(
    documents: list[SourceDocument], selected: list[str]
) -> list[SourceDocument]:
    by_id = {document.doc_id: document for document in documents}
    missing = [doc_id for doc_id in selected if doc_id not in by_id]
    if missing:
        raise ValueError(f"unknown selected document: {missing[0]}")
    return [by_id[doc_id] for doc_id in selected]


def _serialize_chunks(chunks: list[DocumentChunk]) -> str:
    return "".join(
        json.dumps(chunk.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        for chunk in chunks
    )


def _summary(documents: list[SourceDocument], chunks: list[DocumentChunk]) -> dict[str, Any]:
    sizes = sorted(len(chunk.text) for chunk in chunks)
    return {
        "status": "DETERMINISTIC BASELINE",
        "documents": len(documents),
        "chunks": len(chunks),
        "total_chars": sum(sizes),
        "p50_chunk_chars": statistics.median(sizes),
        "p90_chunk_chars": sizes[min(len(sizes) - 1, int(len(sizes) * 0.9))],
        "under_100_chunk_count": sum(size < 100 for size in sizes),
        "chunker": "section_aware",
        "chunker_config": dict(_CHUNKER_CONFIG),
        "api_calls": 0,
        "embedding_calls": 0,
        "network_used": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents-manifest", required=True)
    parser.add_argument("--selection-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    project_root: str | Path | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    root = Path(project_root or Path.cwd()).resolve()
    documents_path = _resolve_input(root, args.documents_manifest, "documents_manifest")
    selection_path = _resolve_input(root, args.selection_manifest, "selection_manifest")
    output_dir = _resolve_output(root, args.output_dir)
    documents = _select_documents(
        load_documents(documents_path), _load_selection(selection_path)
    )
    chunker = SectionAwareChunker(**_CHUNKER_CONFIG)
    all_chunks: list[DocumentChunk] = []
    for document in documents:
        chunks = chunker.chunk(document)
        _atomic_write(
            output_dir / "documents" / f"{document.doc_id}.chunks.jsonl",
            _serialize_chunks(chunks),
        )
        all_chunks.extend(chunks)
        print(f"[done] doc={document.doc_id} chunks={len(chunks)}", flush=True)
    if len({chunk.chunk_id for chunk in all_chunks}) != len(all_chunks):
        raise ValueError("duplicate chunk ids in baseline output")
    _atomic_write(output_dir / "baseline_chunks.jsonl", _serialize_chunks(all_chunks))
    _atomic_write(
        output_dir / "summary.json",
        json.dumps(_summary(documents, all_chunks), ensure_ascii=False, indent=2) + "\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
