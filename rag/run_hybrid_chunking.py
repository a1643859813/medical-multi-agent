"""Offline CLI for rule-first hybrid chunking with validated resume."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from .chunk_state import RunCheckpointStore
from .hybrid_chunker import HybridChunker, HybridChunkingConfig
from .loaders import load_documents
from .schemas import SourceDocument


_CONFIG_FIELDS = frozenset({
    "min_chunk_chars",
    "target_chunk_chars",
    "max_chunk_chars",
    "quality_threshold",
})


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_input(project_root: Path, raw: str, label: str) -> Path:
    path = Path(raw)
    resolved = (path if path.is_absolute() else project_root / path).resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError:
        raise ValueError(f"{label} must stay inside project_root") from None
    return resolved


def _resolve_output(project_root: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("output_dir must be a safe project-relative path")
    resolved = (project_root / path).resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError:
        raise ValueError("output_dir must be a safe project-relative path") from None
    return resolved


def _load_config(path: Path) -> HybridChunkingConfig:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("invalid hybrid chunking config JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("hybrid chunking config must be an object")
    unknown = sorted(set(value) - _CONFIG_FIELDS)
    if unknown:
        raise ValueError(f"unknown config field: {unknown[0]}")
    return HybridChunkingConfig(**value)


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
        if not isinstance(value, dict) or set(value) != {"doc_id"}:
            raise ValueError(f"selection line {line_number} must contain only doc_id")
        doc_id = value["doc_id"]
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"invalid selection doc_id at line {line_number}")
        if doc_id in seen:
            raise ValueError(f"duplicate doc_id in selection: {doc_id}")
        seen.add(doc_id)
        selected.append(doc_id)
    if not selected:
        raise ValueError("selection manifest contains no documents")
    return selected


def _select_documents(documents: list[SourceDocument], selected: list[str]) -> list[SourceDocument]:
    by_id = {document.doc_id: document for document in documents}
    missing = [doc_id for doc_id in selected if doc_id not in by_id]
    if missing:
        raise ValueError(f"unknown selected document: {missing[0]}")
    return [by_id[doc_id] for doc_id in selected]


def _checkpoint_record(path: Path, doc_id: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    documents = raw.get("documents", {}) if isinstance(raw, dict) else {}
    record = documents.get(doc_id) if isinstance(documents, dict) else None
    return record if isinstance(record, dict) else None


def _valid_completed_output(output_dir: Path, doc_id: str) -> tuple[bool, dict[str, Any] | None]:
    chunks_path = output_dir / "documents" / f"{doc_id}.chunks.jsonl"
    report_path = output_dir / "documents" / f"{doc_id}.report.json"
    record = _checkpoint_record(output_dir / "run_manifest.json", doc_id)
    if record is None or not chunks_path.is_file() or not report_path.is_file():
        return False, None
    try:
        if _sha256_file(chunks_path) != record.get("output_checksum"):
            return False, None
        chunk_rows = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        count = record.get("chunk_count")
        if (
            not isinstance(report, dict)
            or len(chunk_rows) != count
            or report.get("chunk_count") != count
            or any(row.get("doc_id") != doc_id for row in chunk_rows)
        ):
            return False, None
    except (OSError, UnicodeError, json.JSONDecodeError, AttributeError):
        return False, None
    return True, report


def _aggregate(reports: list[dict[str, Any]], processed: int, skipped: int) -> dict[str, Any]:
    issues: Counter[str] = Counter()
    for report in reports:
        issues.update(report.get("issue_code_counts", {}))
    return {
        "status": "offline_rule_quality",
        "documents": len(reports),
        "processed_documents": processed,
        "skipped_documents": skipped,
        "chunks": sum(int(report.get("chunk_count", 0)) for report in reports),
        "suspicious_chunks": sum(
            int(report.get("suspicious_chunk_count", 0)) for report in reports
        ),
        "merged_short_tails": sum(
            int(report.get("merged_short_tail_count", 0)) for report in reports
        ),
        "issue_code_counts": dict(sorted(issues.items())),
        "api_calls": 0,
        "embedding_calls": 0,
        "llm_repairs": 0,
        "network_used": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--documents-manifest", required=True)
    parser.add_argument("--selection-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None, *, project_root: str | Path | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(project_root or Path.cwd()).resolve()
    config_path = _resolve_input(root, args.config, "config")
    documents_path = _resolve_input(root, args.documents_manifest, "documents_manifest")
    selection_path = _resolve_input(root, args.selection_manifest, "selection_manifest")
    output_dir = _resolve_output(root, args.output_dir)

    config = _load_config(config_path)
    selected = _load_selection(selection_path)
    documents = _select_documents(load_documents(documents_path), selected)
    checkpoint = RunCheckpointStore(output_dir / "run_manifest.json")
    reports: list[dict[str, Any]] = []
    processed = 0
    skipped = 0

    for document in documents:
        if args.resume and checkpoint.is_complete(document.doc_id):
            valid, report = _valid_completed_output(output_dir, document.doc_id)
            if valid and report is not None:
                skipped += 1
                reports.append(report)
                print(f"[skip] doc={document.doc_id} chunks={report['chunk_count']}", flush=True)
                continue

        chunker = HybridChunker(config)
        chunks = chunker.chunk(document)
        report = {
            "document_id": document.doc_id,
            "title": document.title,
            **chunker.last_report,
        }
        chunk_content = "".join(
            json.dumps(chunk.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
            for chunk in chunks
        )
        chunks_path = output_dir / "documents" / f"{document.doc_id}.chunks.jsonl"
        report_path = output_dir / "documents" / f"{document.doc_id}.report.json"
        _atomic_write_text(chunks_path, chunk_content)
        _atomic_write_text(
            report_path,
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        )
        checkpoint.mark_complete(
            document.doc_id,
            chunk_count=len(chunks),
            output_checksum=_sha256_file(chunks_path),
        )
        processed += 1
        reports.append(report)
        print(f"[done] doc={document.doc_id} chunks={len(chunks)} mode=offline", flush=True)

    summary = _aggregate(reports, processed, skipped)
    _atomic_write_text(
        output_dir / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
