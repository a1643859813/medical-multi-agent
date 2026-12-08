"""Run constrained semantic chunking for a local document manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from .loaders import load_documents
from .schemas import DocumentChunk, SourceDocument
from .semantic_chunker import SemanticAPIChunker, SemanticChunkingConfig, SemanticProgress


_MANIFEST_SCHEMA_VERSION = 1
_PIPELINE_NAME = "semantic_api_constrained"
_SAFE_DOC_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")


class SemanticProgressReporter:
    """Print bounded, non-sensitive progress for a semantic chunking run."""

    def __init__(
        self,
        *,
        stream: TextIO = sys.stdout,
        block_interval: int = 20,
        seconds_interval: float = 10.0,
    ) -> None:
        self.stream = stream
        self.block_interval = block_interval
        self.seconds_interval = seconds_interval
        self._last_elapsed: dict[str, float] = {}

    def __call__(self, event: SemanticProgress) -> None:
        if event.event_type == "slow_block":
            self._write(
                f"[warning] slow_block doc={event.doc_name} "
                f"block={event.current_block}/{event.total_blocks} "
                f"api_calls={event.api_calls} semantic={event.semantic_blocks} "
                f"fallback={event.fallback_blocks} elapsed={event.elapsed_seconds:.1f}s"
            )
            return
        last_elapsed = self._last_elapsed.get(event.doc_name, 0.0)
        should_print = (
            event.current_block % self.block_interval == 0
            or event.elapsed_seconds - last_elapsed >= self.seconds_interval
            or event.current_block == event.total_blocks
        )
        if not should_print:
            return
        self._last_elapsed[event.doc_name] = event.elapsed_seconds
        self._write(
            f"[progress] doc={event.doc_name} "
            f"block={event.current_block}/{event.total_blocks} "
            f"api_calls={event.api_calls} semantic={event.semantic_blocks} "
            f"fallback={event.fallback_blocks} elapsed={event.elapsed_seconds:.1f}s"
        )

    def done(
        self,
        *,
        doc_name: str,
        status: str,
        chunks: int,
        api_calls: int,
        elapsed_seconds: float,
    ) -> None:
        self._write(
            f"[done] doc={doc_name} status={status} chunks={chunks} "
            f"api_calls={api_calls} elapsed={elapsed_seconds:.1f}s"
        )

    def _write(self, message: str) -> None:
        print(message, file=self.stream, flush=True)


def load_env_file(path: str | Path, requested_key: str) -> bool:
    """Load one exact key from a local dotenv file without interpolation."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", requested_key):
        raise ValueError("requested_key must be an environment-variable name")
    if os.environ.get(requested_key):
        return False
    env_path = Path(path)
    if not env_path.is_file():
        return False
    found: str | None = None
    for line_number, raw_line in enumerate(env_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != requested_key:
            continue
        if found is not None:
            raise ValueError(f"duplicate {requested_key} in dotenv file")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if not value:
            raise ValueError(f"empty {requested_key} in dotenv file at line {line_number}")
        found = value
    if found is None:
        return False
    os.environ[requested_key] = found
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Constrained API semantic chunking")
    parser.add_argument("--config", required=True)
    parser.add_argument("--documents-manifest", required=True)
    parser.add_argument("--selection-manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only validated, complete per-document outputs",
    )
    return parser


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _config_hash(config: SemanticChunkingConfig) -> str:
    return _stable_hash(asdict(config))


def _source_checksum(document: SourceDocument) -> str:
    return _stable_hash(document.to_dict())


def _empty_manifest() -> dict[str, Any]:
    return {
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "pipeline": _PIPELINE_NAME,
        "documents": {},
    }


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return _empty_manifest()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("run manifest is unreadable or invalid") from exc
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != _MANIFEST_SCHEMA_VERSION
        or value.get("pipeline") != _PIPELINE_NAME
        or not isinstance(value.get("documents"), dict)
    ):
        raise ValueError("run manifest schema is incompatible")
    return value


def _serialize_chunks(chunks: list[DocumentChunk]) -> str:
    return "".join(
        json.dumps(item.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        for item in chunks
    )


def _serialize_report(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"


def _load_valid_completed_document(
    *,
    output_dir: Path,
    document: SourceDocument,
    config_hash: str,
    record: Any,
) -> tuple[list[DocumentChunk], dict[str, Any]] | None:
    if not isinstance(record, dict):
        return None
    if record.get("config_hash") != config_hash:
        return None
    if record.get("source_checksum") != _source_checksum(document):
        return None
    count = record.get("chunk_count")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        return None

    documents_dir = output_dir / "documents"
    chunks_path = documents_dir / f"{document.doc_id}.chunks.jsonl"
    report_path = documents_dir / f"{document.doc_id}.report.json"
    if not chunks_path.is_file() or not report_path.is_file():
        return None
    try:
        if _sha256_file(chunks_path) != record.get("chunks_checksum"):
            return None
        if _sha256_file(report_path) != record.get("report_checksum"):
            return None
        chunks = [
            DocumentChunk.from_dict(json.loads(line))
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return None
    if len(chunks) != count or not chunks:
        return None
    if any(item.doc_id != document.doc_id for item in chunks):
        return None
    if len({item.chunk_id for item in chunks}) != len(chunks):
        return None
    if not isinstance(report, dict) or report.get("doc_id") != document.doc_id:
        return None
    if report.get("chunk_count") != count or not isinstance(report.get("status"), str):
        return None
    return chunks, report


def _record_completed_document(
    *,
    manifest: dict[str, Any],
    manifest_path: Path,
    document: SourceDocument,
    config_hash: str,
    chunks_path: Path,
    report_path: Path,
    chunk_count: int,
) -> None:
    manifest["documents"][document.doc_id] = {
        "config_hash": config_hash,
        "source_checksum": _source_checksum(document),
        "chunk_count": chunk_count,
        "chunks_checksum": _sha256_file(chunks_path),
        "report_checksum": _sha256_file(report_path),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )


def _status_counts(reports: list[dict[str, Any]]) -> dict[str, int]:
    statuses = [item.get("status") for item in reports]
    return {
        "semantic_documents": sum(
            status in {"semantic", "semantic_with_block_fallback"}
            for status in statuses
        ),
        "fallback_documents": sum(status != "semantic" for status in statuses),
        "mixed_documents": statuses.count("semantic_with_block_fallback"),
        "block_fallback_documents": sum(
            status in {"semantic_with_block_fallback", "block_fallback"}
            for status in statuses
        ),
        "full_fallback_documents": statuses.count("baseline_fallback"),
    }

def _selected_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    selected: set[str] = set()
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        item = json.loads(raw)
        if not isinstance(item, dict):
            raise ValueError("selection manifest entries must be objects")
        doc_id = item.get("document_id") or item.get("doc_id")
        if not doc_id and isinstance(item.get("candidate_id"), str):
            doc_id = f"doc_{item['candidate_id']}"
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("selection manifest entry has no document id")
        selected.add(doc_id)
    return selected


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = SemanticChunkingConfig.from_json(args.config)
    load_env_file(args.env_file, config.api_key_env)
    documents = load_documents(args.documents_manifest)
    selected = _selected_ids(args.selection_manifest)
    if selected is not None:
        documents = [item for item in documents if item.doc_id in selected]
        missing = selected - {item.doc_id for item in documents}
        if missing:
            raise ValueError(f"selected documents missing from manifest: {len(missing)}")
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("limit must be positive")
        documents = documents[: args.limit]
    if not documents:
        raise ValueError("no documents selected")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    documents_dir = output_dir / "documents"
    documents_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = output_dir / "semantic_chunks.jsonl"
    reports_path = output_dir / "semantic_reports.jsonl"
    manifest_path = output_dir / "run_manifest.json"
    manifest = _load_manifest(manifest_path) if args.resume else _empty_manifest()
    current_config_hash = _config_hash(config)

    all_chunks: list[DocumentChunk] = []
    reports: list[dict[str, Any]] = []
    processed_documents = 0
    skipped_documents = 0
    started = time.perf_counter()
    progress = SemanticProgressReporter()
    chunker = SemanticAPIChunker(config, progress_callback=progress)
    for document in documents:
        if not _SAFE_DOC_ID.fullmatch(document.doc_id):
            raise ValueError(f"unsafe document id: {document.doc_id!r}")
        document_chunks_path = documents_dir / f"{document.doc_id}.chunks.jsonl"
        document_report_path = documents_dir / f"{document.doc_id}.report.json"

        completed = None
        if args.resume:
            completed = _load_valid_completed_document(
                output_dir=output_dir,
                document=document,
                config_hash=current_config_hash,
                record=manifest["documents"].get(document.doc_id),
            )
        if completed is not None:
            chunks, report = completed
            all_chunks.extend(chunks)
            reports.append(report)
            skipped_documents += 1
            print(
                f"[skip] doc={document.title} status={report['status']} "
                f"chunks={len(chunks)} reason=validated_resume",
                flush=True,
            )
            continue

        document_started = time.perf_counter()
        chunks = chunker.chunk(document)
        if not chunks:
            raise RuntimeError(f"semantic chunker returned no chunks for {document.doc_id}")
        report = {
            "doc_id": document.doc_id,
            **chunker.last_report,
            "chunk_count": len(chunks),
        }
        _atomic_write_text(document_chunks_path, _serialize_chunks(chunks))
        _atomic_write_text(document_report_path, _serialize_report(report))
        _record_completed_document(
            manifest=manifest,
            manifest_path=manifest_path,
            document=document,
            config_hash=current_config_hash,
            chunks_path=document_chunks_path,
            report_path=document_report_path,
            chunk_count=len(chunks),
        )
        all_chunks.extend(chunks)
        reports.append(report)
        processed_documents += 1
        progress.done(
            doc_name=document.title,
            status=report["status"],
            chunks=len(chunks),
            api_calls=report.get("api_calls", 0),
            elapsed_seconds=time.perf_counter() - document_started,
        )

    chunk_ids = [item.chunk_id for item in all_chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("duplicate chunk ids detected during final aggregation")
    _atomic_write_text(chunks_path, _serialize_chunks(all_chunks))
    _atomic_write_text(
        reports_path,
        "".join(
            json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
            for item in reports
        ),
    )
    sizes = sorted(len(item.text) for item in all_chunks)
    summary = {
        "documents": len(documents),
        "processed_documents": processed_documents,
        "skipped_documents": skipped_documents,
        "chunks": len(all_chunks),
        **_status_counts(reports),
        "total_chars": sum(sizes),
        "p50_chars": statistics.median(sizes),
        "p90_chars": sizes[min(len(sizes) - 1, int(len(sizes) * 0.9))],
        "under_100_chars": sum(value < 100 for value in sizes),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "chunking_method": _PIPELINE_NAME,
        "model": config.model,
    }
    _atomic_write_text(
        output_dir / "semantic_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

