"""Text-free cache and atomic run checkpoints for hybrid chunking."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")
_ERROR_CODE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def build_boundary_cache_key(
    *,
    pipeline_version: str,
    model_name: str,
    config_hash: str,
    document_checksum: str,
    window_text: str,
    candidate_offsets: list[int],
) -> str:
    for value, name in (
        (pipeline_version, "pipeline_version"),
        (model_name, "model_name"),
        (window_text, "window_text"),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be non-empty")
    _require_sha256(config_hash, "config_hash")
    _require_sha256(document_checksum, "document_checksum")
    if (
        not isinstance(candidate_offsets, list)
        or not candidate_offsets
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in candidate_offsets)
        or candidate_offsets != sorted(set(candidate_offsets))
    ):
        raise ValueError("candidate_offsets must be unique sorted non-negative integers")
    payload = json.dumps(
        [
            pipeline_version,
            model_name,
            config_hash,
            document_checksum,
            hashlib.sha256(window_text.encode("utf-8")).hexdigest(),
            candidate_offsets,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class BoundaryDecision:
    key: str
    candidate_id: int | None
    status: str
    model_name: str
    elapsed_ms: float
    error_code: str
    created_at: str


class BoundaryDecisionCache:
    _ALLOWED_STATUS = frozenset({"selected", "fallback"})

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._items: dict[str, BoundaryDecision] = {}
        self._load()

    def get(self, key: str) -> BoundaryDecision | None:
        _require_sha256(key, "key")
        return self._items.get(key)

    def put(
        self,
        key: str,
        *,
        candidate_id: int | None,
        status: str,
        model_name: str,
        elapsed_ms: float = 0.0,
        error_code: str = "",
    ) -> BoundaryDecision:
        _require_sha256(key, "key")
        if status not in self._ALLOWED_STATUS:
            raise ValueError("unsupported boundary cache status")
        if status == "selected":
            if isinstance(candidate_id, bool) or not isinstance(candidate_id, int) or candidate_id <= 0:
                raise ValueError("selected decisions require a positive candidate_id")
        elif candidate_id is not None:
            raise ValueError("fallback decisions cannot contain candidate_id")
        if not isinstance(model_name, str) or not model_name or len(model_name) > 200:
            raise ValueError("model_name must be non-empty and bounded")
        if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, (int, float)) or elapsed_ms < 0:
            raise ValueError("elapsed_ms must be non-negative")
        if error_code and not _ERROR_CODE.fullmatch(error_code):
            raise ValueError("error_code must be a fixed uppercase code")
        decision = BoundaryDecision(
            key=key,
            candidate_id=candidate_id,
            status=status,
            model_name=model_name,
            elapsed_ms=round(float(elapsed_ms), 3),
            error_code=error_code,
            created_at=_utc_now(),
        )
        self._items[key] = decision
        self._write()
        return decision

    def _load(self) -> None:
        if not self.path.is_file():
            return
        for line_number, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
                decision = BoundaryDecision(**item)
                _require_sha256(decision.key, "key")
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid boundary cache record at line {line_number}") from exc
            self._items[decision.key] = decision

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        content = "".join(
            json.dumps(asdict(self._items[key]), ensure_ascii=False, separators=(",", ":")) + "\n"
            for key in sorted(self._items)
        )
        temp.write_text(content, encoding="utf-8")
        temp.replace(self.path)


class RunCheckpointStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._documents: dict[str, dict[str, Any]] = {}
        self._load()

    def is_complete(self, doc_id: str) -> bool:
        self._validate_doc_id(doc_id)
        return doc_id in self._documents

    def completed_ids(self) -> set[str]:
        return set(self._documents)

    def mark_complete(
        self,
        doc_id: str,
        *,
        chunk_count: int,
        output_checksum: str,
    ) -> None:
        self._validate_doc_id(doc_id)
        if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count <= 0:
            raise ValueError("chunk_count must be a positive integer")
        _require_sha256(output_checksum, "output_checksum")
        self._documents[doc_id] = {
            "chunk_count": chunk_count,
            "output_checksum": output_checksum,
            "completed_at": _utc_now(),
        }
        self._write()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("invalid run checkpoint JSON") from exc
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            raise ValueError("unsupported run checkpoint schema")
        documents = raw.get("documents")
        if not isinstance(documents, dict):
            raise ValueError("run checkpoint documents must be an object")
        for doc_id, item in documents.items():
            self._validate_doc_id(doc_id)
            if not isinstance(item, dict):
                raise ValueError("invalid run checkpoint document record")
            _require_sha256(item.get("output_checksum"), "output_checksum")
            count = item.get("chunk_count")
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError("invalid checkpoint chunk_count")
        self._documents = {key: dict(value) for key, value in documents.items()}

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = {
            "schema_version": 1,
            "documents": {key: self._documents[key] for key in sorted(self._documents)},
        }
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temp.replace(self.path)

    @staticmethod
    def _validate_doc_id(doc_id: str) -> None:
        if not isinstance(doc_id, str) or not _SAFE_ID.fullmatch(doc_id):
            raise ValueError("doc_id must be a safe identifier")
