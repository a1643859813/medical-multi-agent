"""Crash-tolerant JSONL storage for long-running ablation experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class JsonlResultStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, result: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                value = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(value, dict):
                records.append(value)
        return records

    def completed_keys(self, fingerprint: str) -> set[str]:
        return {
            value["key"] for value in self.records()
            if value.get("schema_version") == 1
            and value.get("fingerprint") == fingerprint
            and value.get("status") in {"completed", "failed"}
            and isinstance(value.get("key"), str)
        }
