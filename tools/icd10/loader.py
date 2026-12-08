"""Strict local CSV/JSON loader for ICD-10 candidate data."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from .schemas import ICD10Entry


# ICD-10 codes are one letter followed by two digits, optionally a dot and
# 1-4 sub-digit characters (e.g. E11.9, J18.9). Used to flag malformed codes.
ICD10_CODE_PATTERN = re.compile(r"^[A-Z]\d{2}(?:\.\d{1,4})?$")


def _normalise_code(value: str) -> str:
    """Upper-case and strip separators so ``E11.9`` and ``E119`` collide.

    This mirrors ``search._code`` so the loader rejects entries that would
    become indistinguishable during lookup.
    """
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def _aliases(value: Any) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, list):
        raw = value
    elif isinstance(value, str):
        raw = re.split(r"[|;；]", value)
    else:
        raise TypeError("aliases must be a list or delimited string")
    return tuple(dict.fromkeys(item.strip() for item in raw if isinstance(item, str) and item.strip()))


def _entry(item: dict[str, Any]) -> ICD10Entry:
    return ICD10Entry(
        code=str(item.get("code", "")).strip().upper(),
        name=str(item.get("name", "")).strip(),
        category=str(item.get("category", "")).strip(),
        parent_code=str(item.get("parent_code", "")).strip().upper(),
        aliases=_aliases(item.get("aliases")),
        description=str(item.get("description", "")).strip(),
    )


def load_icd10(path: str | Path) -> list[ICD10Entry]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError("ICD-10 data file does not exist")
    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    elif source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("ICD-10 JSON root must be a list")
        rows = payload
    else:
        raise ValueError("ICD-10 data must be CSV or JSON")
    if not rows:
        raise ValueError("ICD-10 data must contain object records")
    # Skip fully empty rows (e.g. trailing blank lines) but reject non-dict
    # records, which indicate a malformed source.
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        if row is None:
            continue
        if not isinstance(row, dict):
            raise ValueError("ICD-10 data must contain object records")
        if not any((str(value or "")).strip() for value in row.values()):
            continue
        cleaned.append(row)
    if not cleaned:
        raise ValueError("ICD-10 data must contain object records")
    entries = [_entry(row) for row in cleaned]
    seen: dict[str, str] = {}
    for entry in entries:
        normalised = _normalise_code(entry.code)
        if normalised in seen:
            raise ValueError(
                f"duplicate ICD-10 code: {entry.code} collides with {seen[normalised]}"
            )
        seen[normalised] = entry.code
    return entries


def validate_icd10_entries(entries: list[ICD10Entry]) -> list[str]:
    """Return a list of human-readable problems for a set of entries.

    Empty list means the data is structurally valid. This is used by the
    import/verification script and by tests; ``load_icd10`` itself performs
    the duplicate-code check eagerly but does not reject malformed code
    shapes (some real ICD-10 extensions use non-standard shapes), so callers
    that need strict validation can use this helper.
    """
    problems: list[str] = []
    seen: dict[str, str] = {}
    for entry in entries:
        if not ICD10_CODE_PATTERN.match(entry.code):
            problems.append(f"malformed code: {entry.code!r}")
        if not entry.name:
            problems.append(f"missing name for code {entry.code!r}")
        normalised = _normalise_code(entry.code)
        if normalised in seen:
            problems.append(
                f"duplicate code: {entry.code!r} collides with {seen[normalised]!r}"
            )
        else:
            seen[normalised] = entry.code
        for alias in entry.aliases:
            if not alias:
                problems.append(f"empty alias for code {entry.code!r}")
    return problems
