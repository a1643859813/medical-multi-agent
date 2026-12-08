"""Structured ICD-10 candidate records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ICD10Entry:
    code: str
    name: str
    category: str = ""
    parent_code: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("code must be a non-empty string")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not all(isinstance(value, str) for value in (self.category, self.parent_code, self.description)):
            raise TypeError("category, parent_code and description must be strings")
        if not isinstance(self.aliases, tuple) or not all(
            isinstance(alias, str) and alias.strip() for alias in self.aliases
        ):
            raise TypeError("aliases must be a tuple of non-empty strings")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["aliases"] = list(self.aliases)
        return value


@dataclass(frozen=True)
class ICD10Candidate:
    code: str
    name: str
    category: str
    parent_code: str
    hierarchy: tuple[str, ...]
    match_type: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["hierarchy"] = list(self.hierarchy)
        return value
