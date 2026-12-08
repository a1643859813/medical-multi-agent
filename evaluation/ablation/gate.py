"""Fail-closed smoke gate for the formal ablation stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class SmokeGateResult:
    passed: bool
    checks: dict[str, bool]
    failure_codes: tuple[str, ...]


def evaluate_smoke_gate(checks: Mapping[str, bool]) -> SmokeGateResult:
    normalized = {str(name): bool(value) for name, value in checks.items()}
    failures = tuple(name for name, passed in normalized.items() if not passed)
    return SmokeGateResult(not failures, normalized, failures)
