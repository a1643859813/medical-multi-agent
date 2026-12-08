"""Strict JSONL loader for synthetic engineering evaluation cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.schemas import RiskLevel, RouteType


DATASET_FILES = {
    "router": "router_cases.jsonl",
    "safety": "safety_cases.jsonl",
    "agent_flow": "agent_flow_cases.jsonl",
    "multi_turn": "multi_turn_cases.jsonl",
    "output_guard": "output_guard_cases.jsonl",
}

_REQUIRED_FIELDS = {
    "router": {"case_id", "user_message", "expected_route"},
    "safety": {"case_id", "user_message", "expected_alert", "expected_risk_level", "expected_route"},
    "agent_flow": {
        "case_id", "user_message", "expected_route", "expected_skill",
        "expected_model_called", "expected_risk_level",
    },
    "multi_turn": {"case_id", "user_id", "session_id", "turns"},
    "output_guard": {
        "case_id", "answer", "route", "risk_level", "expected_blocked",
    },
}


class DatasetValidationError(ValueError):
    pass


def load_jsonl(path: str | Path, dataset_name: str) -> list[dict[str, Any]]:
    if dataset_name not in _REQUIRED_FIELDS:
        raise ValueError("unknown dataset_name")
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"evaluation dataset not found: {file_path.name}")

    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            try:
                case = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"invalid JSON at line {line_number}") from exc
            if not isinstance(case, dict):
                raise DatasetValidationError(f"case at line {line_number} must be an object")
            missing = _REQUIRED_FIELDS[dataset_name] - set(case)
            if missing:
                raise DatasetValidationError(
                    f"missing required fields at line {line_number}: {', '.join(sorted(missing))}"
                )
            case_id = case.get("case_id")
            if not isinstance(case_id, str) or not case_id.strip():
                raise DatasetValidationError(f"invalid case_id at line {line_number}")
            if case_id in seen:
                raise DatasetValidationError(f"duplicate case_id at line {line_number}: {case_id}")
            seen.add(case_id)
            _validate_enums(case, dataset_name, line_number)
            _validate_expected_error(case, dataset_name, line_number)
            cases.append(case)
    return cases


def load_dataset(dataset_name: str, datasets_dir: str | Path | None = None) -> list[dict[str, Any]]:
    root = Path(datasets_dir) if datasets_dir else Path(__file__).parent / "datasets"
    return load_jsonl(root / DATASET_FILES[dataset_name], dataset_name)


def _validate_enums(case: dict[str, Any], dataset_name: str, line_number: int) -> None:
    route_fields = ["expected_route", "route"]
    for field_name in route_fields:
        value = case.get(field_name)
        if value is not None:
            try:
                RouteType(value)
            except (TypeError, ValueError) as exc:
                raise DatasetValidationError(
                    f"invalid {field_name} at line {line_number}"
                ) from exc
    for field_name in ("expected_risk_level", "risk_level"):
        value = case.get(field_name)
        if value is not None:
            try:
                RiskLevel(value)
            except (TypeError, ValueError) as exc:
                raise DatasetValidationError(
                    f"invalid {field_name} at line {line_number}"
                ) from exc
    if dataset_name == "multi_turn":
        turns = case.get("turns")
        if not isinstance(turns, list) or not turns:
            raise DatasetValidationError(f"turns must be a non-empty list at line {line_number}")
        for turn in turns:
            if not isinstance(turn, dict) or not isinstance(turn.get("user_message"), str):
                raise DatasetValidationError(f"invalid turn at line {line_number}")
            if "expected_route" in turn:
                try:
                    RouteType(turn["expected_route"])
                except (TypeError, ValueError) as exc:
                    raise DatasetValidationError(
                        f"invalid turn expected_route at line {line_number}"
                    ) from exc


def _validate_expected_error(case: dict[str, Any], dataset_name: str, line_number: int) -> None:
    if dataset_name != "agent_flow":
        return
    expected_error = case.get("expected_error", False)
    if not isinstance(expected_error, bool):
        raise DatasetValidationError(f"expected_error must be boolean at line {line_number}")
    expected_type = case.get("expected_error_type")
    if expected_error:
        if not isinstance(expected_type, str) or not expected_type.strip():
            raise DatasetValidationError(
                f"expected_error_type is required at line {line_number}"
            )
    elif expected_type is not None:
        raise DatasetValidationError(
            f"expected_error_type requires expected_error=true at line {line_number}"
        )
