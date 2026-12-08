"""Serializable evaluation result structures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvaluationCaseResult:
    case_id: str
    dataset_name: str
    passed: bool
    expected_route: str | None = None
    actual_route: str | None = None
    expected_skill: str | None = None
    actual_skill: str | None = None
    expected_risk_level: str | None = None
    actual_risk_level: str | None = None
    expected_alert: bool | None = None
    actual_alert: bool | None = None
    expected_model_called: bool | None = None
    actual_model_called: bool | None = None
    expected_error: bool = False
    expected_error_type: str | None = None
    error_response_safe: bool | None = None
    # Legacy compatibility field. Historically this mixed an intentional
    # fallback route with LLM-router recovery and is no longer recommended.
    router_fallback_triggered: bool | None = None
    router_recovery_fallback_triggered: bool | None = None
    route_format_success: bool | None = None
    business_model_calls: int = 0
    router_model_calls: int = 0
    response_format_success: bool | None = None
    expected_guard_blocked: bool | None = None
    output_guard_modified: bool | None = None
    output_guard_blocked: bool | None = None
    expected_guard_reason_code: str | None = None
    output_guard_reason_codes: list[str] = field(default_factory=list)
    history_should_be_used: bool | None = None
    history_used: bool | None = None
    session_isolation_pass: bool | None = None
    elapsed_ms: float = 0.0
    error_type: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationRunSummary:
    run_name: str
    mode: str
    router_mode: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    metrics: dict[str, Any] = field(default_factory=dict)
    metric_definitions: dict[str, str] = field(default_factory=dict)
    error_type_counts: dict[str, int] = field(default_factory=dict)
    started_at: str = ""
    finished_at: str = ""
    smoke_check_passed: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
