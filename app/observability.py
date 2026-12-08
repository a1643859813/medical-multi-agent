from __future__ import annotations

import json
import logging
import math
import sys
from datetime import datetime, timezone
from typing import Any


_LOGGER = logging.getLogger("medical_agent.observability")
_HANDLER_MARKER = "_medical_agent_structured_handler"
_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_EVENTS = {
    "runtime.startup_started",
    "runtime.ready",
    "runtime.initialization_failed",
    "http.request.started",
    "http.request.completed",
    "stage_complete",
}
_STAGES = {
    "Safety", "Router", "Retrieval", "Skill", "LLM", "OutputGuard", "Supervisor"
}
_STAGE_STATUSES = {"ok", "error"}
_FIELDS = (
    "request_id",
    "method",
    "route",
    "status_code",
    "duration_ms",
    "error_code",
    "rag_initialized",
    "stage",
    "latency_ms",
    "status",
)


class _AllowlistedJSONFormatter(logging.Formatter):
    """Serialize only fixed event metadata; never serialize LogRecord.message."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "structured_event", None)
        if event not in _EVENTS:
            event = "unclassified"
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "level": record.levelname,
            "event": event,
        }
        for field in _FIELDS:
            value = getattr(record, f"structured_{field}", None)
            if value is not None:
                payload[field] = value
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging(level: str) -> None:
    """Configure one dedicated JSON logger without changing the root logger."""

    normalized = level.upper() if isinstance(level, str) else ""
    if normalized not in _LOG_LEVELS:
        raise ValueError("unsupported application log level")
    _LOGGER.setLevel(getattr(logging, normalized))
    _LOGGER.propagate = False

    handler = next(
        (handler for handler in _LOGGER.handlers if getattr(handler, _HANDLER_MARKER, False)),
        None,
    )
    if handler is None:
        handler = logging.StreamHandler()
        handler.setFormatter(_AllowlistedJSONFormatter())
        setattr(handler, _HANDLER_MARKER, True)
        _LOGGER.addHandler(handler)
    else:
        # Lifespans/tests may replace stderr; bind the single handler to the
        # active stream without accumulating handlers or retaining old streams.
        handler.stream = sys.stderr


def log_event(
    event: str,
    *,
    request_id: str | None = None,
    method: str | None = None,
    route: str | None = None,
    status_code: int | None = None,
    duration_ms: float | None = None,
    error_code: str | None = None,
    rag_initialized: bool | None = None,
    stage: str | None = None,
    latency_ms: float | None = None,
    status: str | None = None,
) -> None:
    """Emit a known event using a fixed metadata schema."""

    if event not in _EVENTS:
        raise ValueError("unsupported application log event")
    if event == "stage_complete":
        if (
            not isinstance(request_id, str)
            or not request_id.strip()
            or stage not in _STAGES
            or status not in _STAGE_STATUSES
            or isinstance(latency_ms, bool)
            or not isinstance(latency_ms, (int, float))
            or not math.isfinite(latency_ms)
            or latency_ms < 0
            or any(value is not None for value in (
                method, route, status_code, duration_ms, error_code, rag_initialized
            ))
        ):
            raise ValueError("invalid stage log metadata")
    elif stage is not None or latency_ms is not None or status is not None:
        raise ValueError("stage metadata is valid only for stage_complete")
    if not _LOGGER.handlers:
        configure_logging("INFO")
    metadata = {
        f"structured_{field}": value
        for field, value in (
            ("request_id", request_id),
            ("method", method),
            ("route", route),
            ("status_code", status_code),
            ("duration_ms", duration_ms),
            ("error_code", error_code),
            ("rag_initialized", rag_initialized),
            ("stage", stage),
            ("latency_ms", latency_ms),
            ("status", status),
        )
        if value is not None
    }
    level = logging.INFO
    if event == "runtime.initialization_failed":
        level = logging.ERROR
    elif event == "http.request.completed" and status_code is not None and status_code >= 400:
        level = logging.WARNING
    elif event == "stage_complete" and status == "error":
        level = logging.WARNING
    _LOGGER.log(level, "", extra={"structured_event": event, **metadata})
