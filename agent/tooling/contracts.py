"""Tool protocol and shared dataclasses for the controlled single-turn ReAct loop.

The Agent does not run a free-form agent loop. There are exactly three phases:
1. Model planning (with a strict whitelist of tools).
2. Tool execution (at most two calls, in a fixed order, no retry beyond the cap).
3. Model final summary (no tools provided, single shot).

Trace events and tool results are clipped so private content (user queries,
raw arguments, chunk bodies, full model planning text, exception messages) is
never persisted or surfaced outside the secure SkillResponse metadata.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class ToolResultStatus(str, Enum):
    """Closed set of statuses a tool execution can produce.

    The set is deliberately small. Anything that is not a success collapses
    into ``error`` (or ``timeout`` for deadline expiration) and the executor
    turns it into a safe fallback. The tool itself never returns
    ``invalid_arguments``; that status is produced by the executor when the
    arguments the model supplied fail schema validation.
    """

    SUCCESS = "success"
    EMPTY = "empty"
    INVALID_ARGUMENTS = "invalid_arguments"
    TIMEOUT = "timeout"
    ERROR = "error"


class ToolErrorCode(str, Enum):
    """Closed set of error codes that may appear in ``ToolTraceEvent``."""

    OK = "ok"
    INVALID_ARGUMENTS = "invalid_arguments"
    DUPLICATE_CALL = "duplicate_call"
    LIMIT_EXCEEDED = "limit_exceeded"
    TIMEOUT = "timeout"
    NOT_REGISTERED = "not_registered"
    MISSING_DEPENDENCY = "missing_dependency"
    EXECUTION_ERROR = "execution_error"
    LOOP_OVERRIDE = "loop_override"


@dataclass(frozen=True)
class ToolLoopLimits:
    """Hard limits that bound the executor; defaults match project policy.

    The flow itself is fixed at three phases, so an extra
    ``max_execution_steps`` knob is not exposed; the only knobs are the
    per-tool and the total wall-time budgets plus the tool-call cap.
    """

    max_tool_calls: int = 2
    per_tool_timeout_seconds: float = 2.0
    total_timeout_seconds: float = 6.0

    def __post_init__(self) -> None:
        if not isinstance(self.max_tool_calls, int) or self.max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be a positive integer")
        if (
            not isinstance(self.per_tool_timeout_seconds, (int, float))
            or self.per_tool_timeout_seconds <= 0
        ):
            raise ValueError("per_tool_timeout_seconds must be a positive number")
        if (
            not isinstance(self.total_timeout_seconds, (int, float))
            or self.total_timeout_seconds <= 0
        ):
            raise ValueError("total_timeout_seconds must be a positive number")


DEFAULT_LOOP_LIMITS = ToolLoopLimits()


@dataclass(frozen=True)
class ToolCallRequest:
    """A normalized tool invocation request parsed from a ModelReply."""

    call_id: str
    tool_name: str
    arguments: dict[str, Any]

    def canonical_key(self) -> tuple[str, str]:
        return (
            self.tool_name,
            json.dumps(self.arguments, sort_keys=True, ensure_ascii=False),
        )


@dataclass(frozen=True)
class ToolResult:
    """A clipped tool execution outcome that the executor can safely record."""

    tool_name: str
    status: ToolResultStatus
    data: dict[str, Any] = field(default_factory=dict)
    error_code: ToolErrorCode = ToolErrorCode.OK
    elapsed_ms: float = 0.0

    def is_success(self) -> bool:
        return self.status == ToolResultStatus.SUCCESS


@dataclass(frozen=True)
class ToolTraceEvent:
    """The only tool information that may appear in ``TraceInfo.events`` or metadata.

    The fields below are deliberately minimal. User query text, raw arguments,
    chunk bodies, URLs, full tool result payloads, model planning text and
    exception messages are never stored here.
    """

    tool_name: str
    status: ToolResultStatus
    elapsed_ms: float
    error_code: ToolErrorCode


@dataclass
class ToolExecutionContext:
    """Immutable context passed to a tool's ``run`` method."""

    route: str
    request_id: str
    limits: ToolLoopLimits
    started_monotonic: float


class MedicalTool(Protocol):
    """The tool contract every entry in the ToolRegistry must satisfy."""

    name: str
    allowed_routes: frozenset[str]

    def openai_schema(self) -> dict[str, Any]:
        ...

    def run(self, context: ToolExecutionContext, arguments: dict[str, Any]) -> ToolResult:
        ...
