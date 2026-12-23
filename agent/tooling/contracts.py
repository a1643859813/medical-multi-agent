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
import threading
from dataclasses import dataclass, field
from enum import Enum
from time import perf_counter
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
    INVALID_OUTPUT = "invalid_output"
    ERROR_FINGERPRINT_BREAKER = "error_fingerprint_breaker"
    LOOP_OVERRIDE = "loop_override"


class ToolStopReason(str, Enum):
    """Explicit termination reason for a ControlledToolExecutor run."""

    COMPLETED = "completed"
    NO_TOOL_CALL = "no_tool_call"
    NO_TOOLS_AVAILABLE = "no_tools_available"
    MAX_TOOL_CALLS = "max_tool_calls"
    DUPLICATE_CALL_BLOCKED = "duplicate_call_blocked"
    ERROR_FINGERPRINT_BREAKER = "error_fingerprint_breaker"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TIMEOUT_STOP_WAITING = "timeout_stop_waiting"
    CANCELLED_BEFORE_START = "cancelled_before_start"
    INVALID_OUTPUT = "invalid_output"
    UNREGISTERED_TOOL = "unregistered_tool"
    LOOP_OVERRIDE = "loop_override"
    MODEL_ERROR = "model_error"


class CancellationKind(str, Enum):
    """Distinguishes pre-start cancellation from stopping wait on a running sync call."""

    NONE = "none"
    CANCELLED_BEFORE_START = "cancelled_before_start"
    STOPPED_WAITING_DOWNSTREAM_RUNNING = "stopped_waiting_downstream_running"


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
    max_model_calls: int = 3
    allow_arg_repair: bool = False
    max_same_error_fingerprint: int = 2
    max_transient_retries: int = 0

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
        if not isinstance(self.max_model_calls, int) or self.max_model_calls <= 0:
            raise ValueError("max_model_calls must be a positive integer")
        if (
            not isinstance(self.max_same_error_fingerprint, int)
            or self.max_same_error_fingerprint <= 0
        ):
            raise ValueError("max_same_error_fingerprint must be a positive integer")
        if (
            not isinstance(self.max_transient_retries, int)
            or self.max_transient_retries < 0
        ):
            raise ValueError("max_transient_retries must be a non-negative integer")


class ExecutionBudget:
    """Thread-safe global execution budget shared across serial or parallel workers."""

    def __init__(
        self,
        *,
        max_model_calls: int = 3,
        max_tool_calls: int = 2,
        total_timeout_seconds: float = 6.0,
        started_monotonic: float | None = None,
    ) -> None:
        if max_model_calls <= 0 or max_tool_calls <= 0 or total_timeout_seconds <= 0:
            raise ValueError("budget limits must be positive")
        self._lock = threading.RLock()
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls
        self.total_timeout_seconds = float(total_timeout_seconds)
        self.started_monotonic = (
            started_monotonic if started_monotonic is not None else perf_counter()
        )
        self._model_calls_used = 0
        self._tool_calls_used = 0
        self._cancelled = threading.Event()

    def try_consume_model_call(self) -> bool:
        with self._lock:
            if self._cancelled.is_set() or self._deadline_exceeded_unlocked():
                return False
            if self._model_calls_used >= self.max_model_calls:
                return False
            self._model_calls_used += 1
            return True

    def try_consume_tool_call(self) -> bool:
        with self._lock:
            if self._cancelled.is_set() or self._deadline_exceeded_unlocked():
                return False
            if self._tool_calls_used >= self.max_tool_calls:
                return False
            self._tool_calls_used += 1
            return True

    def cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def deadline_exceeded(self) -> bool:
        with self._lock:
            return self._deadline_exceeded_unlocked()

    def remaining_seconds(self) -> float:
        with self._lock:
            return max(0.0, self.total_timeout_seconds - (perf_counter() - self.started_monotonic))

    def _deadline_exceeded_unlocked(self) -> bool:
        return (perf_counter() - self.started_monotonic) > self.total_timeout_seconds

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model_calls_used": self._model_calls_used,
                "max_model_calls": self.max_model_calls,
                "tool_calls_used": self._tool_calls_used,
                "max_tool_calls": self.max_tool_calls,
                "cancelled": self._cancelled.is_set(),
                "deadline_exceeded": self._deadline_exceeded_unlocked(),
            }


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
    cancellation_kind: CancellationKind = CancellationKind.NONE
    retry_count: int = 0


@dataclass
class ToolExecutionContext:
    """Immutable context passed to a tool's ``run`` method."""

    route: str
    request_id: str
    limits: ToolLoopLimits
    started_monotonic: float
    run_id: str = ""


class MedicalTool(Protocol):
    """The tool contract every entry in the ToolRegistry must satisfy."""

    name: str
    allowed_routes: frozenset[str]

    def openai_schema(self) -> dict[str, Any]:
        ...

    def run(self, context: ToolExecutionContext, arguments: dict[str, Any]) -> ToolResult:
        ...
