"""Execute a fixed three-phase ReAct loop with strict bounds.

The executor is the only place that may call the model client for tool
planning or tool summarising. Its responsibilities are deliberately narrow:

* Run at most two model round-trips: ``plan`` (with tools) then ``summarise``
  (without tools). A third model call is never issued from here.
* Run at most ``limits.max_tool_calls`` tool invocations in total, in the
  order the model returned them. Anything past the cap is dropped.
* Reject any tool that is not registered, has an invalid name, or whose
  arguments fail schema validation. Such calls are recorded as
  ``error`` events with stable error codes and never produce a tool
  response message — they never appear in the assistant ``tool_calls``
  block either, so the OpenAI-style tool-message contract stays consistent.
* Detect a repeated ``(tool_name, sorted-arguments)`` request and treat the
  second one as a duplicate (no execution, no tool response).
* Enforce a per-tool wall-time budget and a total wall-time budget that
  covers the planning model call, every tool call, the summary model call
  and all intermediate bookkeeping. The total budget is a cooperative
  wall-time check: we cannot hard-kill a tool body, so the tool itself
  must be short. After the total deadline expires, no further tool is
  started, no tool result is allowed into the model context, and the
  summary model call is skipped — the executor returns
  ``SAFE_LOOP_FALLBACK`` instead.
* Clip the data returned by every tool down to a fixed public shape. Raw
  retriever objects, full chunk bodies, ``source_url`` and the original
  arguments are not stored in the loop result or sent to the model.
* If the second model call still asks for tools, the executor returns a
  safe fallback and marks ``loop_override`` so the Skill can downgrade.
* Empty results are allowed to flow into the summary, but the Skill is
  expected to surface the absence of evidence to the user.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from ..schemas import RouteType
from .contracts import (
    CancellationKind,
    DEFAULT_LOOP_LIMITS,
    ExecutionBudget,
    MedicalTool,
    ToolCallRequest,
    ToolErrorCode,
    ToolExecutionContext,
    ToolLoopLimits,
    ToolResult,
    ToolResultStatus,
    ToolStopReason,
    ToolTraceEvent,
)
from .registry import ToolRegistry


SAFE_LOOP_FALLBACK = (
    "本轮检索未能获得充分证据，建议咨询专业医生或药师以获得针对性指导。"
)


class ModelChat(Protocol):
    """The model contract this executor depends on.

    Matches the ``ModelClient`` protocol in ``agent.model_client``; a
    callable is not sufficient.
    """

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> Any: ...


@dataclass
class ToolLoopResult:
    final_answer: str
    tool_events: list[ToolTraceEvent] = field(default_factory=list)
    rag_chunks: list[dict[str, Any]] = field(default_factory=list)
    icd_candidates: list[dict[str, Any]] = field(default_factory=list)
    tool_calls_attempted: int = 0
    fallback_triggered: bool = False
    error_code: ToolErrorCode | None = None
    stop_reason: ToolStopReason = ToolStopReason.COMPLETED
    request_id: str = ""
    run_id: str = ""
    cancellation_kind: CancellationKind = CancellationKind.NONE
    arg_repair_attempted: bool = False
    error_fingerprints: dict[str, int] = field(default_factory=dict)


class ControlledToolExecutor:
    """A three-phase executor with a hard cap on tool calls and wall time."""

    def __init__(
        self,
        model_client: ModelChat,
        registry: ToolRegistry,
        limits: ToolLoopLimits | None = None,
        allowed_tool_names: frozenset[str] | None = None,
    ) -> None:
        if registry is None:
            raise ValueError("registry must be a ToolRegistry")
        if limits is None:
            limits = DEFAULT_LOOP_LIMITS
        self.model_client = model_client
        self.registry = registry
        self.limits = limits
        self.allowed_tool_names = allowed_tool_names

    def run(
        self,
        messages: list[dict[str, Any]],
        route: RouteType,
        *,
        request_id: str = "",
        run_id: str | None = None,
        budget: ExecutionBudget | None = None,
    ) -> ToolLoopResult:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        if not isinstance(route, RouteType):
            raise TypeError("route must be RouteType")
        active_run_id = run_id or uuid4().hex[:12]
        tools_schema = self.registry.openai_schemas_for_route(route)
        if self.allowed_tool_names is not None:
            tools_schema = [s for s in tools_schema if s.get("function", {}).get("name") in self.allowed_tool_names]
        if not tools_schema:
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=[],
                rag_chunks=[],
                icd_candidates=[],
                tool_calls_attempted=0,
                fallback_triggered=True,
                error_code=ToolErrorCode.MISSING_DEPENDENCY,
                stop_reason=ToolStopReason.NO_TOOLS_AVAILABLE,
                request_id=request_id,
                run_id=active_run_id,
            )
        started = perf_counter()
        active_budget = budget or ExecutionBudget(
            max_model_calls=self.limits.max_model_calls,
            max_tool_calls=self.limits.max_tool_calls,
            total_timeout_seconds=self.limits.total_timeout_seconds,
            started_monotonic=started,
        )
        if not active_budget.try_consume_model_call():
            cancel_kind = (
                CancellationKind.CANCELLED_BEFORE_START
                if active_budget.is_cancelled() or active_budget.deadline_exceeded()
                else CancellationKind.NONE
            )
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=[],
                rag_chunks=[],
                icd_candidates=[],
                tool_calls_attempted=0,
                fallback_triggered=True,
                error_code=ToolErrorCode.TIMEOUT if active_budget.deadline_exceeded() else ToolErrorCode.LIMIT_EXCEEDED,
                stop_reason=(
                    ToolStopReason.CANCELLED_BEFORE_START
                    if active_budget.is_cancelled()
                    else ToolStopReason.BUDGET_EXHAUSTED
                ),
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=cancel_kind,
            )
        try:
            plan_reply = self.model_client.chat(messages, tools=tools_schema)
        except Exception:
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=[],
                rag_chunks=[],
                icd_candidates=[],
                tool_calls_attempted=0,
                fallback_triggered=True,
                error_code=ToolErrorCode.EXECUTION_ERROR,
                stop_reason=ToolStopReason.MODEL_ERROR,
                request_id=request_id,
                run_id=active_run_id,
            )
        if active_budget.deadline_exceeded() or self._deadline_exceeded(started):
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=[],
                rag_chunks=[],
                icd_candidates=[],
                tool_calls_attempted=0,
                fallback_triggered=True,
                error_code=ToolErrorCode.TIMEOUT,
                stop_reason=ToolStopReason.TIMEOUT_STOP_WAITING,
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=CancellationKind.STOPPED_WAITING_DOWNSTREAM_RUNNING,
            )
        raw_calls = getattr(plan_reply, "tool_calls", None) or []
        if not raw_calls:
            content = getattr(plan_reply, "content", "") or ""
            return ToolLoopResult(
                final_answer=content,
                tool_events=[],
                rag_chunks=[],
                icd_candidates=[],
                tool_calls_attempted=0,
                fallback_triggered=False,
                error_code=None,
                stop_reason=ToolStopReason.NO_TOOL_CALL,
                request_id=request_id,
                run_id=active_run_id,
            )

        tool_events: list[ToolTraceEvent] = []
        rag_chunks: list[dict[str, Any]] = []
        icd_candidates: list[dict[str, Any]] = []
        executed: list[tuple[ToolCallRequest, ToolResult]] = []
        seen_keys: set[tuple[str, str]] = set()
        error_fingerprints: dict[str, int] = {}
        tool_calls_attempted = 0
        breaker_tripped = False
        arg_repair_attempted = False
        last_cancel_kind = CancellationKind.NONE

        def _record_fp(t_name: str, code: ToolErrorCode) -> bool:
            nonlocal breaker_tripped
            fp = f"{t_name}:{code.value}"
            error_fingerprints[fp] = error_fingerprints.get(fp, 0) + 1
            if error_fingerprints[fp] >= self.limits.max_same_error_fingerprint:
                breaker_tripped = True
                return True
            return False

        def _process_calls(calls_batch: list[Any]) -> list[str]:
            nonlocal tool_calls_attempted, last_cancel_kind
            invalid_reasons: list[str] = []
            for raw_call in calls_batch:
                if breaker_tripped:
                    break
                if active_budget.is_cancelled():
                    last_cancel_kind = CancellationKind.CANCELLED_BEFORE_START
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name=str(getattr(raw_call, "name", "") or ""),
                            status=ToolResultStatus.TIMEOUT,
                            elapsed_ms=0.0,
                            error_code=ToolErrorCode.TIMEOUT,
                            cancellation_kind=CancellationKind.CANCELLED_BEFORE_START,
                        )
                    )
                    break
                if len(executed) >= self.limits.max_tool_calls:
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name=str(getattr(raw_call, "name", "") or ""),
                            status=ToolResultStatus.ERROR,
                            elapsed_ms=0.0,
                            error_code=ToolErrorCode.LIMIT_EXCEEDED,
                        )
                    )
                    break
                call = self._normalize_call(raw_call)
                if call is None:
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name="",
                            status=ToolResultStatus.ERROR,
                            elapsed_ms=0.0,
                            error_code=ToolErrorCode.NOT_REGISTERED,
                        )
                    )
                    _record_fp("__invalid__", ToolErrorCode.NOT_REGISTERED)
                    continue
                if active_budget.deadline_exceeded() or self._deadline_exceeded(started):
                    last_cancel_kind = CancellationKind.CANCELLED_BEFORE_START
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name=call.tool_name,
                            status=ToolResultStatus.TIMEOUT,
                            elapsed_ms=0.0,
                            error_code=ToolErrorCode.TIMEOUT,
                            cancellation_kind=CancellationKind.CANCELLED_BEFORE_START,
                        )
                    )
                    continue
                if self.allowed_tool_names is not None and call.tool_name not in self.allowed_tool_names:
                    tool_events.append(ToolTraceEvent(
                        tool_name=call.tool_name, status=ToolResultStatus.ERROR,
                        elapsed_ms=0.0, error_code=ToolErrorCode.NOT_REGISTERED,
                    ))
                    _record_fp(call.tool_name, ToolErrorCode.NOT_REGISTERED)
                    continue
                tool = self.registry.get(call.tool_name)
                if tool is None:
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name=call.tool_name,
                            status=ToolResultStatus.ERROR,
                            elapsed_ms=0.0,
                            error_code=ToolErrorCode.NOT_REGISTERED,
                        )
                    )
                    _record_fp(call.tool_name, ToolErrorCode.NOT_REGISTERED)
                    continue
                key = call.canonical_key()
                if key in seen_keys:
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name=call.tool_name,
                            status=ToolResultStatus.EMPTY,
                            elapsed_ms=0.0,
                            error_code=ToolErrorCode.DUPLICATE_CALL,
                        )
                    )
                    continue
                valid, validation_code, normalized, reason = self._validate_arguments_with_reason(
                    tool, call.arguments
                )
                if not valid:
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name=call.tool_name,
                            status=ToolResultStatus.ERROR,
                            elapsed_ms=0.0,
                            error_code=validation_code,
                        )
                    )
                    invalid_reasons.append(f"{call.tool_name}: {reason}")
                    _record_fp(call.tool_name, validation_code)
                    continue
                if not active_budget.try_consume_tool_call():
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name=call.tool_name,
                            status=ToolResultStatus.ERROR,
                            elapsed_ms=0.0,
                            error_code=ToolErrorCode.LIMIT_EXCEEDED,
                        )
                    )
                    break
                context = ToolExecutionContext(
                    route=route.value,
                    request_id=request_id,
                    limits=self.limits,
                    started_monotonic=started,
                    run_id=active_run_id,
                )
                retries_used = 0
                result = self._run_single(tool, normalized, context)
                can_retry = (
                    getattr(tool, "idempotent", False) is True
                    and getattr(tool, "side_effect", "read_only") == "read_only"
                )
                while (
                    result.status == ToolResultStatus.ERROR
                    and result.error_code == ToolErrorCode.EXECUTION_ERROR
                    and can_retry
                    and retries_used < self.limits.max_transient_retries
                    and not active_budget.is_cancelled()
                    and not active_budget.deadline_exceeded()
                    and not self._deadline_exceeded(started)
                ):
                    retries_used += 1
                    result = self._run_single(tool, normalized, context)

                if result.status == ToolResultStatus.TIMEOUT or active_budget.deadline_exceeded() or self._deadline_exceeded(started):
                    last_cancel_kind = CancellationKind.STOPPED_WAITING_DOWNSTREAM_RUNNING
                    tool_events.append(
                        ToolTraceEvent(
                            tool_name=call.tool_name,
                            status=ToolResultStatus.TIMEOUT,
                            elapsed_ms=result.elapsed_ms,
                            error_code=ToolErrorCode.TIMEOUT,
                            cancellation_kind=CancellationKind.STOPPED_WAITING_DOWNSTREAM_RUNNING,
                            retry_count=retries_used,
                        )
                    )
                    _record_fp(call.tool_name, ToolErrorCode.TIMEOUT)
                    continue

                if result.status == ToolResultStatus.SUCCESS:
                    out_ok, _out_reason = self._validate_output(tool, result.data)
                    if not out_ok:
                        result = ToolResult(
                            tool_name=tool.name,
                            status=ToolResultStatus.ERROR,
                            data={},
                            error_code=ToolErrorCode.INVALID_OUTPUT,
                            elapsed_ms=result.elapsed_ms,
                        )

                seen_keys.add(key)
                tool_events.append(
                    ToolTraceEvent(
                        tool_name=tool.name,
                        status=result.status,
                        elapsed_ms=result.elapsed_ms,
                        error_code=result.error_code,
                        retry_count=retries_used,
                    )
                )
                if result.status == ToolResultStatus.ERROR:
                    _record_fp(tool.name, result.error_code)
                if result.status == ToolResultStatus.SUCCESS:
                    data = result.data or {}
                    for chunk in data.get("chunks", []) or []:
                        if isinstance(chunk, dict):
                            rag_chunks.append(self._clip_chunk(chunk))
                    for candidate in data.get("candidates", []) or []:
                        if isinstance(candidate, dict):
                            icd_candidates.append(self._clip_candidate(candidate))
                normalized_request = ToolCallRequest(
                    call_id=call.call_id,
                    tool_name=call.tool_name,
                    arguments=normalized,
                )
                executed.append((normalized_request, result))
                tool_calls_attempted += 1
            return invalid_reasons

        invalid_reasons = _process_calls(raw_calls)

        # Bounded parameter validation feedback & single self-correction round (opt-in via limits.allow_arg_repair)
        if (
            not executed
            and invalid_reasons
            and self.limits.allow_arg_repair
            and not breaker_tripped
            and active_budget.try_consume_model_call()
        ):
            arg_repair_attempted = True
            repair_messages = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        "上一次工具调用参数校验失败（"
                        + "; ".join(invalid_reasons[:3])
                        + "），请严格按照工具参数 Schema 重新发起一次合法调用。"
                    ),
                }
            ]
            try:
                repair_reply = self.model_client.chat(repair_messages, tools=tools_schema)
                repair_calls = getattr(repair_reply, "tool_calls", None) or []
                if repair_calls:
                    plan_reply = repair_reply
                    _process_calls(repair_calls)
            except Exception:
                pass

        if breaker_tripped and not any(r.status == ToolResultStatus.SUCCESS for _, r in executed):
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=tool_events,
                rag_chunks=[],
                icd_candidates=[],
                tool_calls_attempted=tool_calls_attempted,
                fallback_triggered=True,
                error_code=ToolErrorCode.ERROR_FINGERPRINT_BREAKER,
                stop_reason=ToolStopReason.ERROR_FINGERPRINT_BREAKER,
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=last_cancel_kind,
                arg_repair_attempted=arg_repair_attempted,
                error_fingerprints=dict(error_fingerprints),
            )

        if not executed:
            timeout_seen = any(
                event.error_code == ToolErrorCode.TIMEOUT for event in tool_events
            )
            unreg_seen = any(
                event.error_code == ToolErrorCode.NOT_REGISTERED for event in tool_events
            )
            dup_seen = any(
                event.error_code == ToolErrorCode.DUPLICATE_CALL for event in tool_events
            )
            stop_reason = (
                ToolStopReason.TIMEOUT_STOP_WAITING
                if timeout_seen
                else ToolStopReason.UNREGISTERED_TOOL
                if unreg_seen
                else ToolStopReason.DUPLICATE_CALL_BLOCKED
                if dup_seen
                else ToolStopReason.LOOP_OVERRIDE
            )
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=tool_events,
                rag_chunks=[],
                icd_candidates=[],
                tool_calls_attempted=tool_calls_attempted,
                fallback_triggered=True,
                error_code=(
                    ToolErrorCode.TIMEOUT if timeout_seen else ToolErrorCode.LOOP_OVERRIDE
                ),
                stop_reason=stop_reason,
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=last_cancel_kind,
                arg_repair_attempted=arg_repair_attempted,
                error_fingerprints=dict(error_fingerprints),
            )
        if active_budget.deadline_exceeded() or self._deadline_exceeded(started):
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=tool_events,
                rag_chunks=rag_chunks,
                icd_candidates=icd_candidates,
                tool_calls_attempted=tool_calls_attempted,
                fallback_triggered=True,
                error_code=ToolErrorCode.TIMEOUT,
                stop_reason=ToolStopReason.TIMEOUT_STOP_WAITING,
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=CancellationKind.STOPPED_WAITING_DOWNSTREAM_RUNNING,
                arg_repair_attempted=arg_repair_attempted,
                error_fingerprints=dict(error_fingerprints),
            )
        if not active_budget.try_consume_model_call():
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=tool_events,
                rag_chunks=rag_chunks,
                icd_candidates=icd_candidates,
                tool_calls_attempted=tool_calls_attempted,
                fallback_triggered=True,
                error_code=ToolErrorCode.LIMIT_EXCEEDED,
                stop_reason=ToolStopReason.BUDGET_EXHAUSTED,
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=last_cancel_kind,
                arg_repair_attempted=arg_repair_attempted,
                error_fingerprints=dict(error_fingerprints),
            )
        assistant_msg = self._build_assistant_message(plan_reply, executed)
        tool_messages = [
            self._build_tool_message(request, result) for request, result in executed
        ]
        summarise_messages = list(messages) + [assistant_msg] + tool_messages
        try:
            summary_reply = self.model_client.chat(summarise_messages, tools=None)
        except Exception:
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=tool_events,
                rag_chunks=rag_chunks,
                icd_candidates=icd_candidates,
                tool_calls_attempted=tool_calls_attempted,
                fallback_triggered=True,
                error_code=ToolErrorCode.LOOP_OVERRIDE,
                stop_reason=ToolStopReason.MODEL_ERROR,
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=last_cancel_kind,
                arg_repair_attempted=arg_repair_attempted,
                error_fingerprints=dict(error_fingerprints),
            )
        second_calls = getattr(summary_reply, "tool_calls", None) or []
        if second_calls:
            tool_events.append(
                ToolTraceEvent(
                    tool_name="__loop__",
                    status=ToolResultStatus.ERROR,
                    elapsed_ms=0.0,
                    error_code=ToolErrorCode.LOOP_OVERRIDE,
                )
            )
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=tool_events,
                rag_chunks=rag_chunks,
                icd_candidates=icd_candidates,
                tool_calls_attempted=tool_calls_attempted,
                fallback_triggered=True,
                error_code=ToolErrorCode.LOOP_OVERRIDE,
                stop_reason=ToolStopReason.LOOP_OVERRIDE,
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=last_cancel_kind,
                arg_repair_attempted=arg_repair_attempted,
                error_fingerprints=dict(error_fingerprints),
            )
        final_answer = getattr(summary_reply, "content", "") or ""
        if not final_answer.strip():
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=tool_events,
                rag_chunks=rag_chunks,
                icd_candidates=icd_candidates,
                tool_calls_attempted=tool_calls_attempted,
                fallback_triggered=True,
                error_code=ToolErrorCode.LOOP_OVERRIDE,
                stop_reason=ToolStopReason.LOOP_OVERRIDE,
                request_id=request_id,
                run_id=active_run_id,
                cancellation_kind=last_cancel_kind,
                arg_repair_attempted=arg_repair_attempted,
                error_fingerprints=dict(error_fingerprints),
            )
        return ToolLoopResult(
            final_answer=final_answer,
            tool_events=tool_events,
            rag_chunks=rag_chunks,
            icd_candidates=icd_candidates,
            tool_calls_attempted=tool_calls_attempted,
            fallback_triggered=False,
            error_code=None,
            stop_reason=ToolStopReason.COMPLETED,
            request_id=request_id,
            run_id=active_run_id,
            cancellation_kind=last_cancel_kind,
            arg_repair_attempted=arg_repair_attempted,
            error_fingerprints=dict(error_fingerprints),
        )

    def _deadline_exceeded(self, started: float) -> bool:
        return perf_counter() - started > self.limits.total_timeout_seconds

    @staticmethod
    def _normalize_call(raw_call: Any) -> ToolCallRequest | None:
        name = getattr(raw_call, "name", None)
        call_id = getattr(raw_call, "id", None) or "call_unknown"
        arguments = getattr(raw_call, "arguments", None)
        if not isinstance(name, str) or not name.strip():
            return None
        if not isinstance(arguments, dict):
            return None
        return ToolCallRequest(
            call_id=str(call_id),
            tool_name=name,
            arguments=arguments,
        )

    @staticmethod
    def _validate_arguments_with_reason(
        tool: MedicalTool, arguments: dict[str, Any]
    ) -> tuple[bool, ToolErrorCode, dict[str, Any], str]:
        schema = tool.openai_schema()
        parameters = schema.get("function", {}).get("parameters", {})
        properties = parameters.get("properties", {})
        required = parameters.get("required", []) or []
        additional = parameters.get("additionalProperties", False)
        if not isinstance(arguments, dict):
            return False, ToolErrorCode.INVALID_ARGUMENTS, {}, "arguments must be an object"
        if additional is False:
            for key in arguments:
                if key not in properties:
                    return False, ToolErrorCode.INVALID_ARGUMENTS, {}, f"unexpected parameter '{key}'"
        for key in required:
            if key not in arguments:
                return False, ToolErrorCode.INVALID_ARGUMENTS, {}, f"missing required parameter '{key}'"
        normalized: dict[str, Any] = {}
        for key, value in arguments.items():
            if key not in properties:
                continue
            prop = properties[key] or {}
            expected = prop.get("type")
            if not _matches_type(value, expected):
                return False, ToolErrorCode.INVALID_ARGUMENTS, {}, f"parameter '{key}' must be {expected}"
            if "enum" in prop and isinstance(prop["enum"], list) and value not in prop["enum"]:
                return False, ToolErrorCode.INVALID_ARGUMENTS, {}, f"parameter '{key}' not in allowed enum"
            if expected == "string" and isinstance(value, str):
                min_length = prop.get("minLength")
                if isinstance(min_length, int) and not isinstance(min_length, bool) and len(value) < min_length:
                    return False, ToolErrorCode.INVALID_ARGUMENTS, {}, f"parameter '{key}' shorter than minLength={min_length}"
                max_length = prop.get("maxLength")
                if isinstance(max_length, int) and not isinstance(max_length, bool) and len(value) > max_length:
                    return False, ToolErrorCode.INVALID_ARGUMENTS, {}, f"parameter '{key}' longer than maxLength={max_length}"
            normalized[key] = value
        for key in required:
            if key not in normalized:
                return False, ToolErrorCode.INVALID_ARGUMENTS, {}, f"missing required parameter '{key}'"
        return True, ToolErrorCode.OK, normalized, "ok"

    @classmethod
    def _validate_arguments(
        cls, tool: MedicalTool, arguments: dict[str, Any]
    ) -> tuple[bool, ToolErrorCode, dict[str, Any]]:
        ok, code, normalized, _ = cls._validate_arguments_with_reason(tool, arguments)
        return ok, code, normalized

    @staticmethod
    def _validate_output(tool: MedicalTool, data: Any) -> tuple[bool, str]:
        if not isinstance(data, dict):
            return False, "output_data_not_dict"
        validator = getattr(tool, "validate_output", None)
        if callable(validator):
            try:
                ok, reason = validator(data)
                return bool(ok), str(reason)
            except Exception:
                return False, "output_validator_raised"
        return True, "ok"

    def _run_single(
        self,
        tool: MedicalTool,
        arguments: dict[str, Any],
        context: ToolExecutionContext,
    ) -> ToolResult:
        started = perf_counter()
        try:
            result = tool.run(context, arguments)
        except Exception:
            elapsed = (perf_counter() - started) * 1000.0
            return ToolResult(
                tool_name=tool.name,
                status=ToolResultStatus.ERROR,
                data={},
                error_code=ToolErrorCode.EXECUTION_ERROR,
                elapsed_ms=round(elapsed, 3),
            )
        if not isinstance(result, ToolResult):
            elapsed = (perf_counter() - started) * 1000.0
            return ToolResult(
                tool_name=tool.name,
                status=ToolResultStatus.ERROR,
                data={},
                error_code=ToolErrorCode.EXECUTION_ERROR,
                elapsed_ms=round(elapsed, 3),
            )
        elapsed = (perf_counter() - started) * 1000.0
        per_tool_budget = self.limits.per_tool_timeout_seconds * 1000.0
        if elapsed > per_tool_budget:
            return ToolResult(
                tool_name=tool.name,
                status=ToolResultStatus.TIMEOUT,
                data={},
                error_code=ToolErrorCode.TIMEOUT,
                elapsed_ms=round(elapsed, 3),
            )
        return ToolResult(
            tool_name=result.tool_name or tool.name,
            status=result.status,
            data=result.data if isinstance(result.data, dict) else {},
            error_code=result.error_code,
            elapsed_ms=round(elapsed, 3),
        )

    @staticmethod
    def _build_assistant_message(
        plan_reply: Any, executed: list[tuple[ToolCallRequest, ToolResult]]
    ) -> dict[str, Any]:
        content = getattr(plan_reply, "content", None) or None
        tool_calls_payload = []
        for request, _result in executed:
            tool_calls_payload.append(
                {
                    "id": request.call_id,
                    "type": "function",
                    "function": {
                        "name": request.tool_name,
                        "arguments": json.dumps(request.arguments, ensure_ascii=False),
                    },
                }
            )
        return {
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls_payload,
        }

    @staticmethod
    def _build_tool_message(
        request: ToolCallRequest, result: ToolResult
    ) -> dict[str, Any]:
        payload = {
            "status": result.status.value,
            "data": result.data or {},
        }
        return {
            "role": "tool",
            "tool_call_id": request.call_id,
            "name": request.tool_name,
            "content": json.dumps(payload, ensure_ascii=False),
        }

    @staticmethod
    def _clip_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
        return {
            "citation_id": str(chunk.get("citation_id", "")),
            "title": str(chunk.get("title", "")),
            "section": str(chunk.get("section", "")),
            "publisher": str(chunk.get("publisher", "")),
            "version": str(chunk.get("version", "")),
            "publish_date": str(chunk.get("publish_date", "")),
            "text": str(chunk.get("text", "")),
        }

    @staticmethod
    def _clip_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
        return {
            "code": str(candidate.get("code", "")),
            "name": str(candidate.get("name", "")),
            "category": str(candidate.get("category", "")),
            "parent_code": str(candidate.get("parent_code", "")),
            "match_type": str(candidate.get("match_type", "")),
            "score": float(candidate.get("score", 0.0) or 0.0),
        }


def _matches_type(value: Any, expected: str | None) -> bool:
    if expected is None:
        return True
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    return False
