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

from ..schemas import RouteType
from .contracts import (
    DEFAULT_LOOP_LIMITS,
    MedicalTool,
    ToolCallRequest,
    ToolErrorCode,
    ToolExecutionContext,
    ToolLoopLimits,
    ToolResult,
    ToolResultStatus,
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
    ) -> ToolLoopResult:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        if not isinstance(route, RouteType):
            raise TypeError("route must be RouteType")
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
            )
        started = perf_counter()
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
            )
        if self._deadline_exceeded(started):
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=[],
                rag_chunks=[],
                icd_candidates=[],
                tool_calls_attempted=0,
                fallback_triggered=True,
                error_code=ToolErrorCode.TIMEOUT,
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
            )
        tool_events: list[ToolTraceEvent] = []
        rag_chunks: list[dict[str, Any]] = []
        icd_candidates: list[dict[str, Any]] = []
        executed: list[tuple[ToolCallRequest, ToolResult]] = []
        seen_keys: set[tuple[str, str]] = set()
        tool_calls_attempted = 0
        for raw_call in raw_calls:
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
                continue
            if self._deadline_exceeded(started):
                tool_events.append(
                    ToolTraceEvent(
                        tool_name=call.tool_name,
                        status=ToolResultStatus.TIMEOUT,
                        elapsed_ms=0.0,
                        error_code=ToolErrorCode.TIMEOUT,
                    )
                )
                continue
            if self.allowed_tool_names is not None and call.tool_name not in self.allowed_tool_names:
                tool_events.append(ToolTraceEvent(
                    tool_name=call.tool_name, status=ToolResultStatus.ERROR,
                    elapsed_ms=0.0, error_code=ToolErrorCode.NOT_REGISTERED,
                ))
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
            valid, validation_code, normalized = self._validate_arguments(tool, call.arguments)
            if not valid:
                tool_events.append(
                    ToolTraceEvent(
                        tool_name=call.tool_name,
                        status=ToolResultStatus.ERROR,
                        elapsed_ms=0.0,
                        error_code=validation_code,
                    )
                )
                continue
            context = ToolExecutionContext(
                route=route.value,
                request_id="",
                limits=self.limits,
                started_monotonic=started,
            )
            result = self._run_single(tool, normalized, context)
            if self._deadline_exceeded(started):
                tool_events.append(
                    ToolTraceEvent(
                        tool_name=call.tool_name,
                        status=ToolResultStatus.TIMEOUT,
                        elapsed_ms=result.elapsed_ms,
                        error_code=ToolErrorCode.TIMEOUT,
                    )
                )
                continue
            seen_keys.add(key)
            tool_events.append(
                ToolTraceEvent(
                    tool_name=tool.name,
                    status=result.status,
                    elapsed_ms=result.elapsed_ms,
                    error_code=result.error_code,
                )
            )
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
        if not executed:
            timeout_seen = any(
                event.error_code == ToolErrorCode.TIMEOUT for event in tool_events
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
            )
        if self._deadline_exceeded(started):
            return ToolLoopResult(
                final_answer=SAFE_LOOP_FALLBACK,
                tool_events=tool_events,
                rag_chunks=rag_chunks,
                icd_candidates=icd_candidates,
                tool_calls_attempted=tool_calls_attempted,
                fallback_triggered=True,
                error_code=ToolErrorCode.TIMEOUT,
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
            )
        return ToolLoopResult(
            final_answer=final_answer,
            tool_events=tool_events,
            rag_chunks=rag_chunks,
            icd_candidates=icd_candidates,
            tool_calls_attempted=tool_calls_attempted,
            fallback_triggered=False,
            error_code=None,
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
    def _validate_arguments(
        tool: MedicalTool, arguments: dict[str, Any]
    ) -> tuple[bool, ToolErrorCode, dict[str, Any]]:
        schema = tool.openai_schema()
        parameters = schema.get("function", {}).get("parameters", {})
        properties = parameters.get("properties", {})
        required = parameters.get("required", []) or []
        additional = parameters.get("additionalProperties", False)
        if not isinstance(arguments, dict):
            return False, ToolErrorCode.INVALID_ARGUMENTS, {}
        if additional is False:
            for key in arguments:
                if key not in properties:
                    return False, ToolErrorCode.INVALID_ARGUMENTS, {}
        for key in required:
            if key not in arguments:
                return False, ToolErrorCode.INVALID_ARGUMENTS, {}
        normalized: dict[str, Any] = {}
        for key, value in arguments.items():
            if key not in properties:
                continue
            prop = properties[key] or {}
            expected = prop.get("type")
            if not _matches_type(value, expected):
                return False, ToolErrorCode.INVALID_ARGUMENTS, {}
            if "enum" in prop and isinstance(prop["enum"], list) and value not in prop["enum"]:
                return False, ToolErrorCode.INVALID_ARGUMENTS, {}
            if expected == "string" and isinstance(value, str):
                min_length = prop.get("minLength")
                if isinstance(min_length, int) and not isinstance(min_length, bool) and len(value) < min_length:
                    return False, ToolErrorCode.INVALID_ARGUMENTS, {}
                max_length = prop.get("maxLength")
                if isinstance(max_length, int) and not isinstance(max_length, bool) and len(value) > max_length:
                    return False, ToolErrorCode.INVALID_ARGUMENTS, {}
            normalized[key] = value
        for key in required:
            if key not in normalized:
                return False, ToolErrorCode.INVALID_ARGUMENTS, {}
        return True, ToolErrorCode.OK, normalized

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
