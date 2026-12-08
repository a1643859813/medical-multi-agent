"""Probe whether an OpenAI-compatible endpoint supports native tool calling.

This script is READ-ONLY with respect to the Agent codebase. It sends one
fixed, non-medical chat-completion request carrying a single innocuous
``tools`` definition and classifies the endpoint's behaviour into one of
four stable outcomes:

* ``SUPPORTED``            — the response contains a well-formed
  ``tool_calls`` block (native OpenAI tool calling works).
* ``IGNORED``              — the request succeeded but the model returned
  plain ``content`` with no ``tool_calls`` (the endpoint silently dropped
  the tools parameter).
* ``FORMAT_INCOMPATIBLE``  — the request succeeded and returned something
  that looks like a tool call but in a shape our ``ModelClient`` cannot
  parse (e.g. ``function_call`` vs ``tool_calls``). The raw reply shape is
  captured (keys only, never the model text) so the main controller can
  design an adapter.
* ``REJECTED``             — the endpoint returned an HTTP error, a
  non-JSON body, or any other failure.

The probe NEVER sends medical content and NEVER reveals response bodies:
only classification codes and the *shape* (JSON key paths) of any
non-standard reply are printed. No model endpoint is contacted unless the
user explicitly runs this script with a ``--base-url``.

This is intentionally separate from ``endpoint_probe.py``, which only
tests plain chat (no tools).
"""

from __future__ import annotations

import argparse
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from time import perf_counter
from typing import Any


# A fixed, non-medical instruction that asks the model to use a harmless
# "noop" tool. This proves the endpoint understands the ``tools`` field
# without touching any medical content or any real Agent tool.
_PROBE_MESSAGE = "如果支持函数调用，请调用 noop_probe 工具并传入 reason 参数。"
_PROBE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "noop_probe",
            "description": "一个无害的探测工具，仅用于验证端点是否支持函数调用。",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "reason": {"type": "string", "maxLength": 50},
                },
                "required": ["reason"],
            },
        },
    }
]


class ProbeVerdict(str, Enum):
    SUPPORTED = "supported"
    IGNORED = "ignored"
    FORMAT_INCOMPATIBLE = "format_incompatible"
    REJECTED = "rejected"


@dataclass(frozen=True)
class ToolCallingProbeResult:
    verdict: ProbeVerdict
    http_status: int
    elapsed_ms: float
    detail: str = ""
    reply_shape: tuple[str, ...] = field(default_factory=tuple)
    finish_reason: str | None = None


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _post_chat(
    base_url: str,
    model: str,
    api_key: str | None,
    timeout: float,
) -> tuple[int, dict[str, Any], float]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": _PROBE_MESSAGE}],
        "temperature": 0,
        "tools": _PROBE_TOOLS,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    started = perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(response.getcode())
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise _ProbeRequestError(f"http_{exc.code}", exc.code) from None
    except (TimeoutError, socket.timeout) as exc:
        raise _ProbeRequestError(type(exc).__name__) from None
    except urllib.error.URLError as exc:
        reason = exc.reason
        name = "timeout" if isinstance(reason, (TimeoutError, socket.timeout)) else "connection_error"
        raise _ProbeRequestError(name) from None
    except OSError:
        raise _ProbeRequestError("connection_error") from None
    elapsed_ms = max(0.0, (perf_counter() - started) * 1000)
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise _ProbeRequestError("invalid_json", status) from None
    if not isinstance(payload, dict):
        raise _ProbeRequestError("invalid_response_shape", status)
    return status, payload, elapsed_ms


class _ProbeRequestError(Exception):
    def __init__(self, code: str, http_status: int | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.http_status = http_status


def _collect_shape(value: Any, prefix: str = "") -> tuple[str, ...]:
    """Collect the JSON key paths of a non-standard reply (keys only)."""
    paths: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            here = f"{prefix}.{key}" if prefix else key
            paths.append(here)
            if isinstance(item, (dict, list)):
                paths.extend(_collect_shape(item, here))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            here = f"{prefix}[{index}]"
            if isinstance(item, (dict, list)):
                paths.extend(_collect_shape(item, here))
    return tuple(paths)


def probe_tool_calling(
    base_url: str,
    model: str,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> ToolCallingProbeResult:
    """Send one tools-bearing request and classify the endpoint."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    try:
        status, payload, elapsed_ms = _post_chat(base_url, model, api_key, timeout)
    except _ProbeRequestError as exc:
        return ToolCallingProbeResult(
            verdict=ProbeVerdict.REJECTED,
            http_status=exc.http_status if exc.http_status is not None else 0,
            elapsed_ms=0.0,
            detail=exc.code,
        )
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ToolCallingProbeResult(
            verdict=ProbeVerdict.REJECTED,
            http_status=status,
            elapsed_ms=elapsed_ms,
            detail="missing_or_empty_choices",
        )
    choice = choices[0]
    if not isinstance(choice, dict):
        return ToolCallingProbeResult(
            verdict=ProbeVerdict.REJECTED,
            http_status=status,
            elapsed_ms=elapsed_ms,
            detail="choice_not_object",
        )
    message = choice.get("message")
    if not isinstance(message, dict):
        return ToolCallingProbeResult(
            verdict=ProbeVerdict.REJECTED,
            http_status=status,
            elapsed_ms=elapsed_ms,
            detail="missing_message",
        )
    finish_reason = choice.get("finish_reason")
    tool_calls = message.get("tool_calls")
    function_call = message.get("function_call")

    # Native OpenAI tool calling: a non-empty ``tool_calls`` list.
    if isinstance(tool_calls, list) and tool_calls:
        # Verify each entry carries the expected ``function`` block so the
        # ModelClient._parse_tool_call path can consume it.
        for index, item in enumerate(tool_calls):
            if not isinstance(item, dict):
                return ToolCallingProbeResult(
                    verdict=ProbeVerdict.FORMAT_INCOMPATIBLE,
                    http_status=status,
                    elapsed_ms=elapsed_ms,
                    detail="tool_calls_entry_not_object",
                    reply_shape=_collect_shape(message),
                    finish_reason=_safe_str(finish_reason),
                )
            fn = item.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                return ToolCallingProbeResult(
                    verdict=ProbeVerdict.FORMAT_INCOMPATIBLE,
                    http_status=status,
                    elapsed_ms=elapsed_ms,
                    detail="tool_calls_missing_function",
                    reply_shape=_collect_shape(message),
                    finish_reason=_safe_str(finish_reason),
                )
        return ToolCallingProbeResult(
            verdict=ProbeVerdict.SUPPORTED,
            http_status=status,
            elapsed_ms=elapsed_ms,
            detail=f"tool_calls_count={len(tool_calls)}",
            finish_reason=_safe_str(finish_reason),
        )

    # A non-standard single ``function_call`` (older GLM/vLLM shape).
    if isinstance(function_call, dict):
        return ToolCallingProbeResult(
            verdict=ProbeVerdict.FORMAT_INCOMPATIBLE,
            http_status=status,
            elapsed_ms=elapsed_ms,
            detail="function_call_instead_of_tool_calls",
            reply_shape=_collect_shape(message),
            finish_reason=_safe_str(finish_reason),
        )

    # No tool call at all: the endpoint silently ignored ``tools``.
    return ToolCallingProbeResult(
        verdict=ProbeVerdict.IGNORED,
        http_status=status,
        elapsed_ms=elapsed_ms,
        detail="no_tool_calls_returned",
        reply_shape=_collect_shape(message),
        finish_reason=_safe_str(finish_reason),
    )


def _safe_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="探测OpenAI兼容端点是否支持原生Tool Calling（只读，非医疗）"
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", help="可选；直接传入可能被shell历史记录")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    result = probe_tool_calling(
        args.base_url,
        args.model,
        args.api_key,
        args.timeout,
    )
    print(json.dumps({
        "verdict": result.verdict.value,
        "http_status": result.http_status,
        "elapsed_ms": result.elapsed_ms,
        "detail": result.detail,
        "reply_shape": list(result.reply_shape),
        "finish_reason": result.finish_reason,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
