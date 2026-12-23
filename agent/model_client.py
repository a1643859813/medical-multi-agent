"""Small, synchronous clients for OpenAI-compatible model services."""

from __future__ import annotations

import copy
import json
import math
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    """A model-requested function call in OpenAI-compatible form."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelReply:
    """The stable reply shape exposed to later Agent modules."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_finish_reason: str | None = None
    usage: dict[str, int] | None = None
    reasoning_content: str | None = None


class ModelClient(Protocol):
    """The only model operation required by later Agent modules."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        repetition_penalty: float | None = None,
    ) -> ModelReply:
        ...


class ModelClientError(RuntimeError):
    """A model failure with a safe public message and retained root cause."""

    def __init__(self, public_message: str, internal_error: BaseException | None = None) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.internal_error = internal_error


@dataclass
class RecordedRequest:
    """One call captured by MockModelClient for offline assertions."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    repetition_penalty: float | None = None
    temperature: float | None = None
    max_tokens: int | None = None


class MockModelClient:
    """A deterministic client that never performs network I/O."""

    def __init__(
        self,
        reply: ModelReply | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.reply = reply or ModelReply()
        self.error = error
        self.requests: list[RecordedRequest] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        repetition_penalty: float | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelReply:
        self.requests.append(
            RecordedRequest(
                copy.deepcopy(messages),
                copy.deepcopy(tools),
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        if self.error is not None:
            raise self.error
        return copy.deepcopy(self.reply)


class OpenAICompatibleModelClient:
    """Minimal OpenAI-compatible Chat Completions client.

    A base model, an adapter-backed model and a merged model all use this same
    client. The serving layer decides what the public ``model`` name points to.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        temperature: float = 0.2,
        max_tokens: int | None = 384,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        if max_tokens is not None:
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
                raise TypeError("max_tokens must be a positive integer or None")
            if max_tokens <= 0:
                raise ValueError("max_tokens must be a positive integer or None")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body) if extra_body else None

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        repetition_penalty: float | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelReply:
        repetition_penalty = self._validate_repetition_penalty(repetition_penalty)
        temperature_value = self.temperature if temperature is None else temperature
        if isinstance(temperature_value, bool) or not isinstance(temperature_value, (int, float)):
            raise TypeError("temperature must be a number or None")
        if not math.isfinite(float(temperature_value)) or not 0.0 <= float(temperature_value) <= 2.0:
            raise ValueError("temperature must be within [0, 2]")
        max_tokens_value = self.max_tokens if max_tokens is None else max_tokens
        if max_tokens_value is not None:
            if isinstance(max_tokens_value, bool) or not isinstance(max_tokens_value, int):
                raise TypeError("max_tokens must be a positive integer or None")
            if max_tokens_value <= 0:
                raise ValueError("max_tokens must be a positive integer or None")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature_value),
        }
        if max_tokens_value is not None:
            payload["max_tokens"] = max_tokens_value
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty
        if tools:
            payload["tools"] = tools
        if self.extra_body:
            for k, v in self.extra_body.items():
                if k not in ("model", "messages"):
                    payload[k] = v

        response = self._request(payload)
        return self._parse_reply(response)

    @staticmethod
    def _validate_repetition_penalty(value: float | None) -> float | None:
        """Return a validated penalty, or None when the caller omitted it."""

        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                "repetition_penalty must be a finite positive number or None"
            )
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or value <= 0:
            raise ValueError(
                "repetition_penalty must be a finite positive number or None"
            )
        return value

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
            decoded = json.loads(raw)
        except urllib.error.HTTPError as exc:
            raise ModelClientError("模型服务暂时不可用", exc) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise ModelClientError("模型请求超时", exc) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ModelClientError("模型请求超时", exc) from exc
            raise ModelClientError("模型服务暂时不可用", exc) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ModelClientError("模型响应格式无效", exc) from exc
        except OSError as exc:
            raise ModelClientError("模型服务暂时不可用", exc) from exc

        if not isinstance(decoded, dict):
            error = TypeError("response root is not an object")
            raise ModelClientError("模型响应格式无效", error) from error
        return decoded

    @staticmethod
    def _parse_reply(response: dict[str, Any]) -> ModelReply:
        try:
            choices = response["choices"]
            if not isinstance(choices, list) or not choices:
                raise ValueError("choices must be a non-empty list")

            choice = choices[0]
            if not isinstance(choice, dict):
                raise TypeError("choice is not an object")
            message = choice["message"]
            if not isinstance(message, dict):
                raise TypeError("message is not an object")

            content = message.get("content")
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise TypeError("content is not a string")

            raw_calls = message.get("tool_calls") or []
            if not isinstance(raw_calls, list):
                raise TypeError("tool_calls is not a list")
            tool_calls = [OpenAICompatibleModelClient._parse_tool_call(item, index) for index, item in enumerate(raw_calls)]

            finish_reason = choice.get("finish_reason")
            if finish_reason is not None and not isinstance(finish_reason, str):
                raise TypeError("finish_reason is not a string")
            raw_usage = response.get("usage")
            usage = None
            if isinstance(raw_usage, dict):
                usage = {
                    "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
                    "total_tokens": int(raw_usage.get("total_tokens") or 0),
                }
            raw_reasoning = message.get("reasoning_content")
            reasoning_content = raw_reasoning if isinstance(raw_reasoning, str) else None
            return ModelReply(content, tool_calls, finish_reason, usage, reasoning_content)
        except ModelClientError:
            raise
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ModelClientError("模型响应格式无效", exc) from exc

    @staticmethod
    def _parse_tool_call(item: Any, index: int) -> ToolCall:
        if not isinstance(item, dict):
            raise TypeError("tool call is not an object")
        function = item["function"]
        if not isinstance(function, dict):
            raise TypeError("tool function is not an object")

        name = function["name"]
        if not isinstance(name, str):
            raise TypeError("tool name is not a string")
        raw_arguments = function.get("arguments") or "{}"
        if isinstance(raw_arguments, str):
            arguments = json.loads(raw_arguments)
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            raise TypeError("tool arguments have an unsupported type")
        if not isinstance(arguments, dict):
            raise TypeError("tool arguments are not an object")

        call_id = item.get("id", f"call_{index}")
        if not isinstance(call_id, str):
            raise TypeError("tool call id is not a string")
        return ToolCall(call_id, name, arguments)
