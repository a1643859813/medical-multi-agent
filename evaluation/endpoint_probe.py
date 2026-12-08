"""Small, safe probes for an explicitly supplied OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from agent.model_client import ModelClientError, OpenAICompatibleModelClient


_SMOKE_MESSAGE = "请只回复：连接成功"


class EndpointProbeError(RuntimeError):
    """A probe failure containing classification only, never response bodies."""

    def __init__(
        self,
        stage: str,
        error_type: str,
        http_status: int | None = None,
    ) -> None:
        super().__init__(f"endpoint probe failed at {stage}: {error_type}")
        self.stage = stage
        self.error_type = error_type
        self.http_status = http_status


@dataclass(frozen=True)
class ModelListProbeResult:
    model_ids: list[str]
    http_status: int
    elapsed_ms: float


@dataclass(frozen=True)
class SmokeChatProbeResult:
    model_id: str
    content: str
    tool_call_count: int
    http_status: int
    elapsed_ms: float


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _request_json(
    request: urllib.request.Request,
    *,
    timeout: float,
    stage: str,
) -> tuple[int, dict[str, Any], float]:
    started = perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(response.getcode())
            raw = response.read()
    except urllib.error.HTTPError as exc:
        error_type = "AuthenticationRequired" if exc.code in {401, 403} else "HTTPError"
        raise EndpointProbeError(stage, error_type, exc.code) from None
    except (TimeoutError, socket.timeout) as exc:
        raise EndpointProbeError(stage, type(exc).__name__) from None
    except urllib.error.URLError as exc:
        reason = exc.reason
        error_type = "TimeoutError" if isinstance(reason, (TimeoutError, socket.timeout)) else "ConnectionError"
        raise EndpointProbeError(stage, error_type) from None
    except OSError:
        raise EndpointProbeError(stage, "ConnectionError") from None
    elapsed_ms = max(0.0, (perf_counter() - started) * 1000)
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise EndpointProbeError(stage, "InvalidJSON", status) from None
    if not isinstance(payload, dict):
        raise EndpointProbeError(stage, "InvalidResponseShape", status)
    return status, payload, elapsed_ms


def list_models(
    base_url: str,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> ModelListProbeResult:
    url = f"{base_url.rstrip('/')}/models"
    request = urllib.request.Request(url, headers=_headers(api_key), method="GET")
    status, payload, elapsed_ms = _request_json(
        request,
        timeout=timeout,
        stage="models_query",
    )
    data = payload.get("data")
    if not isinstance(data, list):
        raise EndpointProbeError("models_parse", "InvalidResponseShape", status)
    model_ids = [item.get("id") for item in data if isinstance(item, dict)]
    if not model_ids or any(not isinstance(model_id, str) or not model_id for model_id in model_ids):
        raise EndpointProbeError("models_parse", "EmptyOrInvalidModelList", status)
    return ModelListProbeResult(list(model_ids), status, elapsed_ms)


def smoke_chat(
    base_url: str,
    model: str,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> SmokeChatProbeResult:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": _SMOKE_MESSAGE}],
        "temperature": 0,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    status, response, elapsed_ms = _request_json(
        request,
        timeout=timeout,
        stage="generation",
    )
    try:
        reply = OpenAICompatibleModelClient._parse_reply(response)
    except ModelClientError:
        raise EndpointProbeError("response_parse", "InvalidModelReply", status) from None
    if not reply.content.strip() and not reply.tool_calls:
        raise EndpointProbeError("response_parse", "EmptyModelReply", status)
    return SmokeChatProbeResult(
        model_id=model,
        content=reply.content,
        tool_call_count=len(reply.tool_calls),
        http_status=status,
        elapsed_ms=elapsed_ms,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="查询OpenAI-compatible模型并执行固定非医疗冒烟请求"
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", help="可选；直接传入可能被shell历史记录")
    parser.add_argument("--models-timeout", type=float, default=10.0)
    parser.add_argument("--smoke-timeout", type=float, default=30.0)
    args = parser.parse_args(argv)
    try:
        models = list_models(args.base_url, args.api_key, args.models_timeout)
    except EndpointProbeError as exc:
        print(json.dumps({
            "success": False,
            "stage": exc.stage,
            "error_type": exc.error_type,
            "http_status": exc.http_status,
        }, ensure_ascii=False))
        return 2
    selected = models.model_ids[0]
    try:
        smoke = smoke_chat(
            args.base_url,
            selected,
            args.api_key,
            args.smoke_timeout,
        )
    except EndpointProbeError as exc:
        print(json.dumps({
            "success": False,
            "stage": exc.stage,
            "error_type": exc.error_type,
            "http_status": exc.http_status,
            "model_ids": models.model_ids,
            "selected_model_id": selected,
            "models_elapsed_ms": models.elapsed_ms,
        }, ensure_ascii=False))
        return 3
    print(json.dumps({
        "success": True,
        "models_http_status": models.http_status,
        "model_ids": models.model_ids,
        "selected_model_id": selected,
        "models_elapsed_ms": models.elapsed_ms,
        "smoke_http_status": smoke.http_status,
        "smoke_reply": smoke.content,
        "smoke_tool_call_count": smoke.tool_call_count,
        "smoke_elapsed_ms": smoke.elapsed_ms,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
