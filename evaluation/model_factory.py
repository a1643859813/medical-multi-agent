"""Evaluation model clients built on existing Agent clients."""

from __future__ import annotations

from dataclasses import dataclass
import copy
from typing import Any

from agent.model_client import (
    MockModelClient,
    ModelClient,
    ModelReply,
    OpenAICompatibleModelClient,
)


class CountingModelClient:
    def __init__(self, delegate: ModelClient) -> None:
        self.delegate = delegate
        self.calls = 0
        self.last_messages: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        repetition_penalty: float | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelReply:
        self.calls += 1
        self.last_messages = copy.deepcopy(messages)
        return self.delegate.chat(
            messages,
            tools,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            max_tokens=max_tokens,
        )


@dataclass
class EvaluationClients:
    router: CountingModelClient
    business: CountingModelClient


def create_model_client(
    mode: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout: float = 60.0,
    temperature: float = 0.2,
    mock_reply: str = "评测用模拟回答",
    mock_error: BaseException | None = None,
) -> CountingModelClient:
    if mode == "mock":
        return CountingModelClient(
            MockModelClient(ModelReply(content=mock_reply), error=mock_error)
        )
    if mode != "endpoint":
        raise ValueError("mode must be mock or endpoint")
    if not base_url:
        raise ValueError("endpoint mode requires base_url")
    if not model:
        raise ValueError("endpoint mode requires model")
    return CountingModelClient(
        OpenAICompatibleModelClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            temperature=temperature,
        )
    )


def smoke_check(client: ModelClient) -> tuple[bool, str | None]:
    try:
        reply = client.chat([{"role": "user", "content": "请只回复：连接成功"}])
        if not isinstance(reply, ModelReply):
            raise TypeError("smoke check returned an invalid reply")
        if not isinstance(reply.content, str) or not isinstance(reply.tool_calls, list):
            raise TypeError("smoke check reply structure is invalid")
        if not reply.content.strip() and not reply.tool_calls:
            raise ValueError("smoke check reply is empty")
        return True, None
    except Exception as exc:
        return False, type(exc).__name__
