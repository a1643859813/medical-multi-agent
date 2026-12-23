from __future__ import annotations

import io
import json
import socket
import unittest
import urllib.error
from unittest.mock import patch

from agent.model_client import (
    MockModelClient,
    ModelClientError,
    ModelReply,
    OpenAICompatibleModelClient,
    ToolCall,
)
from agent.router import LLMMedicalRouter, RuleBasedMedicalRouter


class FakeResponse:
    def __init__(self, payload: object) -> None:
        self.body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


class MockModelClientTests(unittest.TestCase):
    def test_01_returns_preset_reply(self) -> None:
        expected = ModelReply("answer", raw_finish_reason="stop")
        self.assertEqual(MockModelClient(expected).chat([]), expected)

    def test_02_records_messages(self) -> None:
        client = MockModelClient()
        messages = [{"role": "user", "content": "hello"}]
        client.chat(messages)
        self.assertEqual(client.requests[0].messages, messages)

    def test_03_records_tools(self) -> None:
        client = MockModelClient()
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        client.chat([], tools)
        self.assertEqual(client.requests[0].tools, tools)

    def test_04_records_omitted_tools_as_none(self) -> None:
        client = MockModelClient()
        client.chat([])
        self.assertIsNone(client.requests[0].tools)

    def test_05_can_raise_configured_error(self) -> None:
        client = MockModelClient(error=RuntimeError("offline failure"))
        with self.assertRaisesRegex(RuntimeError, "offline failure"):
            client.chat([])

    def test_06_instances_do_not_share_request_history(self) -> None:
        first, second = MockModelClient(), MockModelClient()
        first.chat([])
        self.assertEqual(len(first.requests), 1)
        self.assertEqual(second.requests, [])

    def test_07_replies_do_not_share_tool_call_lists(self) -> None:
        first, second = ModelReply(), ModelReply()
        first.tool_calls.append(ToolCall("x", "lookup", {}))
        self.assertEqual(second.tool_calls, [])

    def test_08_records_omitted_repetition_penalty_as_none(self) -> None:
        client = MockModelClient()
        client.chat([])
        self.assertIsNone(client.requests[0].repetition_penalty)

    def test_09_records_explicit_repetition_penalty(self) -> None:
        client = MockModelClient()
        client.chat([], repetition_penalty=1.1)
        self.assertEqual(client.requests[0].repetition_penalty, 1.1)


class OpenAICompatibleModelClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.urlopen_patcher = patch("agent.model_client.urllib.request.urlopen")
        self.urlopen = self.urlopen_patcher.start()
        self.urlopen.return_value = FakeResponse({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    def tearDown(self) -> None:
        self.urlopen_patcher.stop()

    @staticmethod
    def client(base_url: str = "http://localhost:8000/v1", api_key: str | None = None) -> OpenAICompatibleModelClient:
        return OpenAICompatibleModelClient(base_url, "glm-medical", api_key, timeout=12, temperature=0.15)

    def captured_request(self):
        return self.urlopen.call_args.args[0]

    def captured_payload(self) -> dict:
        return json.loads(self.captured_request().data.decode("utf-8"))

    def test_08_url_without_trailing_slash(self) -> None:
        self.client("http://localhost:8000/v1").chat([])
        self.assertEqual(self.captured_request().full_url, "http://localhost:8000/v1/chat/completions")

    def test_09_url_with_trailing_slash(self) -> None:
        self.client("http://localhost:8000/v1/").chat([])
        self.assertEqual(self.captured_request().full_url, "http://localhost:8000/v1/chat/completions")

    def test_10_v1_is_not_duplicated(self) -> None:
        self.client("http://localhost:8000/v1").chat([])
        self.assertNotIn("/v1/v1/", self.captured_request().full_url)

    def test_11_no_authorization_without_api_key(self) -> None:
        self.client().chat([])
        self.assertIsNone(self.captured_request().get_header("Authorization"))

    def test_12_authorization_is_added_with_api_key(self) -> None:
        self.client(api_key="secret-value").chat([])
        self.assertEqual(self.captured_request().get_header("Authorization"), "Bearer secret-value")

    def test_13_tools_none_is_omitted(self) -> None:
        self.client().chat([], None)
        self.assertNotIn("tools", self.captured_payload())

    def test_14_empty_tools_are_omitted(self) -> None:
        self.client().chat([], [])
        self.assertNotIn("tools", self.captured_payload())

    def test_15_non_empty_tools_are_sent(self) -> None:
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        self.client().chat([], tools)
        self.assertEqual(self.captured_payload()["tools"], tools)

    def test_16_core_payload_fields_are_sent(self) -> None:
        messages = [{"role": "user", "content": "hello"}]
        self.client().chat(messages)
        payload = self.captured_payload()
        self.assertEqual(payload["model"], "glm-medical")
        self.assertEqual(payload["messages"], messages)
        self.assertEqual(payload["temperature"], 0.15)
        self.assertEqual(self.urlopen.call_args.kwargs["timeout"], 12)

    def test_17_parses_text_response(self) -> None:
        reply = self.client().chat([])
        self.assertEqual((reply.content, reply.tool_calls, reply.raw_finish_reason), ("ok", [], "stop"))

    def test_18_parses_tool_calls(self) -> None:
        self.urlopen.return_value = FakeResponse({"choices": [{"message": {"content": None, "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": '{"term":"fever"}'}}]}, "finish_reason": "tool_calls"}]})
        reply = self.client().chat([])
        self.assertEqual(reply.tool_calls, [ToolCall("c1", "lookup", {"term": "fever"})])
        self.assertEqual(reply.raw_finish_reason, "tool_calls")

    def test_19_missing_content_becomes_empty_string(self) -> None:
        self.urlopen.return_value = FakeResponse({"choices": [{"message": {}, "finish_reason": None}]})
        self.assertEqual(self.client().chat([]).content, "")

    def test_20_missing_choices_is_safe_error(self) -> None:
        self.urlopen.return_value = FakeResponse({})
        with self.assertRaisesRegex(ModelClientError, "模型响应格式无效"):
            self.client().chat([])

    def test_21_empty_choices_is_safe_error(self) -> None:
        self.urlopen.return_value = FakeResponse({"choices": []})
        with self.assertRaisesRegex(ModelClientError, "模型响应格式无效"):
            self.client().chat([])

    def test_22_missing_message_is_safe_error(self) -> None:
        self.urlopen.return_value = FakeResponse({"choices": [{}]})
        with self.assertRaisesRegex(ModelClientError, "模型响应格式无效"):
            self.client().chat([])

    def test_23_invalid_json_is_safe_error(self) -> None:
        self.urlopen.return_value = FakeResponse(b"not-json")
        with self.assertRaisesRegex(ModelClientError, "模型响应格式无效"):
            self.client().chat([])

    def test_24_http_error_does_not_expose_response_body(self) -> None:
        error = urllib.error.HTTPError("http://internal/v1", 500, "failed", {}, io.BytesIO(b"private response body"))
        self.urlopen.side_effect = error
        with self.assertRaises(ModelClientError) as raised:
            self.client(api_key="secret-value").chat([{"role": "user", "content": "private symptom"}])
        public = str(raised.exception)
        self.assertEqual(public, "模型服务暂时不可用")
        self.assertNotIn("private response body", public)
        self.assertNotIn("secret-value", public)

    def test_25_timeout_does_not_expose_base_url(self) -> None:
        self.urlopen.side_effect = socket.timeout("http://internal-model/v1 timed out")
        with self.assertRaises(ModelClientError) as raised:
            self.client("http://internal-model/v1").chat([])
        self.assertEqual(str(raised.exception), "模型请求超时")
        self.assertNotIn("internal-model", str(raised.exception))

    def test_26_connection_error_does_not_expose_user_message(self) -> None:
        self.urlopen.side_effect = urllib.error.URLError("private symptom text")
        with self.assertRaises(ModelClientError) as raised:
            self.client().chat([{"role": "user", "content": "private symptom text"}])
        self.assertEqual(str(raised.exception), "模型服务暂时不可用")
        self.assertNotIn("private symptom text", str(raised.exception))

    def test_27_error_string_never_contains_api_key(self) -> None:
        self.urlopen.side_effect = urllib.error.URLError("secret-value")
        with self.assertRaises(ModelClientError) as raised:
            self.client(api_key="secret-value").chat([])
        self.assertNotIn("secret-value", str(raised.exception))

    def test_28_repetition_penalty_is_omitted_by_default(self) -> None:
        self.client().chat([])
        self.assertNotIn("repetition_penalty", self.captured_payload())

    def test_29_repetition_penalty_is_sent_when_explicit(self) -> None:
        self.client().chat([], repetition_penalty=1.1)
        self.assertEqual(self.captured_payload()["repetition_penalty"], 1.1)

    def test_30_invalid_repetition_penalty_values_are_rejected(self) -> None:
        invalid_values = (
            ("bool True", True),
            ("bool False", False),
            ("string", "1.1"),
            ("nan", float("nan")),
            ("inf", float("inf")),
            ("-inf", float("-inf")),
            ("zero int", 0),
            ("zero float", 0.0),
            ("negative", -1),
            ("huge int", 10**1000),
        )
        for label, value in invalid_values:
            with self.subTest(value=label), self.assertRaises((TypeError, ValueError)):
                self.client().chat([], repetition_penalty=value)

    def test_31_repetition_penalty_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            self.client().chat([], None, 1.1)  # type: ignore[misc]

    def test_32_router_payload_carries_repetition_penalty_and_max_tokens(self) -> None:
        content = json.dumps(
            {
                "route": "medical_qa",
                "confidence": 0.91,
                "reason_code": "general_medical_knowledge",
            }
        )
        self.urlopen.return_value = FakeResponse(
            {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
        )
        router = LLMMedicalRouter(self.client(), RuleBasedMedicalRouter())
        result = router.route("我最近总是头疼")
        self.assertEqual(result.route.value, "medical_qa")
        payload = self.captured_payload()
        self.assertEqual(payload["repetition_penalty"], 1.1)
        from agent.router import ROUTER_MAX_TOKENS
        # Stage 10 / P2.1: router uses a small output budget and temperature 0.
        self.assertEqual(payload["max_tokens"], ROUTER_MAX_TOKENS)
        self.assertEqual(payload["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
