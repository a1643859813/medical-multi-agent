"""Offline tests for evaluation/tool_calling_probe.py.

These tests exercise only the *classification* logic of the probe; they
never contact a network endpoint. ``_post_chat`` is patched to return
synthetic payloads so we can assert the four verdicts deterministically.

This keeps the boundary explicit: the probe's HTTP layer is exercised in
real runs only after the main controller authorises the endpoint.
"""

from __future__ import annotations

import unittest
from unittest import mock

from evaluation.tool_calling_probe import (
    ProbeVerdict,
    _ProbeRequestError,
    probe_tool_calling,
)


def _choice_message(message: dict) -> dict:
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}


class ToolCallingProbeClassificationTests(unittest.TestCase):
    def test_01_native_tool_calls_is_supported(self) -> None:
        payload = _choice_message({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "noop_probe", "arguments": '{"reason":"x"}'},
                }
            ],
        })
        with mock.patch(
            "evaluation.tool_calling_probe._post_chat",
            return_value=(200, payload, 12.5),
        ):
            result = probe_tool_calling("http://x", "m")
        self.assertEqual(result.verdict, ProbeVerdict.SUPPORTED)
        self.assertIn("tool_calls_count=1", result.detail)

    def test_02_no_tool_calls_is_ignored(self) -> None:
        payload = _choice_message({"role": "assistant", "content": "普通回答"})
        with mock.patch(
            "evaluation.tool_calling_probe._post_chat",
            return_value=(200, payload, 5.0),
        ):
            result = probe_tool_calling("http://x", "m")
        self.assertEqual(result.verdict, ProbeVerdict.IGNORED)
        self.assertEqual(result.detail, "no_tool_calls_returned")

    def test_03_function_call_instead_of_tool_calls_is_incompatible(self) -> None:
        payload = _choice_message({
            "role": "assistant",
            "content": "",
            "function_call": {"name": "noop_probe", "arguments": '{"reason":"x"}'},
        })
        with mock.patch(
            "evaluation.tool_calling_probe._post_chat",
            return_value=(200, payload, 5.0),
        ):
            result = probe_tool_calling("http://x", "m")
        self.assertEqual(result.verdict, ProbeVerdict.FORMAT_INCOMPATIBLE)
        self.assertEqual(result.detail, "function_call_instead_of_tool_calls")

    def test_04_tool_calls_missing_function_is_incompatible(self) -> None:
        payload = _choice_message({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function"}],
        })
        with mock.patch(
            "evaluation.tool_calling_probe._post_chat",
            return_value=(200, payload, 5.0),
        ):
            result = probe_tool_calling("http://x", "m")
        self.assertEqual(result.verdict, ProbeVerdict.FORMAT_INCOMPATIBLE)
        self.assertEqual(result.detail, "tool_calls_missing_function")

    def test_05_http_error_is_rejected(self) -> None:
        with mock.patch(
            "evaluation.tool_calling_probe._post_chat",
            side_effect=_ProbeRequestError("http_400", 400),
        ):
            result = probe_tool_calling("http://x", "m")
        self.assertEqual(result.verdict, ProbeVerdict.REJECTED)
        self.assertEqual(result.http_status, 400)
        self.assertEqual(result.detail, "http_400")

    def test_06_empty_choices_is_rejected(self) -> None:
        with mock.patch(
            "evaluation.tool_calling_probe._post_chat",
            return_value=(200, {"choices": []}, 5.0),
        ):
            result = probe_tool_calling("http://x", "m")
        self.assertEqual(result.verdict, ProbeVerdict.REJECTED)
        self.assertEqual(result.detail, "missing_or_empty_choices")

    def test_07_missing_message_is_rejected(self) -> None:
        with mock.patch(
            "evaluation.tool_calling_probe._post_chat",
            return_value=(200, {"choices": [{}]}, 5.0),
        ):
            result = probe_tool_calling("http://x", "m")
        self.assertEqual(result.verdict, ProbeVerdict.REJECTED)
        self.assertEqual(result.detail, "missing_message")

    def test_08_empty_model_rejected(self) -> None:
        with self.assertRaises(ValueError):
            probe_tool_calling("http://x", "  ")

    def test_09_reply_shape_never_leaks_text(self) -> None:
        # A non-standard reply must only report JSON key paths, never values.
        payload = _choice_message({
            "role": "assistant",
            "content": "绝对不能泄露的模型文本",
            "function_call": {"name": "noop_probe", "arguments": "秘密"},
        })
        with mock.patch(
            "evaluation.tool_calling_probe._post_chat",
            return_value=(200, payload, 5.0),
        ):
            result = probe_tool_calling("http://x", "m")
        shape_text = "|".join(result.reply_shape)
        self.assertNotIn("绝对不能泄露", shape_text)
        self.assertNotIn("秘密", shape_text)
        self.assertIn("function_call", shape_text)


if __name__ == "__main__":
    unittest.main()
