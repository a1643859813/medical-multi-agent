"""Tests for the ControlledToolExecutor three-phase loop."""

from __future__ import annotations

import copy
import json
import time
import unittest
from pathlib import Path
from typing import Any

from agent.model_client import ModelReply, ToolCall
from agent.schemas import RouteType
from agent.tooling.contracts import (
    DEFAULT_LOOP_LIMITS,
    ToolCallRequest,
    ToolErrorCode,
    ToolExecutionContext,
    ToolLoopLimits,
    ToolResult,
    ToolResultStatus,
)
from agent.tooling.executor import (
    ControlledToolExecutor,
    SAFE_LOOP_FALLBACK,
)
from agent.tooling.icd10_tools import LookupICD10CandidatesTool
from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool
from agent.tooling.registry import ToolRegistry
from rag.schemas import DocumentChunk, SearchHit
from rag.vector_store import InMemoryVectorStore
from tools.icd10.loader import load_icd10
from tools.icd10.search import ICD10SearchIndex


def _hit(
    chunk_id: str, source_type: str, text: str, title: str = "工程资料"
) -> SearchHit:
    return SearchHit(
        DocumentChunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text=text,
            title=title,
            section_path=["测试章节"],
            chunk_index=0,
            char_start=0,
            char_end=len(text),
            metadata={
                "source_type": source_type,
                "publisher": "fixture",
                "version": "v1",
                "publish_date": "2025-01-01",
                "source_url": "",
            },
        ),
        0.9,
        1,
    )


class _FakeRetriever:
    def __init__(self, hits: list[SearchHit] | None = None) -> None:
        self.vector_store = InMemoryVectorStore()
        self.hits = list(hits or [])
        self.calls = 0

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold=None,
        max_chunks_per_document=None,
    ) -> list[SearchHit]:
        self.calls += 1
        return list(self.hits[:top_k])


class _SleepyRetriever:
    def __init__(self, sleep_seconds: float) -> None:
        self.vector_store = InMemoryVectorStore()
        self.sleep_seconds = sleep_seconds
        self.calls = 0

    def retrieve(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        self.calls += 1
        time.sleep(self.sleep_seconds)
        return [_hit("s1", "clinical_guideline", "睡眠证据")]


class _RaisingRetriever:
    def __init__(self, exc: BaseException) -> None:
        self.vector_store = InMemoryVectorStore()
        self.exc = exc

    def retrieve(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        raise self.exc


class _SequencedModelClient:
    """Returns replies in order; records every call."""

    def __init__(self, replies: list[ModelReply]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self.errors_after = None
        self._index = 0

    def chat(self, messages, tools=None):
        self.requests.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools)})
        if self.errors_after is not None and self._index >= self.errors_after:
            raise RuntimeError("simulated model failure")
        reply = self.replies[min(self._index, len(self.replies) - 1)]
        self._index += 1
        return copy.deepcopy(reply)


def _build_messages(user_message: str = "测试问题") -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": user_message},
    ]


def _build_registry(retriever=None, icd_index=None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(RetrieveGeneralEvidenceTool(retriever, top_k=2))
    registry.register(LookupICD10CandidatesTool(icd_index, top_k=3))
    return registry


def _icd_index() -> ICD10SearchIndex:
    fixture = Path(__file__).parent / "fixtures" / "icd10_fixture.csv"
    return ICD10SearchIndex(load_icd10(fixture))


class ControlledExecutorPhaseOneTests(unittest.TestCase):
    def test_01_first_call_passes_whitelist_tools(self) -> None:
        registry = _build_registry()
        client = _SequencedModelClient([ModelReply(content="直接回答")])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.final_answer, "直接回答")
        self.assertEqual(result.tool_calls_attempted, 0)
        self.assertFalse(result.fallback_triggered)
        tools = client.requests[0]["tools"]
        self.assertEqual({schema["function"]["name"] for schema in tools}, {
            "retrieve_general_evidence",
            "lookup_icd10_candidates",
        })

    def test_02_no_tool_calls_uses_first_reply_content(self) -> None:
        registry = _build_registry()
        client = _SequencedModelClient([ModelReply(content="直接回答")])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.final_answer, "直接回答")
        self.assertEqual(client._index, 1)

    def test_03_no_tools_for_route_returns_safe_fallback(self) -> None:
        registry = ToolRegistry()
        client = _SequencedModelClient([ModelReply(content="never called")])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.SYMPTOM_COLLECTION)
        self.assertEqual(result.final_answer, SAFE_LOOP_FALLBACK)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.error_code, ToolErrorCode.MISSING_DEPENDENCY)
        self.assertEqual(client._index, 0)


class ControlledExecutorPhaseTwoTests(unittest.TestCase):
    def test_04_single_tool_call_completes_loop(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据一")])
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"})],
        )
        second = ModelReply(content="已根据证据回答")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.final_answer, "已根据证据回答")
        self.assertEqual(result.tool_calls_attempted, 1)
        self.assertEqual(len(result.rag_chunks), 1)
        self.assertEqual(result.rag_chunks[0]["title"], "工程资料")
        self.assertEqual(client._index, 2)
        second_call = client.requests[1]
        self.assertIsNone(second_call["tools"])

    def test_05_two_tool_calls_completes_loop(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据一")])
        registry = _build_registry(retriever=retriever, icd_index=_icd_index())
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"}),
                ToolCall("call_2", "lookup_icd10_candidates", {"query": "高血压"}),
            ],
        )
        second = ModelReply(content="综合回答")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.final_answer, "综合回答")
        self.assertEqual(result.tool_calls_attempted, 2)
        self.assertTrue(len(result.rag_chunks) >= 1)
        self.assertTrue(len(result.icd_candidates) >= 1)

    def test_06_three_tool_calls_drops_third(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据一")])
        registry = _build_registry(retriever=retriever, icd_index=_icd_index())
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"}),
                ToolCall("call_2", "lookup_icd10_candidates", {"query": "高血压"}),
                ToolCall("call_3", "retrieve_general_evidence", {"query": "高血压"}),
            ],
        )
        second = ModelReply(content="完成")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.tool_calls_attempted, 2)
        self.assertTrue(any(e.error_code == ToolErrorCode.LIMIT_EXCEEDED for e in result.tool_events))

    def test_07_duplicate_call_skipped(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据一")])
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"}),
                ToolCall("call_2", "retrieve_general_evidence", {"query": "高血压"}),
            ],
        )
        second = ModelReply(content="完成")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.tool_calls_attempted, 1)
        self.assertTrue(any(e.error_code == ToolErrorCode.DUPLICATE_CALL for e in result.tool_events))

    def test_08_unknown_tool_recorded(self) -> None:
        registry = _build_registry()
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "mystery_tool", {"query": "x"})],
        )
        second = ModelReply(content="完成")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.error_code, ToolErrorCode.LOOP_OVERRIDE)
        self.assertTrue(any(e.error_code == ToolErrorCode.NOT_REGISTERED for e in result.tool_events))

    def test_09_invalid_arguments_recorded(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据一")])
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"unknown_key": "x"})],
        )
        second = ModelReply(content="完成")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.fallback_triggered)
        self.assertTrue(any(e.error_code == ToolErrorCode.INVALID_ARGUMENTS for e in result.tool_events))

    def test_10_tool_exception_is_safe(self) -> None:
        retriever = _RaisingRetriever(RuntimeError("private traceback"))
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"})],
        )
        second = ModelReply(content="完成")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertFalse(result.fallback_triggered)
        self.assertEqual(result.final_answer, "完成")
        event = next(e for e in result.tool_events if e.tool_name == "retrieve_general_evidence")
        self.assertEqual(event.status, ToolResultStatus.ERROR)
        self.assertEqual(event.error_code, ToolErrorCode.EXECUTION_ERROR)

    def test_11_tool_empty_result_is_safe(self) -> None:
        retriever = _FakeRetriever([])
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"})],
        )
        second = ModelReply(content="无可用证据")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.rag_chunks, [])
        self.assertEqual(result.final_answer, "无可用证据")
        event = next(e for e in result.tool_events if e.tool_name == "retrieve_general_evidence")
        self.assertEqual(event.status, ToolResultStatus.EMPTY)

    def test_12_second_model_call_with_tool_calls_safe_fallback(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据一")])
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"})],
        )
        second = ModelReply(
            content="试图再次调用",
            tool_calls=[ToolCall("call_2", "retrieve_general_evidence", {"query": "高血压"})],
        )
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.final_answer, SAFE_LOOP_FALLBACK)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.error_code, ToolErrorCode.LOOP_OVERRIDE)
        self.assertEqual(client._index, 2)

    def test_13_per_tool_timeout(self) -> None:
        retriever = _SleepyRetriever(sleep_seconds=0.1)
        registry = _build_registry(retriever=retriever)
        limits = ToolLoopLimits(
            max_tool_calls=2,
            per_tool_timeout_seconds=0.01,
            total_timeout_seconds=6.0,
        )
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry, limits=limits)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        event = next(e for e in result.tool_events if e.tool_name == "retrieve_general_evidence")
        self.assertEqual(event.status, ToolResultStatus.TIMEOUT)

    def test_14_total_timeout_aborts_remaining(self) -> None:
        retriever = _SleepyRetriever(sleep_seconds=0.1)
        registry = _build_registry(retriever=retriever)
        limits = ToolLoopLimits(
            max_tool_calls=2,
            per_tool_timeout_seconds=2.0,
            total_timeout_seconds=0.01,
        )
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("call_1", "retrieve_general_evidence", {"query": "x"}),
                ToolCall("call_2", "retrieve_general_evidence", {"query": "y"}),
            ],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry, limits=limits)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        timeouts = [e for e in result.tool_events if e.error_code == ToolErrorCode.TIMEOUT]
        self.assertGreaterEqual(len(timeouts), 1)

    def test_15_rag_chunks_are_clipped(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "私密内容")])
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"})],
        )
        second = ModelReply(content="完成")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        chunk = result.rag_chunks[0]
        self.assertEqual(set(chunk.keys()), {
            "citation_id", "title", "section", "publisher", "version",
            "publish_date", "text",
        })
        self.assertNotIn("source_url", chunk)

    def test_16_icd_candidates_have_no_diagnostic_notice_in_data(self) -> None:
        registry = _build_registry(icd_index=_icd_index())
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "lookup_icd10_candidates", {"query": "高血压"})],
        )
        second = ModelReply(content="完成")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.icd_candidates)
        for candidate in result.icd_candidates:
            self.assertEqual(set(candidate.keys()), {
                "code", "name", "category", "parent_code", "match_type", "score",
            })

    def test_17_arguments_missing_required(self) -> None:
        registry = _build_registry()
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.fallback_triggered)
        self.assertTrue(any(e.error_code == ToolErrorCode.INVALID_ARGUMENTS for e in result.tool_events))

    def test_18_model_failure_during_summary_returns_safe_fallback(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据")])
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="never reached")
        client = _SequencedModelClient([first, second])
        client.errors_after = 1
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.final_answer, SAFE_LOOP_FALLBACK)

    def test_19_model_failure_during_planning_returns_safe_fallback(self) -> None:
        registry = _build_registry()
        client = _SequencedModelClient([ModelReply(content="never")])
        client.errors_after = 0
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.final_answer, SAFE_LOOP_FALLBACK)

    def test_20_default_limits_match_policy(self) -> None:
        self.assertEqual(DEFAULT_LOOP_LIMITS.max_tool_calls, 2)
        self.assertEqual(DEFAULT_LOOP_LIMITS.per_tool_timeout_seconds, 2.0)
        self.assertEqual(DEFAULT_LOOP_LIMITS.total_timeout_seconds, 6.0)

    def test_21_empty_summary_content_returns_safe_fallback(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据")])
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="   ")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.final_answer, SAFE_LOOP_FALLBACK)
        self.assertTrue(result.fallback_triggered)

    def test_22_non_string_argument_recorded_as_invalid(self) -> None:
        registry = _build_registry()
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": 123})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.fallback_triggered)
        self.assertTrue(any(e.error_code == ToolErrorCode.INVALID_ARGUMENTS for e in result.tool_events))

    def test_23_normalize_call_rejects_non_string_name(self) -> None:
        class _WeirdCall:
            id = "x"
            name = None
            arguments = {"query": "x"}

        request = ControlledToolExecutor._normalize_call(_WeirdCall())
        self.assertIsNone(request)

    def test_24_normalize_call_rejects_non_dict_arguments(self) -> None:
        class _WeirdCall:
            id = "x"
            name = "t"
            arguments = "not-a-dict"

        request = ControlledToolExecutor._normalize_call(_WeirdCall())
        self.assertIsNone(request)

    def test_25_tool_call_request_canonical_key(self) -> None:
        call = ToolCallRequest(
            call_id="1", tool_name="t", arguments={"b": 2, "a": 1}
        )
        self.assertEqual(
            call.canonical_key(),
            ("t", '{"a": 1, "b": 2}'),
        )
        other = ToolCallRequest(
            call_id="1", tool_name="t", arguments={"a": 1, "b": 2}
        )
        self.assertEqual(call.canonical_key(), other.canonical_key())

    def test_26_protocol_consistency_partial_invalid(self) -> None:
        """When some raw calls are invalid, assistant tool_calls only contain the
        call_ids that have a corresponding tool response, so the protocol is
        consistent across the planning and summary rounds."""
        registry = _build_registry()
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("ok_1", "retrieve_general_evidence", {"query": "高血压"}),
                ToolCall("bad_unknown", "mystery_tool", {"query": "x"}),
                ToolCall("bad_args", "retrieve_general_evidence", {"unknown": "x"}),
                ToolCall("ok_2", "retrieve_general_evidence", {"query": "糖尿病"}),
            ],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertFalse(result.fallback_triggered)
        self.assertEqual(result.tool_calls_attempted, 2)
        second_call = client.requests[1]
        assistant_msg = second_call["messages"][-3]
        tool_msgs = second_call["messages"][-2:]
        assistant_ids = {item["id"] for item in assistant_msg["tool_calls"]}
        tool_ids = {item["tool_call_id"] for item in tool_msgs}
        self.assertEqual(assistant_ids, tool_ids)
        self.assertEqual(assistant_ids, {"ok_1", "ok_2"})
        self.assertNotIn("bad_unknown", assistant_ids)
        self.assertNotIn("bad_args", assistant_ids)

    def test_27_one_success_one_failure_continues(self) -> None:
        """A success plus a failed tool call still produces a usable summary
        based on the successful result; the failed call is also surfaced as
        a tool response so the model can react to it."""
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", "证据一")])
        registry = _build_registry(retriever=retriever)

        class _BoomTool:
            name = "boom"
            allowed_routes = frozenset({"medical_qa"})

            def openai_schema(self) -> dict[str, Any]:
                return {
                    "type": "function",
                    "function": {
                        "name": "boom",
                        "description": "boom",
                        "parameters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    },
                }

            def run(self, context, arguments):
                return ToolResult(
                    tool_name=self.name,
                    status=ToolResultStatus.ERROR,
                    data={},
                    error_code=ToolErrorCode.EXECUTION_ERROR,
                )

        registry.register(_BoomTool())
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("ok_call", "retrieve_general_evidence", {"query": "高血压"}),
                ToolCall("bad_call", "boom", {"query": "高血压"}),
            ],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertFalse(result.fallback_triggered)
        self.assertEqual(result.final_answer, "ok")
        self.assertEqual(result.tool_calls_attempted, 2)
        self.assertEqual(len(result.rag_chunks), 1)
        second_call = client.requests[1]
        assistant_msg = second_call["messages"][-3]
        tool_msgs = second_call["messages"][-2:]
        assistant_ids = {item["id"] for item in assistant_msg["tool_calls"]}
        tool_ids = {item["tool_call_id"] for item in tool_msgs}
        self.assertEqual(assistant_ids, tool_ids)
        self.assertEqual(assistant_ids, {"ok_call", "bad_call"})

    def test_28_all_fail_returns_fallback(self) -> None:
        """All tool calls invalid → no executed calls → safe fallback."""
        registry = _build_registry()
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("c1", "mystery", {"query": "x"}),
                ToolCall("c2", "retrieve_general_evidence", {"bogus": 1}),
            ],
        )
        second = ModelReply(content="never")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.final_answer, SAFE_LOOP_FALLBACK)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.error_code, ToolErrorCode.LOOP_OVERRIDE)
        self.assertEqual(client._index, 1)

    def test_29_total_timeout_blocks_summary_call(self) -> None:
        """When the total deadline is exhausted before the summary, the
        executor must not call the model a third time."""
        retriever = _SleepyRetriever(sleep_seconds=0.1)
        registry = _build_registry(retriever=retriever)
        limits = ToolLoopLimits(
            max_tool_calls=2,
            per_tool_timeout_seconds=0.05,
            total_timeout_seconds=0.01,
        )
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="never")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry, limits=limits)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.error_code, ToolErrorCode.TIMEOUT)
        self.assertEqual(result.final_answer, SAFE_LOOP_FALLBACK)
        self.assertEqual(client._index, 1)

    def test_30_total_timeout_drops_result_from_messages(self) -> None:
        """A tool result that arrives after the total deadline must not
        appear in the assistant tool_calls or in the tool messages."""
        retriever = _SleepyRetriever(sleep_seconds=0.1)
        registry = _build_registry(retriever=retriever)
        limits = ToolLoopLimits(
            max_tool_calls=2,
            per_tool_timeout_seconds=0.5,
            total_timeout_seconds=0.01,
        )
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="never")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry, limits=limits)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.tool_calls_attempted, 0)
        self.assertEqual(result.rag_chunks, [])

    def test_31_oversized_query_rejected(self) -> None:
        """A query longer than the schema's maxLength must be rejected."""
        registry = _build_registry()
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x" * 500})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertTrue(result.fallback_triggered)
        self.assertTrue(any(e.error_code == ToolErrorCode.INVALID_ARGUMENTS for e in result.tool_events))

    def test_32_chunk_text_truncated(self) -> None:
        long_text = "A" * 5000
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", long_text)])
        registry = ToolRegistry()
        from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool
        rag = RetrieveGeneralEvidenceTool(retriever, top_k=1, max_chunk_text_chars=300)
        registry.register(rag)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(len(result.rag_chunks[0]["text"]), 300)

    def test_33_source_url_never_reaches_model(self) -> None:
        retriever = _FakeRetriever(
            [_hit("c1", "clinical_guideline", "evidence", title="title")]
        )
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        executor.run(_build_messages(), RouteType.MEDICAL_QA)
        summary_messages = client.requests[1]["messages"]
        joined = json.dumps(summary_messages, ensure_ascii=False)
        self.assertNotIn("source_url", joined)

    def test_34_source_type_missing_filtered(self) -> None:
        retriever = _FakeRetriever(
            [_hit("c1", "", "evidence"), _hit("c2", "other_type", "evidence")]
        )
        registry = _build_registry(retriever=retriever)
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(_build_messages(), RouteType.MEDICAL_QA)
        self.assertEqual(result.rag_chunks, [])


if __name__ == "__main__":
    unittest.main()
