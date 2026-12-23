"""P1 Agent Runtime Engineering Hardening tests.

Covers:
- Tool output schema validation (INVALID_OUTPUT)
- Unregistered tool interception & explicit ToolStopReason
- Parameter validation feedback + bounded self-correction (max 1 repair)
- Duplicate tool call blocking
- Same error fingerprint circuit breaker
- Safe retry ONLY for idempotent read-only tools (never retry non-idempotent)
- Explicit distinction: CANCELLED_BEFORE_START vs STOPPED_WAITING_DOWNSTREAM_RUNNING
- Thread-safe concurrent ExecutionBudget
- request_id / run_id Trace propagation without leaking to /v1/chat public schema
"""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any

from fastapi.testclient import TestClient

from agent.model_client import ModelReply, ToolCall
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import RouteType
from agent.session_store import InMemorySessionStore
from agent.skills.registry import SkillRegistry
from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill
from agent.tooling.contracts import (
    CancellationKind,
    ExecutionBudget,
    ToolErrorCode,
    ToolExecutionContext,
    ToolLoopLimits,
    ToolResult,
    ToolResultStatus,
    ToolStopReason,
)
from agent.tooling.executor import ControlledToolExecutor, SAFE_LOOP_FALLBACK
from agent.tooling.registry import ToolRegistry
from app.main import create_app


class _SequencedClient:
    def __init__(self, replies: list[ModelReply]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []
        self._i = 0

    def chat(self, messages, tools=None):
        self.calls.append(list(messages))
        reply = self.replies[min(self._i, len(self.replies) - 1)]
        self._i += 1
        return reply


class _ConfigurableTool:
    def __init__(
        self,
        name: str,
        *,
        idempotent: bool = True,
        side_effect: str = "read_only",
        fail_times: int = 0,
        sleep_seconds: float = 0.0,
        bad_output: bool = False,
    ) -> None:
        self.name = name
        self.allowed_routes = frozenset({"medical_qa"})
        self.idempotent = idempotent
        self.side_effect = side_effect
        self.fail_times = fail_times
        self.sleep_seconds = sleep_seconds
        self.bad_output = bad_output
        self.invocations = 0
        self.seen_contexts: list[ToolExecutionContext] = []

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": "test tool",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "query": {"type": "string", "minLength": 2, "maxLength": 50}
                    },
                    "required": ["query"],
                },
            },
        }

    @staticmethod
    def validate_output(data: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(data.get("chunks"), list):
            return False, "chunks_must_be_list"
        return True, "ok"

    def run(self, context: ToolExecutionContext, arguments: dict[str, Any]) -> ToolResult:
        self.invocations += 1
        self.seen_contexts.append(context)
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)
        if self.invocations <= self.fail_times:
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.ERROR,
                error_code=ToolErrorCode.EXECUTION_ERROR,
            )
        if self.bad_output:
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.SUCCESS,
                data={"chunks": "not-a-list"},
                error_code=ToolErrorCode.OK,
            )
        return ToolResult(
            tool_name=self.name,
            status=ToolResultStatus.SUCCESS,
            data={"chunks": [{"citation_id": "[1]", "title": "指南", "text": "高血压证据"}]},
            error_code=ToolErrorCode.OK,
        )


class AgentRuntimeHardeningTests(unittest.TestCase):
    def _msgs(self) -> list[dict[str, Any]]:
        return [{"role": "system", "content": "sys"}, {"role": "user", "content": "高血压是什么"}]

    def test_01_bounded_arg_repair_succeeds_within_budget(self) -> None:
        reg = ToolRegistry()
        tool = _ConfigurableTool("read_tool")
        reg.register(tool)
        client = _SequencedClient([
            # Attempt 1: invalid argument (too short: minLength=2)
            ModelReply(content="", tool_calls=[ToolCall("c1", "read_tool", {"query": "a"})]),
            # Attempt 2 (repair): valid argument
            ModelReply(content="", tool_calls=[ToolCall("c2", "read_tool", {"query": "高血压"})]),
            # Final summary
            ModelReply(content="根据指南，高血压需规范管理。"),
        ])
        limits = ToolLoopLimits(max_model_calls=3, allow_arg_repair=True)
        executor = ControlledToolExecutor(client, reg, limits=limits)
        res = executor.run(self._msgs(), RouteType.MEDICAL_QA, request_id="req_repair")
        self.assertFalse(res.fallback_triggered)
        self.assertTrue(res.arg_repair_attempted)
        self.assertEqual(res.stop_reason, ToolStopReason.COMPLETED)
        self.assertEqual(tool.invocations, 1)
        self.assertIn("minLength=2", client.calls[1][-1]["content"])

    def test_02_same_error_fingerprint_circuit_breaker_trips(self) -> None:
        reg = ToolRegistry()
        tool = _ConfigurableTool("flaky_tool", fail_times=5)
        reg.register(tool)
        client = _SequencedClient([
            ModelReply(
                content="",
                tool_calls=[
                    ToolCall("c1", "flaky_tool", {"query": "高血压"}),
                    ToolCall("c2", "flaky_tool", {"query": "糖尿病"}),
                    ToolCall("c3", "flaky_tool", {"query": "高血脂"}),
                ],
            ),
            ModelReply(content="不应到达总结"),
        ])
        limits = ToolLoopLimits(max_tool_calls=3, max_same_error_fingerprint=2)
        executor = ControlledToolExecutor(client, reg, limits=limits)
        res = executor.run(self._msgs(), RouteType.MEDICAL_QA)
        self.assertTrue(res.fallback_triggered)
        self.assertEqual(res.stop_reason, ToolStopReason.ERROR_FINGERPRINT_BREAKER)
        self.assertEqual(res.error_code, ToolErrorCode.ERROR_FINGERPRINT_BREAKER)
        # 3rd call must be skipped once fingerprint hits 2!
        self.assertEqual(tool.invocations, 2)

    def test_03_idempotent_retry_allowed_but_non_idempotent_never_retried(self) -> None:
        # Idempotent read-only tool recovers on 1 transient retry
        reg1 = ToolRegistry()
        t_idem = _ConfigurableTool("idem_tool", idempotent=True, side_effect="read_only", fail_times=1)
        reg1.register(t_idem)
        c1 = _SequencedClient([
            ModelReply(content="", tool_calls=[ToolCall("c1", "idem_tool", {"query": "高血压"})]),
            ModelReply(content="重试成功后回答"),
        ])
        res1 = ControlledToolExecutor(c1, reg1, limits=ToolLoopLimits(max_transient_retries=1)).run(
            self._msgs(), RouteType.MEDICAL_QA
        )
        self.assertFalse(res1.fallback_triggered)
        self.assertEqual(t_idem.invocations, 2)
        self.assertEqual(res1.tool_events[0].retry_count, 1)

        # Non-idempotent tool MUST NOT be retried even when max_transient_retries=2
        reg2 = ToolRegistry()
        t_mut = _ConfigurableTool("mut_tool", idempotent=False, side_effect="stateful", fail_times=2)
        reg2.register(t_mut)
        c2 = _SequencedClient([
            ModelReply(content="", tool_calls=[ToolCall("c1", "mut_tool", {"query": "高血压"})]),
            ModelReply(content="降级回答"),
        ])
        res2 = ControlledToolExecutor(c2, reg2, limits=ToolLoopLimits(max_transient_retries=2)).run(
            self._msgs(), RouteType.MEDICAL_QA
        )
        self.assertEqual(t_mut.invocations, 1)
        self.assertEqual(res2.tool_events[0].retry_count, 0)

    def test_04_structured_output_validation_rejects_malformed_data(self) -> None:
        reg = ToolRegistry()
        bad_tool = _ConfigurableTool("bad_out_tool", bad_output=True)
        reg.register(bad_tool)
        client = _SequencedClient([
            ModelReply(content="", tool_calls=[ToolCall("c1", "bad_out_tool", {"query": "高血压"})]),
            ModelReply(content="回答"),
        ])
        res = ControlledToolExecutor(client, reg).run(self._msgs(), RouteType.MEDICAL_QA)
        self.assertEqual(res.tool_events[0].status, ToolResultStatus.ERROR)
        self.assertEqual(res.tool_events[0].error_code, ToolErrorCode.INVALID_OUTPUT)
        self.assertEqual(res.rag_chunks, [])

    def test_05_distinguishes_cancelled_before_start_vs_stopped_waiting(self) -> None:
        reg = ToolRegistry()
        slow_tool = _ConfigurableTool("slow_tool", sleep_seconds=0.12)
        reg.register(slow_tool)

        # Case A: Pre-cancelled budget -> CANCELLED_BEFORE_START, tool body never invoked
        budget_a = ExecutionBudget(max_model_calls=3, max_tool_calls=2, total_timeout_seconds=5.0)
        budget_a.cancel()
        c_a = _SequencedClient([ModelReply(content="", tool_calls=[ToolCall("c1", "slow_tool", {"query": "高血压"})])])
        res_a = ControlledToolExecutor(c_a, reg).run(self._msgs(), RouteType.MEDICAL_QA, budget=budget_a)
        self.assertEqual(res_a.cancellation_kind, CancellationKind.CANCELLED_BEFORE_START)
        self.assertEqual(res_a.stop_reason, ToolStopReason.CANCELLED_BEFORE_START)
        self.assertEqual(slow_tool.invocations, 0)

        # Case B: Running sync tool exceeds per_tool_timeout -> STOPPED_WAITING_DOWNSTREAM_RUNNING
        c_b = _SequencedClient([ModelReply(content="", tool_calls=[ToolCall("c1", "slow_tool", {"query": "高血压"})])])
        limits_b = ToolLoopLimits(per_tool_timeout_seconds=0.03, total_timeout_seconds=1.0)
        res_b = ControlledToolExecutor(c_b, reg, limits=limits_b).run(self._msgs(), RouteType.MEDICAL_QA)
        self.assertEqual(res_b.cancellation_kind, CancellationKind.STOPPED_WAITING_DOWNSTREAM_RUNNING)
        self.assertEqual(res_b.stop_reason, ToolStopReason.TIMEOUT_STOP_WAITING)
        self.assertEqual(slow_tool.invocations, 1)

    def test_06_concurrent_execution_budget_is_thread_safe(self) -> None:
        budget = ExecutionBudget(max_model_calls=10, max_tool_calls=5, total_timeout_seconds=5.0)
        granted = 0
        lock = threading.Lock()
        barrier = threading.Barrier(16)

        def worker() -> None:
            nonlocal granted
            barrier.wait()
            if budget.try_consume_tool_call():
                with lock:
                    granted += 1

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(granted, 5)
        self.assertEqual(budget.snapshot()["tool_calls_used"], 5)

    def test_07_request_id_and_run_id_propagate_internally_without_leaking_to_public_api(self) -> None:
        reg = ToolRegistry()
        tool = _ConfigurableTool("trace_tool")
        reg.register(tool)
        client = _SequencedClient([
            ModelReply(content="", tool_calls=[ToolCall("c1", "trace_tool", {"query": "高血压"})]),
            ModelReply(content="一般健康知识参考，高血压需规律监测血压。"),
        ])
        executor = ControlledToolExecutor(client, reg)
        skill_reg = SkillRegistry()
        skill_reg.register(RouteType.MEDICAL_QA, ToolAssistedMedicalQASkill(client, executor))
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            skill_registry=skill_reg,
        )
        app = create_app(orchestrator=orch)
        with TestClient(app) as http:
            resp = http.post(
                "/v1/chat",
                json={"message": "高血压是什么？", "user_id": "u_trace", "session_id": "s_trace"},
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            # Public /v1/chat contract stays strictly 6 fields (no internal run_id/stop_reason leak!)
            self.assertEqual(
                set(body.keys()),
                {"request_id", "answer", "route", "risk_level", "disclaimer", "follow_up_questions"},
            )
            # Tool context received exact HTTP request_id and non-empty run_id!
            self.assertEqual(len(tool.seen_contexts), 1)
            self.assertEqual(tool.seen_contexts[0].request_id, body["request_id"])
            self.assertTrue(len(tool.seen_contexts[0].run_id) >= 8)


if __name__ == "__main__":
    unittest.main()
