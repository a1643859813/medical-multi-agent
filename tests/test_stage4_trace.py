from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from agent.stage_trace import (
    MeasuredModelClient,
    MeasuredRetriever,
    StageTraceCollector,
    measure_stage,
    stage_trace_scope,
    submit_with_trace_context,
)


class _StubRetriever:
    def retrieve(self, query, **kwargs):
        return []


def _record_stage(stage):
    with measure_stage(stage):
        return "finished"


def test_orchestrator_trace_contains_safe_stage_timings_and_request_id():
    raw_model = MockModelClient(ModelReply(content="一般健康信息。"))
    model = MeasuredModelClient(raw_model)
    skill = MedicalQASkill(model, retriever=MeasuredRetriever(_StubRetriever()))
    orchestrator = MedicalAgentOrchestrator(
        router=RuleBasedMedicalRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(),
        medical_qa_skill=skill,
    )

    response = orchestrator.handle(
        "u", "s", "什么是高血压？", request_id="stage-trace-request"
    )
    timings = response.trace.stage_timings

    assert {item.stage for item in timings} >= {
        "Safety", "Router", "Skill", "LLM", "OutputGuard"
    }
    assert all(item.request_id == "stage-trace-request" for item in timings)
    assert all(item.latency_ms >= 0 for item in timings)
    assert all(item.status in {"ok", "error"} for item in timings)
    serialized = json.dumps(response.trace.to_dict(), ensure_ascii=False)
    assert "什么是高血压？" not in serialized
    assert "一般健康信息。" not in serialized


def test_measured_model_client_forwards_repetition_penalty():
    raw = MockModelClient(ModelReply(content="ok"))
    wrapped = MeasuredModelClient(raw)
    assert wrapped.chat([], repetition_penalty=1.1).content == "ok"
    assert raw.requests[0].repetition_penalty == 1.1


def test_retriever_records_stage_and_preserves_exception_behavior():
    collector = StageTraceCollector("retrieval-request")
    wrapped = MeasuredRetriever(_StubRetriever())

    with stage_trace_scope(collector):
        assert wrapped.retrieve("private query") == []

    timing, = collector.snapshot()
    assert timing.stage == "Retrieval"
    assert timing.request_id == "retrieval-request"
    assert timing.status == "ok"


def test_parallel_context_propagation_records_child_stage_without_changing_result():
    collector = StageTraceCollector("parallel-request")
    with ThreadPoolExecutor(max_workers=1) as executor:
        with stage_trace_scope(collector):
            future = submit_with_trace_context(executor, _record_stage, "LLM")
            assert future.result(timeout=2) == "finished"

    timing, = collector.snapshot()
    assert timing.stage == "LLM"
    assert timing.request_id == "parallel-request"
    assert timing.status == "ok"


def test_failed_stage_is_recorded_and_original_exception_is_raised():
    collector = StageTraceCollector("failure-request")

    with stage_trace_scope(collector):
        with pytest.raises(RuntimeError, match="private exception sentinel"):
            with measure_stage("LLM"):
                raise RuntimeError("private exception sentinel")

    timing, = collector.snapshot()
    assert timing.stage == "LLM"
    assert timing.status == "error"
    assert "private exception sentinel" not in json.dumps(timing.__dict__)
