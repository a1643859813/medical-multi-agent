"""Exercise the real medical harness with offline model and retrieval fixtures.

Run from the repository root with `python -B demo/run_multi_agent_demo.py`.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Lock, get_ident
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.harness import HarnessFactory, load_harness_config  # noqa: E402
from agent.harness.contracts import HarnessRuntime  # noqa: E402
from agent.model_client import ModelClient, ModelReply, ToolCall  # noqa: E402
from agent.orchestrator import MedicalAgentOrchestrator  # noqa: E402
from agent.rag_context import RetrieverProtocol  # noqa: E402
from agent.router import RuleBasedMedicalRouter  # noqa: E402
from agent.safety import MedicalSafetyChecker  # noqa: E402
from agent.schemas import RouteType  # noqa: E402
from agent.session_store import InMemorySessionStore  # noqa: E402
from agent.skills.lifestyle_advice import LIFESTYLE_SYSTEM_PROMPT  # noqa: E402
from agent.skills.medical_qa import MEDICAL_QA_SYSTEM_PROMPT  # noqa: E402
from agent.skills.risk_triage import RISK_TRIAGE_SYSTEM_PROMPT  # noqa: E402
from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill  # noqa: E402
from agent.supervisor.contracts import AgentName, ExecutionMode, FocusCode  # noqa: E402
from rag.schemas import DocumentChunk, SearchHit  # noqa: E402
from tools.icd10.loader import load_icd10  # noqa: E402
from tools.icd10.schemas import ICD10Candidate, ICD10Entry  # noqa: E402
from tools.icd10.search import ICD10SearchIndex  # noqa: E402

QA_QUESTION = "什么是高血压"
QA_ANSWER = "高血压指血压持续高于正常范围。"
TRIAGE_ANSWER = "请补充近期血压读数，并联系医生评估。"
LIFESTYLE_ANSWER = "高血压人群日常饮食宜减少钠盐摄入。"
EVIDENCE_TITLE = "血压与日常饮食（离线示例资料）"
EVIDENCE_TEXT = QA_ANSWER + LIFESTYLE_ANSWER
TOOL_NAME = "retrieve_general_evidence"
PLAN_ROUTES = (
    (AgentName.SYMPTOM_RISK, RouteType.RISK_TRIAGE, FocusCode.RISK_TRIAGE, False),
    (AgentName.MEDICAL_RESEARCH, RouteType.ICD10_LOOKUP, FocusCode.CANDIDATE_QUERY, False),
    (AgentName.HEALTH_CONSULTATION, RouteType.LIFESTYLE_ADVICE, FocusCode.LIFESTYLE_CONTEXT, True),
)


class OfflineRetriever(RetrieverProtocol):
    vector_store: object = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        score = 0.95
        if "高血压" not in query or top_k < 1:
            return []
        if score_threshold is not None and score < score_threshold:
            return []
        chunk = DocumentChunk(
            chunk_id="offline-blood-pressure-0",
            doc_id="offline-blood-pressure",
            text=EVIDENCE_TEXT,
            title=EVIDENCE_TITLE,
            section_path=["日常饮食"],
            chunk_index=0,
            char_start=0,
            char_end=len(EVIDENCE_TEXT),
            metadata={"source_type": "health_education"},
        )
        return [SearchHit(chunk=chunk, score=score, rank=1)]


class ObservedICD10Index(ICD10SearchIndex):
    """Use the real index and rendezvous with lifestyle generation on the multi path."""

    def __init__(self, entries: list[ICD10Entry], workers: Barrier) -> None:
        super().__init__(entries)
        self.workers = workers

    def search(self, query: str, top_k: int = 5) -> list[ICD10Candidate]:
        self.workers.wait()
        return super().search(query, top_k)


class OfflineModelClient(ModelClient):
    def __init__(self, workers: Barrier) -> None:
        self.workers = workers
        self._lock = Lock()
        self._calls: list[tuple[str, int]] = []

    def calls(self) -> list[tuple[str, int]]:
        with self._lock:
            return self._calls.copy()

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        repetition_penalty: float | None = None,
    ) -> ModelReply:
        prompt = messages[0]["content"]
        tool_results = [message for message in messages if message["role"] == "tool"]
        if tool_results:
            (result,) = tool_results
            payload = json.loads(result["content"])
            assert result["name"] == TOOL_NAME and payload["status"] == "success", payload
            assert payload["data"]["chunks"][0]["text"] == EVIDENCE_TEXT
            kind, reply = "tool_result", ModelReply(content=QA_ANSWER)
        elif tools:
            assert TOOL_NAME in {tool["function"]["name"] for tool in tools}
            kind = "tool_request"
            reply = ModelReply(tool_calls=[ToolCall("demo-call", TOOL_NAME, {"query": "高血压"})])
        elif "任务规划器" in prompt:
            kind = "planner"
            reply = ModelReply(content=json.dumps({
                "mode": "multi",
                "primary_route": RouteType.RISK_TRIAGE.value,
                "subtasks": [
                    {
                        "task_id": f"t{number}",
                        "agent": agent.value,
                        "route": route.value,
                        "focus_code": focus.value,
                        "evidence_required": evidence_required,
                    }
                    for number, (agent, route, focus, evidence_required) in enumerate(PLAN_ROUTES, 1)
                ],
            }))
        elif prompt.startswith(RISK_TRIAGE_SYSTEM_PROMPT):
            kind, reply = "risk_triage", ModelReply(content=TRIAGE_ANSWER)
        elif prompt.startswith(LIFESTYLE_SYSTEM_PROMPT):
            self.workers.wait()
            assert LIFESTYLE_ANSWER in prompt
            kind, reply = "lifestyle_advice", ModelReply(content=LIFESTYLE_ANSWER)
        elif prompt.startswith(MEDICAL_QA_SYSTEM_PROMPT):
            kind, reply = "medical_qa", ModelReply(content=QA_ANSWER)
        else:
            raise ValueError("Unexpected prompt in offline model fixture")
        with self._lock:
            self._calls.append((kind, get_ident()))
        return reply


def build_orchestrator(runtime: HarnessRuntime) -> MedicalAgentOrchestrator:
    return MedicalAgentOrchestrator(
        router=RuleBasedMedicalRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(),
        skill_registry=runtime.skill_registry,
        output_guard=runtime.output_guard,
        supervisor=runtime.supervisor,
        supervisor_execution_mode=runtime.execution_mode,
    )


def main() -> None:
    cfg, source, error = load_harness_config(PROJECT_ROOT)
    assert source == "yaml" and error is None, (source, error)
    assert cfg.supervisor.enabled and cfg.supervisor.execution_mode == "parallel"
    assert not cfg.react.enabled_routes
    entries = load_icd10(PROJECT_ROOT / "data/icd10/icd10_cn_subset.csv")
    # Risk triage finishes first. The two remaining groups must overlap to
    # reach this barrier, which fails with a bounded wait on serial execution.
    workers = Barrier(2, timeout=5)
    model = OfflineModelClient(workers)
    factory = HarnessFactory(model, OfflineRetriever(), ObservedICD10Index(entries, workers))
    runtime = factory.build(cfg)
    orchestrator = build_orchestrator(runtime)

    alert = orchestrator.handle("demo", "safety", "胸口剧痛，喘不上气")
    assert alert.trace.safety_alert_triggered and alert.skill_name == "safety_precheck"
    assert not alert.trace.supervisor_events and "router_completed" not in alert.trace.events
    assert not model.calls()
    print("[1] Safety precheck | safety_precheck | supervisor=bypassed | model_calls=0")

    # These small fixtures use the skills' path for an unavailable tokenizer.
    with patch("agent.skills.medical_qa.get_budget", return_value=None):
        single = orchestrator.handle("demo", "single", QA_QUESTION)
    assert single.route is RouteType.MEDICAL_QA and single.skill_name == "medical_qa"
    assert [(event.mode, event.status) for event in single.trace.supervisor_events] == [
        ("single", "skipped"),
    ]
    assert model.calls() == [("medical_qa", get_ident())]
    print("[2] ComplexityGate fast path | route=medical_qa | supervisor=skipped | model_calls=1")

    private_marker = "offline-private-73d5"
    query = f"高血压需要去医院吗？请查 ICD-10 编码 I10，并说明饮食注意事项。{private_marker}"
    with patch("agent.skills.evidence_rag.get_budget", return_value=None):
        multi = orchestrator.handle("demo", "parallel", query)
    assert runtime.supervisor.execution_mode is ExecutionMode.PARALLEL
    assert multi.skill_name == "supervisor", multi.trace.to_dict()
    assert any(event.mode == "multi" and event.status == "aggregated"
               for event in multi.trace.supervisor_events), multi.trace.to_dict()
    calls = model.calls()[1:]
    assert [kind for kind, _ in calls] == ["planner", "risk_triage", "lifestyle_advice"], calls
    assert all(thread != get_ident() for _, thread in calls[1:]), calls
    assert TRIAGE_ANSWER in multi.answer and "I10｜" in multi.answer, multi.answer
    assert LIFESTYLE_ANSWER in multi.answer, multi.answer
    assert "参考资料：" in multi.answer and EVIDENCE_TITLE in multi.answer, multi.answer
    events = set(multi.trace.events)
    assert "output_guard_completed" in events, events
    assert not events.intersection({"output_guard_modified", "output_guard_blocked", "output_guard_failed"}), events
    trace_json = json.dumps(multi.trace.to_dict(), ensure_ascii=False)
    assert query not in trace_json and private_marker not in trace_json
    print("[3] Bounded-Parallel Supervisor | execution_mode=parallel | skill_name=supervisor")
    print("    symptom_risk:risk_triage | medical_research:icd10_lookup | health_consultation:lifestyle_advice")
    print("    worker_overlap=verified | ICD-10 hit=I10 | citations=present | OutputGuard=pass | trace_user_text=absent")

    react_cfg = replace(cfg, react=replace(cfg.react, enabled_routes=("medical_qa",)))
    react_runtime = factory.build(react_cfg)
    skill = react_runtime.skill_registry.get(RouteType.MEDICAL_QA)
    assert isinstance(skill, ToolAssistedMedicalQASkill)
    limit = skill.executor.limits.max_tool_calls
    assert limit == 2
    before_react = len(model.calls())
    react = build_orchestrator(react_runtime).handle("demo", "react", QA_QUESTION)
    assert react.route is RouteType.MEDICAL_QA and react.skill_name == skill.name
    react_calls = [kind for kind, _ in model.calls()[before_react:]]
    assert react_calls == ["tool_request", "tool_result"], react_calls
    tool_calls = react_calls.count("tool_result")
    assert 0 < tool_calls <= limit
    assert QA_ANSWER in react.answer, react.answer
    assert "参考资料：" in react.answer and EVIDENCE_TITLE in react.answer, react.answer
    print(f"[4] Controlled ReAct | ToolAssistedMedicalQASkill | tool={TOOL_NAME} | tool_calls={tool_calls} | max_tool_calls={limit}")


if __name__ == "__main__":
    main()
