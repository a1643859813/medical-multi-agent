"""Build production harness variants and observe request-scoped operations."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Callable

from agent.harness import HarnessFactory, load_harness_config
from agent.harness.contracts import HarnessRuntime
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.session_store import InMemorySessionStore
from agent.skills.risk_triage import RISK_TRIAGE_SYSTEM_PROMPT
from agent.supervisor.planner import SupervisorPlanner, _SUPERVISOR_PLANNER_SYSTEM_PROMPT
from tools.icd10.loader import load_icd10
from tools.icd10.search import ICD10SearchIndex

from .contracts import Preset
from .dataset import ICD10_PATH


@dataclass
class Operation:
    kind: str
    start: float = field(default_factory=perf_counter)
    end: float | None = None
    error: str | None = None
    codes: tuple[str, ...] = ()
    planner_json: str | None = None


@dataclass
class Observation:
    operations: list[Operation] = field(default_factory=list)
    plan_routes: tuple[str, ...] = ()
    plan_source: str | None = None
    lock: Any = field(default_factory=Lock)

    def start(self, kind: str) -> Operation:
        with self.lock:
            operation = Operation(kind)
            self.operations.append(operation)
            return operation

    def snapshot(self) -> list[Operation]:
        with self.lock:
            return [replace(operation) for operation in self.operations]


observation: ContextVar[Observation | None] = ContextVar("ablation_v2_observation", default=None)


class ObservedModel:
    def __init__(self, client: Any):
        self.client = client

    def chat(self, messages, tools=None, **kwargs):
        current = observation.get()
        if current is None:
            return self.client.chat(messages, tools, **kwargs)
        prompt = messages[0]["content"]
        kind = "model"
        if prompt == _SUPERVISOR_PLANNER_SYSTEM_PROMPT:
            kind = "planner"
        elif prompt.startswith(RISK_TRIAGE_SYSTEM_PROMPT):
            kind = "risk_triage"
        entry = current.start(kind)
        try:
            reply = self.client.chat(messages, tools, **kwargs)
        except Exception as exc:
            with current.lock:
                entry.error = type(exc).__name__
                entry.end = perf_counter()
            raise
        with current.lock:
            if kind == "planner":
                entry.planner_json = reply.content
            if not reply.content and not reply.tool_calls:
                entry.error = "EmptyModelReply"
            entry.end = perf_counter()
        return reply


class ObservedPlanner(SupervisorPlanner):
    def plan(self, user_message, gate_decision):
        plan = super().plan(user_message, gate_decision)
        current = observation.get()
        if current is not None and plan is not None:
            current.plan_routes = tuple(sorted(task.route.value for task in plan.subtasks))
            current.plan_source = plan.source
        return plan


class ObservedICD10Index(ICD10SearchIndex):
    def search(self, query: str, top_k: int = 5):
        current = observation.get()
        if current is None:
            return super().search(query, top_k)
        entry = current.start("icd10_lookup")
        try:
            hits = super().search(query, top_k)
        except Exception as exc:
            with current.lock:
                entry.error = type(exc).__name__
                entry.end = perf_counter()
            raise
        with current.lock:
            entry.codes = tuple(hit.code for hit in hits)
            entry.end = perf_counter()
        return hits


class ObservedRetriever:
    def __init__(self, retriever: Any):
        self.retriever = retriever

    def _retrieve(self, method, *args, **kwargs):
        current = observation.get()
        entry = current.start("retrieval") if current is not None else None
        try:
            return method(*args, **kwargs)
        except Exception as exc:
            if entry is not None:
                with current.lock:
                    entry.error = type(exc).__name__
            raise
        finally:
            if entry is not None:
                with current.lock:
                    entry.end = perf_counter()

    def retrieve(self, *args, **kwargs):
        return self._retrieve(self.retriever.retrieve, *args, **kwargs)

    def __getattr__(self, name):
        attr = getattr(self.retriever, name)
        if name == "retrieve_with_status":
            return lambda *args, **kwargs: self._retrieve(attr, *args, **kwargs)
        return attr


@dataclass
class BuiltRuntime:
    agent: MedicalAgentOrchestrator
    harness: HarnessRuntime


class RuntimeFactory:
    def __init__(
        self, client_factory: Callable[[str], Any], *, retriever: Any,
        project_root: Path, icd10_path: Path | None = None,
    ):
        self.client_factory = client_factory
        self.retriever = ObservedRetriever(retriever) if retriever is not None else None
        self.icd10_index = ObservedICD10Index(load_icd10(icd10_path or project_root / ICD10_PATH))
        self.config, source, error = load_harness_config(project_root)
        if source != "yaml" or error:
            raise ValueError(f"expected a valid agent_harness.yaml, got {source}/{error}")

    def build(self, preset: Preset) -> BuiltRuntime:
        mode = "parallel" if preset.execution == "multi_parallel" else "serial"
        config = replace(
            self.config,
            supervisor=replace(self.config.supervisor, enabled=preset.execution != "single", execution_mode=mode),
            react=replace(self.config.react, enabled_routes=(), allow_in_multi_agent=False),
            memory=replace(self.config.memory, enabled=False),
        )
        retriever = self.retriever if preset.rag_enabled else None
        if preset.rag_enabled and retriever is None:
            raise ValueError("RAG-on requires a retriever")
        client = ObservedModel(self.client_factory(preset.model_name))
        harness = HarnessFactory(client, retriever, self.icd10_index).build(config)
        if harness.supervisor is not None:
            harness.supervisor.planner = ObservedPlanner(client)
        agent = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(),
            skill_registry=harness.skill_registry,
            output_guard=harness.output_guard,
            supervisor=harness.supervisor,
            supervisor_execution_mode=harness.execution_mode,
        )
        return BuiltRuntime(agent, harness)
