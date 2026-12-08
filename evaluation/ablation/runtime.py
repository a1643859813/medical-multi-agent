"""Assemble one ablation configuration without changing Agent business logic."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from agent.harness import HarnessFactory
from agent.harness.loader import load_harness_config
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import RouteType
from agent.session_store import InMemorySessionStore
from evaluation.model_factory import CountingModelClient

from .contracts import AblationConfiguration


@dataclass
class BuiltAblationRuntime:
    configuration: AblationConfiguration
    agent: MedicalAgentOrchestrator
    model_client: CountingModelClient
    retriever: Any
    runtime: Any


class AblationRuntimeFactory:
    def __init__(
        self,
        model_client_factory: Callable[[str], Any],
        *,
        retriever: Any = None,
        project_root: str | Path = ".",
    ) -> None:
        self.model_client_factory = model_client_factory
        self.retriever = retriever
        self.project_root = Path(project_root)

    def build(self, configuration: AblationConfiguration) -> BuiltAblationRuntime:
        raw_client = self.model_client_factory(configuration.model_name)
        client = raw_client if isinstance(raw_client, CountingModelClient) else CountingModelClient(raw_client)
        config, _, _ = load_harness_config(self.project_root)
        config = replace(
            config,
            supervisor=replace(config.supervisor, enabled=configuration.multi_agent_enabled),
            react=replace(config.react, enabled_routes=(), allow_in_multi_agent=False),
            memory=replace(config.memory, enabled=False),
        )
        selected_retriever = self.retriever if configuration.rag_enabled else None
        runtime = HarnessFactory(client, retriever=selected_retriever).build(config)
        for route in (
            RouteType.MEDICAL_QA,
            RouteType.CLINICAL_GUIDELINE,
            RouteType.LIFESTYLE_ADVICE,
            RouteType.MEDICATION_INFO,
        ):
            try:
                skill = runtime.skill_registry.get(route)
            except Exception:
                continue
            if hasattr(skill, "rag_top_k"):
                skill.rag_top_k = 1
        agent = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=20),
            skill_registry=runtime.skill_registry,
            output_guard=runtime.output_guard,
            supervisor=runtime.supervisor,
            supervisor_legacy_medical_qa_skill=runtime.legacy_medical_qa_skill,
            supervisor_execution_mode=runtime.execution_mode,
            supervisor_model_client=client,
            supervisor_retriever=selected_retriever,
            memory_service=None,
        )
        return BuiltAblationRuntime(configuration, agent, client, selected_retriever, runtime)
