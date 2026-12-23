"""HarnessFactory — assemble a HarnessRuntime from a HarnessConfig (Stage E).

The factory is pure assembly. It does NOT reimplement any supervisor,
planner, skill, tool, or rule. It uses the existing factories:

* :func:`agent.skills.factory.build_skill_registry` for the Skills.
* :class:`agent.tooling.registry.ToolRegistry` for the controlled
  tools.
* :class:`agent.supervisor.contracts.SupervisorBudget` /
  :class:`agent.supervisor.contracts.ToolLoopLimits` for budgets.
* :class:`agent.supervisor.executor.Supervisor` for the multi-Agent
  chain (with the explicit ``execution_mode`` setting).
* :class:`agent.supervisor.contracts.ExecutionMode` for serial vs
  parallel.

The factory also produces a fresh ``MedicalQASkill`` ("legacy") so
the parallel path cannot accidentally pick up the two-round ReAct
``ToolAssistedMedicalQASkill`` from the registry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from project_paths import PROJECT_ROOT
from ..schemas import RouteType
from ..skills.factory import build_skill_registry
from ..skills.medical_qa import MedicalQASkill
from ..tooling.executor import ControlledToolExecutor
from ..tooling.icd10_tools import LookupICD10CandidatesTool
from ..tooling.rag_tools import RetrieveGeneralEvidenceTool
from ..tooling.registry import ToolRegistry
from ..output_guard import MedicalOutputGuard
from ..supervisor.aggregator import Aggregator
from ..memory.service import MemoryService
from .contracts import (
    AgentHarnessConfig,
    HarnessConfig,
    HarnessPolicy,
    HarnessRuntime,
    ToolHarnessConfig,
    ReactHarnessConfig,
)


# Map YAML route strings to RouteType enum values. YAML must use
# these exact strings; the validator already enforces the whitelist.
_ROUTE_VALUE_TO_TYPE: Mapping[str, RouteType] = {
    "symptom_collection": RouteType.SYMPTOM_COLLECTION,
    "risk_triage": RouteType.RISK_TRIAGE,
    "clinical_guideline": RouteType.CLINICAL_GUIDELINE,
    "icd10_lookup": RouteType.ICD10_LOOKUP,
    "medical_qa": RouteType.MEDICAL_QA,
    "medication_info": RouteType.MEDICATION_INFO,
    "lifestyle_advice": RouteType.LIFESTYLE_ADVICE,
}

# Map YAML tool name strings to the live Tool classes. The tool
# class is instantiated by ``_build_tool_registry`` below.
_TOOL_REGISTRY: Mapping[str, type] = {
    "retrieve_general_evidence": RetrieveGeneralEvidenceTool,
    "lookup_icd10_candidates": LookupICD10CandidatesTool,
}


def _build_tool_registry(
    react: ReactHarnessConfig,
    tools: ToolHarnessConfig,
    config: "HarnessConfig",
    retriever: Any,
    icd10_index: Any,
) -> ToolRegistry:
    """Build a ToolRegistry from the union of all agent ``allowed_tools``
    in the harness config.

    The ReAct loop only ever runs for routes in
    ``react.enabled_routes``; the actual tool names are listed per
    Agent in ``agents[*].allowed_tools``. The tool registry is the
    set of tool names that ANY agent is allowed to use.
    """
    registry = ToolRegistry()
    if not tools.enabled:
        return registry
    names: set[str] = set()
    for agent_cfg in config.agents.values():
        if not agent_cfg.enabled:
            continue
        for tool_name in agent_cfg.allowed_tools:
            if tool_name in config.tools.allowed_routes:
                names.add(tool_name)
    for name in names:
        if name not in _TOOL_REGISTRY:
            continue
        configured_routes = set(config.tools.allowed_routes.get(name, ()))
        enabled_routes = configured_routes & set(react.enabled_routes)
        if not enabled_routes:
            continue
        if name == "retrieve_general_evidence":
            tool = _TOOL_REGISTRY[name](retriever, top_k=2)
        elif name == "lookup_icd10_candidates":
            tool = _TOOL_REGISTRY[name](icd10_index, top_k=3)
        else:
            continue
        registry.register(tool)
    return registry


def _build_controlled_tool_executor(
    model_client: Any,
    react: ReactHarnessConfig,
    tool_registry: ToolRegistry,
    tools: ToolHarnessConfig,
    allowed_tool_names: frozenset[str] | None = None,
) -> ControlledToolExecutor:
    """Build a controlled ReAct tool executor with the YAML-declared
    limits. The single-round path always uses this for the medical_qa
    skill when the harness enables the controlled tool loop.
    """
    from ..tooling.contracts import ToolLoopLimits
    limits = ToolLoopLimits(
        max_tool_calls=min(react.max_tool_calls, tools.max_calls),
        per_tool_timeout_seconds=tools.timeout_seconds,
        total_timeout_seconds=react.total_timeout_seconds,
    )
    return ControlledToolExecutor(
        model_client=model_client, registry=tool_registry, limits=limits,
        allowed_tool_names=allowed_tool_names,
    )


def _build_legacy_medical_qa_skill(
    model_client: Any,
    retriever: Any,
) -> MedicalQASkill:
    """Always build a fresh single-round ``MedicalQASkill`` for the
    parallel path. Never reuse a ``ToolAssistedMedicalQASkill``.
    """
    return MedicalQASkill(model_client, retriever=retriever)


class HarnessFactory:
    """Assemble a ``HarnessRuntime`` from a validated ``HarnessConfig``."""

    def __init__(
        self,
        model_client: Any,
        retriever: Any = None,
        icd10_index: Any = None,
    ) -> None:
        self.model_client = model_client
        self.retriever = retriever
        self.icd10_index = icd10_index

    def build(self, config: HarnessConfig) -> HarnessRuntime:
        # Build controlled tools first; ReAct is enabled only when both
        # the YAML route policy and a real tool registry permit it.
        tool_registry = _build_tool_registry(
            config.react, config.tools, config,
            retriever=self.retriever, icd10_index=self.icd10_index,
        )
        tool_executor = None
        if config.tools.enabled and config.react.enabled_routes and tool_registry.tool_names():
            qa_tool_names = frozenset(
                tool for cfg in config.agents.values()
                if cfg.enabled and "medical_qa" in cfg.allowed_routes
                for tool in cfg.allowed_tools
                if tool in config.tools.allowed_routes
            )
            tool_executor = _build_controlled_tool_executor(
                self.model_client, config.react, tool_registry, config.tools,
                allowed_tool_names=qa_tool_names,
            )
        skill_registry = build_skill_registry(
            self.model_client, retriever=self.retriever,
            icd10_index=self.icd10_index, tool_executor=tool_executor,
        )
        permitted_routes = {
            route for agent_cfg in config.agents.values() if agent_cfg.enabled
            for route in agent_cfg.allowed_routes
        }
        filtered_registry = type(skill_registry)()
        for route in skill_registry.registered_routes():
            if route in permitted_routes:
                filtered_registry.register(_ROUTE_VALUE_TO_TYPE[route], skill_registry.get(route))
        skill_registry = filtered_registry
        # Legacy MedicalQASkill — fresh, single-round, never the
        # ToolAssisted path. Used by the parallel supervisor and the
        # simple medical_qa route.
        legacy_qa = _build_legacy_medical_qa_skill(
            self.model_client, self.retriever,
        )
        # SupervisorBudget + ToolLoopLimits — assemble but never use
        # them to bypass any existing rule.
        from ..supervisor.contracts import (
            DEFAULT_SUPERVISOR_BUDGET,
            SupervisorBudget,
        )
        from ..tooling.contracts import ToolLoopLimits
        supervisor_budget = SupervisorBudget(
            max_agents=config.supervisor.max_agents,
            max_model_calls=config.supervisor.max_model_calls,
            total_deadline_seconds=config.supervisor.total_deadline_seconds,
            planner_model_calls=DEFAULT_SUPERVISOR_BUDGET.planner_model_calls,
        )
        tool_loop_limits = ToolLoopLimits(
            max_tool_calls=config.react.max_tool_calls,
            per_tool_timeout_seconds=config.tools.timeout_seconds,
            total_timeout_seconds=config.react.total_timeout_seconds,
        )
        # Supervisor.
        from ..supervisor.contracts import ExecutionMode
        from ..supervisor.executor import Supervisor
        from ..supervisor.complexity_gate import ComplexityGate
        from ..supervisor.planner import SupervisorPlanner
        policy = HarnessPolicy(
            agents=dict(config.agents),
            react_routes=frozenset(config.react.enabled_routes),
            tool_routes=dict(config.tools.allowed_routes),
        )
        aggregator = Aggregator(
            partial_failure_notice=config.output.partial_failure_notice,
            evidence_insufficient_notice=config.output.evidence_insufficient_notice,
        )
        if config.supervisor.enabled:
            execution_mode = ExecutionMode(config.supervisor.execution_mode)
            supervisor = Supervisor(
                ComplexityGate(),
                SupervisorPlanner(self.model_client),
                skill_registry,
                budget=supervisor_budget,
                legacy_medical_qa_skill=legacy_qa,
                execution_mode=execution_mode,
                shared_model_client=self.model_client,
                retriever=self.retriever,
                icd10_index=self.icd10_index,
                policy=policy,
                aggregator=aggregator,
            )
        else:
            supervisor = None
            execution_mode = ExecutionMode.SERIAL
        memory_service = None
        if config.memory.enabled:
            memory_service = MemoryService(
                db_path=config.memory.db_path,
                project_root=PROJECT_ROOT,
                config={
                    "max_retrieved_memories": config.memory.max_retrieved_memories,
                    "max_context_chars": config.memory.max_context_chars,
                    "require_confirmation_on_conflict": True,
                    "write_requires_explicit_opt_in": config.memory.write_requires_explicit_opt_in,
                    "enable_profile": config.memory.enable_profile,
                    "enable_health_context": config.memory.enable_health_context,
                    "enable_goals": config.memory.enable_goals,
                    "enable_episodic": config.memory.enable_episodic,
                    "enable_consolidation": config.memory.enable_consolidation,
                },
            )
        return HarnessRuntime(
            config=config,
            policy=policy,
            skill_registry=skill_registry,
            tool_registry=tool_registry,
            supervisor=supervisor,
            execution_mode=(
                config.supervisor.execution_mode
                if config.supervisor.enabled
                else "serial"
            ),
            config_source=config.config_source,
            config_error_code=config.config_error_code,
            legacy_medical_qa_skill=legacy_qa,
            supervisor_budget=supervisor_budget,
            tool_loop_limits=tool_loop_limits,
            output_guard=MedicalOutputGuard(max_answer_chars=config.output.max_answer_chars),
            memory_service=memory_service,
        )
