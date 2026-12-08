"""Harness frozen-dataclass contracts (Stage E).

Pure data. Zero I/O, zero model call. All instances are frozen so
the validator can rely on structural sharing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class SupervisorHarnessConfig:
    enabled: bool
    execution_mode: str
    max_agents: int
    max_model_calls: int
    total_deadline_seconds: float


@dataclass(frozen=True)
class AgentHarnessConfig:
    enabled: bool
    allowed_routes: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    max_model_calls: int
    timeout_seconds: float


@dataclass(frozen=True)
class ToolHarnessConfig:
    enabled: bool
    max_calls: int
    timeout_seconds: float
    allowed_routes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ReactHarnessConfig:
    enabled_routes: tuple[str, ...]
    max_tool_calls: int
    total_timeout_seconds: float
    allow_in_multi_agent: bool


@dataclass(frozen=True)
class OutputHarnessConfig:
    citation_required_for_evidence_claim: bool
    evidence_insufficient_notice: str
    partial_failure_notice: str
    max_answer_chars: int


@dataclass(frozen=True)
class MemoryHarnessConfig:
    enabled: bool = False
    storage_backend: str = "sqlite"
    db_path: str = "./data/memory/long_term_memory.db"
    write_requires_explicit_opt_in: bool = True
    max_retrieved_memories: int = 5
    max_context_chars: int = 1200
    default_health_ttl_days: int = 365
    default_episode_ttl_days: int = 180
    enable_profile: bool = True
    enable_health_context: bool = True
    enable_goals: bool = True
    enable_episodic: bool = True
    enable_consolidation: bool = False

@dataclass(frozen=True)
class HarnessConfig:
    schema_version: int
    supervisor: SupervisorHarnessConfig
    agents: Mapping[str, AgentHarnessConfig]
    tools: ToolHarnessConfig
    react: ReactHarnessConfig
    output: OutputHarnessConfig
    memory: MemoryHarnessConfig = MemoryHarnessConfig()
    config_source: str = "default"
    config_error_code: str | None = None


@dataclass(frozen=True)
class HarnessPolicy:
    """Runtime permission view derived from validated configuration."""

    agents: Mapping[str, AgentHarnessConfig]
    react_routes: frozenset[str]
    tool_routes: Mapping[str, tuple[str, ...]]

    def agent_enabled(self, agent: str) -> bool:
        item = self.agents.get(agent)
        return item is not None and item.enabled

    def route_allowed(self, agent: str, route: str) -> bool:
        item = self.agents.get(agent)
        return bool(item and item.enabled and route in item.allowed_routes)

    def tool_allowed(self, agent: str, tool: str) -> bool:
        item = self.agents.get(agent)
        return bool(item and item.enabled and tool in item.allowed_tools)

    def react_allowed(self, route: str) -> bool:
        return route in self.react_routes


@dataclass
class HarnessRuntime:
    config: HarnessConfig
    policy: HarnessPolicy
    skill_registry: Any
    tool_registry: Any
    supervisor: Any
    execution_mode: str
    config_source: str = "default"
    config_error_code: str | None = None
    legacy_medical_qa_skill: Any = None
    supervisor_budget: Any = None
    tool_loop_limits: Any = None
    output_guard: Any = None
    memory_service: Any = None
