"""Declarative Agent Harness (Stage E).

The harness is a thin YAML-driven configuration layer that ASSEMBLES
the existing Stage A-J / Stage C / Stage D components. It does not
reimplement any business logic.

* ``contracts`` — frozen dataclasses that mirror the YAML schema.
* ``defaults`` — safe fallbacks used when no YAML is present, or
  when the YAML is invalid (fail-closed).
* ``loader`` — strict SafeLoader with duplicate-key detection and
  no Python object construction.
* ``validator`` — schema, type, enum, range, permission checks. YAML
  may only TIGHTEN permissions; the hard-coded code limits are the
  authority.
* ``factory`` — pure assembly: turns a validated ``HarnessConfig`` into
  a ``HarnessRuntime`` containing a SkillRegistry, a ToolRegistry,
  an optional Supervisor, and an ExecutionMode.

Permanent safety rules (Safety, OutputGuard, OutputGuard diagnosis /
prescription blocks, etc.) are NOT configurable from YAML. The
validator rejects any forbidden field name outright.
"""

from .contracts import (
    AgentHarnessConfig,
    HarnessConfig,
    HarnessPolicy,
    HarnessRuntime,
    MemoryHarnessConfig,
    OutputHarnessConfig,
    ReactHarnessConfig,
    SupervisorHarnessConfig,
    ToolHarnessConfig,
)
from .defaults import (
    DEFAULT_AGENTS,
    DEFAULT_HARNESS_CONFIG,
    DEFAULT_OUTPUT,
    DEFAULT_REACT,
    DEFAULT_SUPERVISOR,
    DEFAULT_TOOLS,
    FORBIDDEN_FIELDS,
    HARD_ALLOWED_AGENT_TOOLS,
    HARD_ALLOWED_AGENT_ROUTES,
    HARD_ALLOWED_REACT_ROUTES,
    HARD_EXECUTION_MODES,
    HARD_MAX_AGENTS,
    HARD_MAX_ANSWER_CHARS,
    HARD_MAX_MODEL_CALLS,
    HARD_MAX_TOOL_CALLS,
    HARD_MIN_ANSWER_CHARS,
    HARD_TOOL_NAMES,
)
from .factory import HarnessFactory
from .loader import HarnessConfigError, load_harness_config
from .validator import HarnessValidationError, validate_harness_config

__all__ = [
    "AgentHarnessConfig",
    "DEFAULT_AGENTS",
    "DEFAULT_HARNESS_CONFIG",
    "DEFAULT_OUTPUT",
    "DEFAULT_REACT",
    "DEFAULT_SUPERVISOR",
    "DEFAULT_TOOLS",
    "FORBIDDEN_FIELDS",
    "HARD_ALLOWED_AGENT_TOOLS",
    "HARD_ALLOWED_AGENT_ROUTES",
    "HARD_ALLOWED_REACT_ROUTES",
    "HARD_EXECUTION_MODES",
    "HARD_MAX_AGENTS",
    "HARD_MAX_ANSWER_CHARS",
    "HARD_MAX_MODEL_CALLS",
    "HARD_MAX_TOOL_CALLS",
    "HARD_MIN_ANSWER_CHARS",
    "HARD_TOOL_NAMES",
    "HarnessConfig",
    "HarnessConfigError",
    "HarnessPolicy",
    "HarnessFactory",
    "HarnessRuntime",
    "MemoryHarnessConfig",
    "HarnessValidationError",
    "OutputHarnessConfig",
    "ReactHarnessConfig",
    "SupervisorHarnessConfig",
    "ToolHarnessConfig",
    "load_harness_config",
    "validate_harness_config",
]
