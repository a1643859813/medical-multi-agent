"""Hard-coded harness limits and safe defaults (Stage E).

The defaults below are used when:

* no YAML file is present (config_source = "default");
* a YAML file is present but invalid (config_source = "default" with
  a non-None ``config_error_code``).

The HARDCODED LIMITS are the authority. YAML can only TIGHTEN them;
the validator rejects any YAML value that exceeds the hard-coded cap.
"""

from __future__ import annotations

from typing import Mapping

from .contracts import (
    AgentHarnessConfig,
    HarnessConfig,
    OutputHarnessConfig,
    ReactHarnessConfig,
    SupervisorHarnessConfig,
    ToolHarnessConfig,
    MemoryHarnessConfig,
)


# --- Hard-coded upper bounds (YAML may only TIGHTEN these) ---

HARD_MAX_AGENTS = 3
HARD_MAX_MODEL_CALLS = 5
HARD_MAX_TOOL_CALLS = 2
HARD_MAX_ANSWER_CHARS = 4000
HARD_MIN_ANSWER_CHARS = 100

# Hard-coded authority for which routes/tools/agents are even
# admissible. YAML must be a SUBSET of these.

HARD_ALLOWED_AGENT_ROUTES: Mapping[str, frozenset[str]] = {
    "symptom_risk": frozenset({"symptom_collection", "risk_triage"}),
    "medical_research": frozenset({"clinical_guideline", "icd10_lookup"}),
    "health_consultation": frozenset({
        "medical_qa", "medication_info", "lifestyle_advice",
    }),
}

HARD_ALLOWED_AGENT_TOOLS: Mapping[str, frozenset[str]] = {
    "symptom_risk": frozenset(),
    "medical_research": frozenset({
        "retrieve_general_evidence", "lookup_icd10_candidates",
    }),
    "health_consultation": frozenset({"retrieve_general_evidence"}),
}

HARD_ALLOWED_REACT_ROUTES: frozenset[str] = frozenset({"medical_qa"})

HARD_TOOL_NAMES: frozenset[str] = frozenset({
    "retrieve_general_evidence",
    "lookup_icd10_candidates",
})
HARD_ALLOWED_TOOL_ROUTES: Mapping[str, frozenset[str]] = {
    "retrieve_general_evidence": frozenset({"medical_qa"}),
    "lookup_icd10_candidates": frozenset({"medical_qa"}),
}

HARD_EXECUTION_MODES: frozenset[str] = frozenset({"serial", "parallel"})

# --- Forbidden YAML field names (any presence → config rejected) ---

FORBIDDEN_FIELDS: frozenset[str] = frozenset({
    # Safety bypass attempts.
    "disable_safety", "emergency_enabled", "self_harm_enabled",
    # Medical boundary loosening.
    "diagnosis_allowed", "prescription_allowed",
    "risk_downplay_allowed",
    # Arbitrary capability grants.
    "allow_url", "url", "path", "file_path",
    "shell", "python", "exec", "command",
    # Dynamic code execution paths.
    "module", "import", "dynamic_import",
})


# --- Safe defaults used when the YAML is missing or invalid. ---

DEFAULT_SUPERVISOR = SupervisorHarnessConfig(
    enabled=True,
    execution_mode="serial",
    max_agents=3,
    max_model_calls=5,
    total_deadline_seconds=30.0,
)

DEFAULT_AGENTS: Mapping[str, AgentHarnessConfig] = {
    "symptom_risk": AgentHarnessConfig(
        enabled=True,
        allowed_routes=("symptom_collection", "risk_triage"),
        allowed_tools=(),
        max_model_calls=1,
        timeout_seconds=8.0,
    ),
    "medical_research": AgentHarnessConfig(
        enabled=True,
        allowed_routes=("clinical_guideline", "icd10_lookup"),
        allowed_tools=("retrieve_general_evidence", "lookup_icd10_candidates"),
        max_model_calls=1,
        timeout_seconds=12.0,
    ),
    "health_consultation": AgentHarnessConfig(
        enabled=True,
        allowed_routes=("medical_qa", "medication_info", "lifestyle_advice"),
        allowed_tools=("retrieve_general_evidence",),
        max_model_calls=1,
        timeout_seconds=12.0,
    ),
}

DEFAULT_TOOLS = ToolHarnessConfig(
    enabled=True,
    allowed_routes={
        "retrieve_general_evidence": ("medical_qa",),
        "lookup_icd10_candidates": ("medical_qa",),
    },
    max_calls=2,
    timeout_seconds=5.0,
)

DEFAULT_REACT = ReactHarnessConfig(
    # Keep controlled ReAct available, but do not enable it by default.
    # The current GLM-4/vLLM endpoint rejects native OpenAI tools requests;
    # deterministic RAG is the safe path until compatibility is verified.
    enabled_routes=(),
    max_tool_calls=2,
    total_timeout_seconds=12.0,
    allow_in_multi_agent=False,
)

DEFAULT_OUTPUT = OutputHarnessConfig(
    citation_required_for_evidence_claim=True,
    evidence_insufficient_notice="当前未获得充分的可追溯证据支持相关内容。",
    partial_failure_notice="部分专业信息未能获得。",
    max_answer_chars=4000,
)


def build_default_harness_config(
    config_source: str = "default",
    config_error_code: str | None = None,
) -> HarnessConfig:
    """Build a safe-default ``HarnessConfig`` for the fail-closed path."""
    return HarnessConfig(
        schema_version=1,
        supervisor=DEFAULT_SUPERVISOR,
        agents=dict(DEFAULT_AGENTS),
        tools=DEFAULT_TOOLS,
        react=DEFAULT_REACT,
        output=DEFAULT_OUTPUT,
        config_source=config_source,
        config_error_code=config_error_code,
    )


DEFAULT_MEMORY = MemoryHarnessConfig()
_orig_build_default = build_default_harness_config
def build_default_harness_config(config_source="default", config_error_code=None):
    base = _orig_build_default(config_source, config_error_code)
    return HarnessConfig(schema_version=base.schema_version, supervisor=base.supervisor, agents=base.agents, tools=base.tools, react=base.react, output=base.output, memory=DEFAULT_MEMORY, config_source=base.config_source, config_error_code=base.config_error_code)

DEFAULT_HARNESS_CONFIG: HarnessConfig = build_default_harness_config(
    config_source="default",
    config_error_code=None,
)
