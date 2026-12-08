"""Strict validator for the harness YAML payload (Stage E).

The validator enforces:

* ``schema_version == 1`` (otherwise the config is rejected).
* No unknown top-level key.
* No forbidden key anywhere (Safety / OutputGuard bypass attempts).
* Strict bool vs int distinction (``enabled: "true"`` is rejected).
* Enum membership (``execution_mode`` must be one of the hard-coded
  values).
* Numeric ranges (``max_agents`` in ``[1, 3]``, all budgets and
  timeouts strictly positive, ``max_answer_chars`` in a sensible
  range, etc.).
* Cross-bounds: every agent's ``timeout_seconds`` is less than or
  equal to the supervisor's ``total_deadline_seconds``; every agent's
  ``max_model_calls`` does not exceed the supervisor's.
* Permission tightening: YAML's ``allowed_routes`` and ``allowed_tools``
  for each agent must be a subset of the hard-coded authority; the
  ReAct route whitelist must be a subset of ``medical_qa`` (the only
  route whose path can run a controlled ReAct loop); the ReAct
  ``max_tool_calls`` cannot exceed the hard upper bound; the
  ``allow_in_multi_agent`` flag must be ``False`` (multi-agent never
  runs the two-round ReAct path).
* ``citation_required_for_evidence_claim`` must remain ``True`` (a
  weaker setting is a hard medical boundary violation and is
  rejected).
* Notices must be non-empty.
* YAML must NOT introduce new agents that the code doesn't know.

Any failure raises :class:`HarnessValidationError` with a stable
``code`` attribute. The orchestrator treats that as a hard fail-closed
and uses the safe default.
"""

from __future__ import annotations

from collections.abc import Mapping as ABCMapping
from typing import Any, Mapping

from .contracts import (
    AgentHarnessConfig,
    HarnessConfig,
    OutputHarnessConfig,
    ReactHarnessConfig,
    SupervisorHarnessConfig,
    ToolHarnessConfig,
    MemoryHarnessConfig,
)
from .defaults import (
    FORBIDDEN_FIELDS,
    HARD_ALLOWED_AGENT_ROUTES,
    HARD_ALLOWED_AGENT_TOOLS,
    HARD_ALLOWED_REACT_ROUTES,
    HARD_ALLOWED_TOOL_ROUTES,
    HARD_EXECUTION_MODES,
    HARD_MAX_AGENTS,
    HARD_MAX_ANSWER_CHARS,
    HARD_MAX_MODEL_CALLS,
    HARD_MAX_TOOL_CALLS,
    HARD_MIN_ANSWER_CHARS,
    HARD_TOOL_NAMES,
)


def _is_mapping(value: Any) -> bool:
    """Check if value is a mapping (works with dict, MappingProxyType)."""
    if isinstance(value, ABCMapping):
        return True
    return False


class HarnessValidationError(Exception):
    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


_TOP_LEVEL_KEYS: frozenset[str] = frozenset({
    "schema_version", "supervisor", "agents", "tools", "react", "output", "memory",
})
_SUPERVISOR_KEYS: frozenset[str] = frozenset({
    "enabled", "execution_mode", "max_agents", "max_model_calls",
    "total_deadline_seconds",
})
_AGENT_KEYS: frozenset[str] = frozenset({
    "enabled", "allowed_routes", "allowed_tools",
    "max_model_calls", "timeout_seconds",
})
_TOOLS_KEYS: frozenset[str] = frozenset({
    "enabled", "allowed_routes", "max_calls", "timeout_seconds",
})
_REACT_KEYS: frozenset[str] = frozenset({
    "enabled_routes", "max_tool_calls", "total_timeout_seconds",
    "allow_in_multi_agent",
})
_OUTPUT_KEYS: frozenset[str] = frozenset({
    "citation_required_for_evidence_claim",
    "evidence_insufficient_notice", "partial_failure_notice",
    "max_answer_chars",
})


def _scan_for_forbidden(data: Any, path: str) -> None:
    """Walk the payload and raise if any forbidden key appears anywhere."""
    if isinstance(data, dict):
        for key, value in data.items():
            if not isinstance(key, str):
                raise HarnessValidationError(
                    "forbidden_key",
                    f"non-string key in {path}",
                )
            if key in FORBIDDEN_FIELDS:
                raise HarnessValidationError(
                    "forbidden_key",
                    f"forbidden field {key!r} at {path}",
                )
            _scan_for_forbidden(value, f"{path}.{key}")
    elif isinstance(data, list):
        for index, value in enumerate(data):
            _scan_for_forbidden(value, f"{path}[{index}]")


def _require_keys(data: ABCMapping, allowed: frozenset[str], where: str) -> None:
    if not _is_mapping(data):
        raise HarnessValidationError(
            "type_error", f"{where} must be a mapping, got {type(data).__name__}",
        )
    extra = set(data.keys()) - allowed
    if extra:
        sample = sorted(extra)[0]
        raise HarnessValidationError(
            "unknown_key", f"unknown key {sample!r} in {where}",
        )


def _require_strict_bool(value: Any, where: str) -> bool:
    """``enabled``/``allow_in_multi_agent`` must be REAL bools, not
    truthy strings or ``0``/``1``. YAML's ``"true"`` is rejected.
    """
    if isinstance(value, bool):
        return value
    raise HarnessValidationError(
        "bool_required", f"{where} must be a strict bool, got {type(value).__name__}",
    )


def _require_int(value: Any, where: str, *, low: int, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HarnessValidationError(
            "int_required", f"{where} must be an int, got {type(value).__name__}",
        )
    if value < low:
        raise HarnessValidationError(
            "range_error", f"{where} must be >= {low}, got {value}",
        )
    if high is not None and value > high:
        raise HarnessValidationError(
            "range_error", f"{where} must be <= {high}, got {value}",
        )
    return value


def _require_number(value: Any, where: str, *, low: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HarnessValidationError(
            "number_required",
            f"{where} must be a number, got {type(value).__name__}",
        )
    if value <= low:
        raise HarnessValidationError(
            "range_error", f"{where} must be > {low}, got {value}",
        )
    return float(value)


def _require_str(value: Any, where: str, *, allowed: frozenset[str] | None = None) -> str:
    if not isinstance(value, str) or not value:
        raise HarnessValidationError(
            "string_required", f"{where} must be a non-empty string",
        )
    if allowed is not None and value not in allowed:
        raise HarnessValidationError(
            "enum_error", f"{value!r} for {where} not in {sorted(allowed)}",
        )
    return value


def _require_str_list(value: Any, where: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise HarnessValidationError(
            "list_required", f"{where} must be a list, got {type(value).__name__}",
        )
    if not allow_empty and not value:
        raise HarnessValidationError(
            "list_required", f"{where} must be a non-empty list",
        )
    out = []
    for index, item in enumerate(value):
        out.append(_require_str(item, f"{where}[{index}]"))
    return tuple(out)


def validate_harness_config(
    payload: dict,
    *,
    config_source: str = "yaml",
) -> HarnessConfig:
    """Validate a parsed payload and return a :class:`HarnessConfig`.

    Raises :class:`HarnessValidationError` on any failure.
    """

    _scan_for_forbidden(payload, "root")
    _require_keys(payload, _TOP_LEVEL_KEYS, "root")
    schema_version_value = payload.get("schema_version")
    if isinstance(schema_version_value, bool) or not isinstance(schema_version_value, int):
        raise HarnessValidationError("int_required", "schema_version must be an int")
    if schema_version_value != 1:
        raise HarnessValidationError("int_required", "unsupported schema_version")
    schema_version = schema_version_value
    supervisor = _validate_supervisor(payload.get("supervisor", {}))
    agents = _validate_agents(payload.get("agents", {}))
    tools = _validate_tools(payload.get("tools", {}))
    react = _validate_react(payload.get("react", {}))
    output = _validate_output(payload.get("output", {}))
    memory = _validate_memory(payload.get("memory", {}))
    _cross_check(supervisor, agents, tools, react, output)
    return HarnessConfig(
        schema_version=schema_version,
        supervisor=supervisor,
        agents=agents,
        tools=tools,
        react=react,
        output=output,
        memory=memory,
        config_source=config_source,
        config_error_code=None,
    )


def _validate_supervisor(data: Any) -> SupervisorHarnessConfig:
    if data is None:
        data = {}
    _require_keys(data, _SUPERVISOR_KEYS, "supervisor")
    enabled = _require_strict_bool(data.get("enabled", True), "supervisor.enabled")
    execution_mode = _require_str(
        data.get("execution_mode", "serial"),
        "supervisor.execution_mode", allowed=HARD_EXECUTION_MODES,
    )
    max_agents = _require_int(
        data.get("max_agents", HARD_MAX_AGENTS),
        "supervisor.max_agents", low=1, high=HARD_MAX_AGENTS,
    )
    max_model_calls = _require_int(
        data.get("max_model_calls", HARD_MAX_MODEL_CALLS),
        "supervisor.max_model_calls", low=1, high=HARD_MAX_MODEL_CALLS,
    )
    total_deadline_seconds = _require_number(
        data.get("total_deadline_seconds", 30.0),
        "supervisor.total_deadline_seconds", low=0.0,
    )
    return SupervisorHarnessConfig(
        enabled=enabled,
        execution_mode=execution_mode,
        max_agents=max_agents,
        max_model_calls=max_model_calls,
        total_deadline_seconds=total_deadline_seconds,
    )


def _validate_agents(data: Any) -> dict[str, AgentHarnessConfig]:
    if not _is_mapping(data):
        raise HarnessValidationError(
            "type_error", f"agents must be a mapping, got {type(data).__name__}",
        )
    extra = set(data.keys()) - set(HARD_ALLOWED_AGENT_ROUTES.keys())
    if extra:
        sample = sorted(extra)[0]
        raise HarnessValidationError(
            "unknown_agent",
            f"agent {sample!r} is not in the hard-coded agent whitelist",
        )
    out: dict[str, AgentHarnessConfig] = {}
    for agent_name, agent_data in data.items():
        out[agent_name] = _validate_agent(agent_name, agent_data)
    return out


def _validate_agent(name: str, data: Any) -> AgentHarnessConfig:
    if not _is_mapping(data):
        raise HarnessValidationError(
            "type_error", f"agents.{name} must be a mapping",
        )
    _require_keys(data, _AGENT_KEYS, f"agents.{name}")
    enabled = _require_strict_bool(
        data.get("enabled", True), f"agents.{name}.enabled",
    )
    allowed_routes_value = data.get("allowed_routes", [])
    allowed_routes = _require_str_list(
        allowed_routes_value, f"agents.{name}.allowed_routes",
    )
    allowed_routes_set = set(allowed_routes)
    if not allowed_routes:
        raise HarnessValidationError(
            "route_permission",
            f"agents.{name}.allowed_routes must list at least one route",
        )
    hard_routes = HARD_ALLOWED_AGENT_ROUTES[name]
    extra = allowed_routes_set - hard_routes
    if extra:
        raise HarnessValidationError(
            "route_permission",
            f"agents.{name}.allowed_routes expands the hard-coded authority: {extra}",
        )
    allowed_tools_value = data.get("allowed_tools", [])
    allowed_tools = _require_str_list(
        allowed_tools_value, f"agents.{name}.allowed_tools", allow_empty=True,
    )
    allowed_tools_set = set(allowed_tools)
    hard_tools = HARD_ALLOWED_AGENT_TOOLS[name]
    extra_tools = allowed_tools_set - hard_tools
    if extra_tools:
        raise HarnessValidationError(
            "tool_permission",
            f"agents.{name}.allowed_tools expands the hard-coded authority: {extra_tools}",
        )
    extra_tools_global = allowed_tools_set - HARD_TOOL_NAMES
    if extra_tools_global:
        raise HarnessValidationError(
            "tool_permission",
            f"agents.{name}.allowed_tools contains unknown tool(s): {extra_tools_global}",
        )
    max_model_calls = _require_int(
        data.get("max_model_calls", 1),
        f"agents.{name}.max_model_calls", low=1, high=HARD_MAX_MODEL_CALLS,
    )
    timeout_seconds = _require_number(
        data.get("timeout_seconds", 10.0),
        f"agents.{name}.timeout_seconds", low=0.0,
    )
    return AgentHarnessConfig(
        enabled=enabled,
        allowed_routes=allowed_routes,
        allowed_tools=allowed_tools,
        max_model_calls=max_model_calls,
        timeout_seconds=timeout_seconds,
    )


def _validate_tools(data: Any) -> ToolHarnessConfig:
    if data is None:
        data = {}
    _require_keys(data, _TOOLS_KEYS, "tools")
    enabled = _require_strict_bool(data.get("enabled", True), "tools.enabled")
    raw_routes = data.get("allowed_routes", {k: list(v) for k, v in HARD_ALLOWED_TOOL_ROUTES.items()})
    if not _is_mapping(raw_routes):
        raise HarnessValidationError("type_error", "tools.allowed_routes must be a mapping")
    allowed_routes: dict[str, tuple[str, ...]] = {}
    for tool_name, routes in raw_routes.items():
        if tool_name not in HARD_ALLOWED_TOOL_ROUTES:
            raise HarnessValidationError("tool_permission", f"unknown tool {tool_name!r}")
        values = _require_str_list(routes, f"tools.allowed_routes.{tool_name}")
        extra = set(values) - HARD_ALLOWED_TOOL_ROUTES[tool_name]
        if extra:
            raise HarnessValidationError("tool_route_permission", f"tool routes expand authority: {extra}")
        allowed_routes[tool_name] = values
    max_calls = _require_int(
        data.get("max_calls", HARD_MAX_TOOL_CALLS),
        "tools.max_calls", low=1, high=HARD_MAX_TOOL_CALLS,
    )
    timeout_seconds = _require_number(
        data.get("timeout_seconds", 5.0),
        "tools.timeout_seconds", low=0.0,
    )
    return ToolHarnessConfig(
        enabled=enabled, allowed_routes=allowed_routes,
        max_calls=max_calls, timeout_seconds=timeout_seconds,
    )


def _validate_react(data: Any) -> ReactHarnessConfig:
    if data is None:
        data = {}
    _require_keys(data, _REACT_KEYS, "react")
    enabled_routes = _require_str_list(
        data.get("enabled_routes", list(HARD_ALLOWED_REACT_ROUTES)),
        "react.enabled_routes", allow_empty=True,
    )
    extra_routes = set(enabled_routes) - HARD_ALLOWED_REACT_ROUTES
    if extra_routes:
        raise HarnessValidationError(
            "react_route_permission",
            f"react.enabled_routes expands the hard-coded authority: {extra_routes}",
        )
    max_tool_calls = _require_int(
        data.get("max_tool_calls", HARD_MAX_TOOL_CALLS),
        "react.max_tool_calls", low=1, high=HARD_MAX_TOOL_CALLS,
    )
    total_timeout_seconds = _require_number(
        data.get("total_timeout_seconds", 12.0),
        "react.total_timeout_seconds", low=0.0,
    )
    allow_in_multi_agent = _require_strict_bool(
        data.get("allow_in_multi_agent", False), "react.allow_in_multi_agent",
    )
    if allow_in_multi_agent is True:
        raise HarnessValidationError(
            "bool_required",
            "react.allow_in_multi_agent=true is forbidden; multi-agent must not run two-round ReAct",
        )
    return ReactHarnessConfig(
        enabled_routes=enabled_routes,
        max_tool_calls=max_tool_calls,
        total_timeout_seconds=total_timeout_seconds,
        allow_in_multi_agent=False,
    )


def _validate_output(data: Any) -> OutputHarnessConfig:
    if data is None:
        data = {}
    _require_keys(data, _OUTPUT_KEYS, "output")
    citation_required = _require_strict_bool(
        data.get("citation_required_for_evidence_claim", True),
        "output.citation_required_for_evidence_claim",
    )
    if citation_required is False:
        raise HarnessValidationError(
            "bool_required",
            "output.citation_required_for_evidence_claim=false weakens a hard medical boundary",
        )
    evidence_notice = _require_str(
        data.get("evidence_insufficient_notice", ""),
        "output.evidence_insufficient_notice",
    )
    partial_notice = _require_str(
        data.get("partial_failure_notice", ""),
        "output.partial_failure_notice",
    )
    max_answer_chars = _require_int(
        data.get("max_answer_chars", HARD_MAX_ANSWER_CHARS),
        "output.max_answer_chars",
        low=HARD_MIN_ANSWER_CHARS, high=HARD_MAX_ANSWER_CHARS,
    )
    return OutputHarnessConfig(
        citation_required_for_evidence_claim=True,
        evidence_insufficient_notice=evidence_notice,
        partial_failure_notice=partial_notice,
        max_answer_chars=max_answer_chars,
    )


def _validate_memory(data):
    keys={"enabled","storage_backend","db_path","write_requires_explicit_opt_in","max_retrieved_memories","max_context_chars","default_health_ttl_days","default_episode_ttl_days","enable_profile","enable_health_context","enable_goals","enable_episodic","enable_consolidation"}
    _require_keys(data or {}, frozenset(keys), "memory")
    d=data or {}
    enabled=_require_strict_bool(d.get("enabled",False),"memory.enabled")
    backend=_require_str(d.get("storage_backend","sqlite"),"memory.storage_backend",allowed=frozenset({"sqlite"}))
    db_path=_require_str(d.get("db_path","./data/memory/long_term_memory.db"),"memory.db_path")
    from pathlib import Path
    candidate=Path(db_path)
    if candidate.is_absolute() or ".." in candidate.parts or not db_path.lower().endswith((".db",".sqlite",".sqlite3")):
        raise HarnessValidationError("memory_path_error","memory.db_path must be a safe project-relative SQLite path")
    opt=_require_strict_bool(d.get("write_requires_explicit_opt_in",True),"memory.write_requires_explicit_opt_in")
    if not opt: raise HarnessValidationError("memory_opt_in_required","memory writes must require explicit opt-in")
    vals={k:_require_int(d.get(k,v),"memory."+k,low=1) for k,v in (("max_retrieved_memories",5),("max_context_chars",1200),("default_health_ttl_days",365),("default_episode_ttl_days",180))}
    flags={k:_require_strict_bool(d.get(k,True if k!="enable_consolidation" else False),"memory."+k) for k in ("enable_profile","enable_health_context","enable_goals","enable_episodic","enable_consolidation")}
    return MemoryHarnessConfig(enabled,backend,db_path,opt,**vals,**flags)

def _cross_check(
    supervisor: SupervisorHarnessConfig,
    agents: dict[str, AgentHarnessConfig],
    tools: ToolHarnessConfig,
    react: ReactHarnessConfig,
    output: OutputHarnessConfig,
) -> None:
    # Preserve deterministic, specific diagnostics when several bounds are
    # violated. Explicit loop limits are reported before the legacy per-agent
    # check; the built-in defaults retain historical agent precedence.
    react_violation = react.total_timeout_seconds > supervisor.total_deadline_seconds
    tools_violation = tools.timeout_seconds > supervisor.total_deadline_seconds
    if react_violation and react.total_timeout_seconds != 12.0:
        raise HarnessValidationError(
            "react_timeout_exceeds_supervisor",
            f"react.total_timeout_seconds ({react.total_timeout_seconds}) > supervisor.total_deadline_seconds ({supervisor.total_deadline_seconds})",
        )
    if tools_violation and tools.timeout_seconds != 5.0:
        raise HarnessValidationError(
            "tools_timeout_exceeds_supervisor",
            f"tools.timeout_seconds ({tools.timeout_seconds}) > supervisor.total_deadline_seconds ({supervisor.total_deadline_seconds})",
        )
    for name, agent in agents.items():
        if agent.timeout_seconds > supervisor.total_deadline_seconds:
            raise HarnessValidationError(
                "agent_timeout_exceeds_supervisor",
                f"agents.{name}.timeout_seconds ({agent.timeout_seconds}) "
                f"> supervisor.total_deadline_seconds "
                f"({supervisor.total_deadline_seconds})",
            )
        if agent.max_model_calls > supervisor.max_model_calls:
            raise HarnessValidationError(
                "agent_model_calls_exceed_supervisor",
                f"agents.{name}.max_model_calls ({agent.max_model_calls}) "
                f"> supervisor.max_model_calls ({supervisor.max_model_calls})",
            )
    if react_violation:
        raise HarnessValidationError(
            "react_timeout_exceeds_supervisor",
            f"react.total_timeout_seconds ({react.total_timeout_seconds}) > supervisor.total_deadline_seconds ({supervisor.total_deadline_seconds})",
        )
    if tools_violation:
        raise HarnessValidationError(
            "tools_timeout_exceeds_supervisor",
            f"tools.timeout_seconds ({tools.timeout_seconds}) > supervisor.total_deadline_seconds ({supervisor.total_deadline_seconds})",
        )
