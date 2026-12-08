"""Supervisor package: ComplexityGate + Planner + 3 professional Agents + Aggregator."""

from .aggregator import AGGREGATION_ALL_FAILED_FALLBACK, Aggregator
from .complexity_gate import ComplexityDecision, ComplexityGate
from .contracts import (
    AGENT_RUN_ORDER,
    ALLOWED_ROUTES,
    AgentFailureCode,
    AgentName,
    AggregationResult,
    ConflictCode,
    CONSERVATIVE_RISK_FALLBACK,
    DEFAULT_SUPERVISOR_BUDGET,
    ExecutionMode,
    FocusCode,
    SubTask,
    SubTaskResult,
    SupervisorBudget,
    SupervisorMode,
    SupervisorOutcome,
    SupervisorPlan,
)
from .executor import Supervisor
from .parallel_executor import ParallelExecutor
from .planner import SupervisorPlanner
from .professional_agents import (
    HealthConsultationAgent,
    MedicalResearchAgent,
    SymptomRiskAgent,
    build_agent,
)
from .request_budget import RequestBudget

__all__ = [
    "AGENT_RUN_ORDER",
    "AGGREGATION_ALL_FAILED_FALLBACK",
    "ALLOWED_ROUTES",
    "AgentFailureCode",
    "AgentName",
    "Aggregator",
    "AggregationResult",
    "ComplexityDecision",
    "ComplexityGate",
    "ConflictCode",
    "CONSERVATIVE_RISK_FALLBACK",
    "DEFAULT_SUPERVISOR_BUDGET",
    "ExecutionMode",
    "FocusCode",
    "HealthConsultationAgent",
    "MedicalResearchAgent",
    "ParallelExecutor",
    "RequestBudget",
    "SubTask",
    "SubTaskResult",
    "Supervisor",
    "SupervisorBudget",
    "SupervisorMode",
    "SupervisorOutcome",
    "SupervisorPlan",
    "SupervisorPlanner",
    "SymptomRiskAgent",
    "build_agent",
]
