"""Reusable building blocks for the medical Agent application."""

from .model_client import (
    MockModelClient,
    ModelClient,
    ModelClientError,
    ModelReply,
    OpenAICompatibleModelClient,
    ToolCall,
)
from .output_guard import MedicalOutputGuard, OutputGuardResult
from .schemas import (
    AgentResponse,
    ChatMessage,
    MessageRole,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
    SkillResponse,
    TraceInfo,
    to_serializable,
)
from .session_store import InMemorySessionStore
from .safety import (
    EMERGENCY_MEDICAL_ALERT,
    SELF_HARM_ALERT,
    MedicalSafetyChecker,
)
from .orchestrator import MedicalAgentOrchestrator
from .router import LLMMedicalRouter, Router, RuleBasedMedicalRouter
from .skills import (
    BaseSkill,
    MedicationInfoSkill,
    MedicalQASkill,
    RiskTriageSkill,
    SkillRegistry,
    SymptomCollectionSkill,
)

__all__ = [
    "AgentResponse",
    "BaseSkill",
    "ChatMessage",
    "EMERGENCY_MEDICAL_ALERT",
    "InMemorySessionStore",
    "LLMMedicalRouter",
    "MedicalSafetyChecker",
    "MedicalAgentOrchestrator",
    "MedicationInfoSkill",
    "MedicalQASkill",
    "MessageRole",
    "MockModelClient",
    "ModelClient",
    "ModelClientError",
    "ModelReply",
    "MedicalOutputGuard",
    "OpenAICompatibleModelClient",
    "OutputGuardResult",
    "RiskLevel",
    "RiskTriageSkill",
    "RouteResult",
    "RouteType",
    "Router",
    "RuleBasedMedicalRouter",
    "SafetyResult",
    "SELF_HARM_ALERT",
    "SkillRequest",
    "SkillRegistry",
    "SkillResponse",
    "SymptomCollectionSkill",
    "ToolCall",
    "TraceInfo",
    "to_serializable",
]
