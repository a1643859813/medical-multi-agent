from __future__ import annotations
from .contracts import *
class MemoryPolicy:
    FORBIDDEN_SOURCES={"model_inferred","agent_diagnosed","rag_derived","tool_derived","external_document","rag_document"}
    def __init__(self, consent, enabled_types=None):
        self.consent=consent
        self.enabled_types = set(enabled_types) if enabled_types is not None else set(MemoryType)
    def validate(self,candidate:MemoryCandidate,user_id:str):
        if candidate.memory_type not in self.enabled_types: return False,"memory_type_disabled_by_harness"
        raw_source = candidate.source_type.value if hasattr(candidate.source_type, "value") else str(candidate.source_type)
        if raw_source in self.FORBIDDEN_SOURCES: return False,"forbidden_source"
        c=self.consent.get_consent(user_id)
        if not c.memory_enabled: return False,"memory_disabled"
        allowed={MemoryType.PROFILE:c.allow_profile,MemoryType.HEALTH_CONTEXT:c.allow_health_context,MemoryType.GOAL:c.allow_goals,MemoryType.EPISODIC:c.allow_episodes}[candidate.memory_type]
        if not allowed: return False,"memory_type_disabled"
        if candidate.memory_type is MemoryType.HEALTH_CONTEXT and candidate.source_type is not SourceType.USER_REPORTED: return False,"health_context_requires_user_reported"
        if not candidate.value.strip() or len(candidate.value)>500: return False,"invalid_value"
        return True,"ok"
