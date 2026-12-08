from __future__ import annotations
from .contracts import ConsentProfile, MemoryType
class ConsentManager:
    def __init__(self, store): self.store=store
    def get_consent(self,user_id): return self.store.get_consent(user_id)
    def update_consent(self,user_id,**kwargs): return self.store.update_consent(user_id,**kwargs)
    def enable_memory_type(self,user_id,memory_type): return self.store.update_consent(user_id, memory_enabled=True, **{self._field(memory_type):True})
    def disable_memory_type(self,user_id,memory_type): return self.store.update_consent(user_id, **{self._field(memory_type):False})
    @staticmethod
    def _field(t): return {MemoryType.PROFILE:'allow_profile',MemoryType.HEALTH_CONTEXT:'allow_health_context',MemoryType.GOAL:'allow_goals',MemoryType.EPISODIC:'allow_episodes'}[MemoryType(t)]
