from __future__ import annotations
from datetime import datetime,timezone,timedelta
from .contracts import *
from .policy import MemoryPolicy
class MemoryManager:
    def __init__(self,store,consent,enabled_types=None): self.store=store; self.policy=MemoryPolicy(consent, enabled_types)
    def write_candidate(self,user_id,candidate):
        ok,code=self.policy.validate(candidate,user_id)
        if not ok: return None,code
        if candidate.requested_action is RequestedAction.DELETE: return (self.store.delete_by_key(user_id,candidate.memory_type,candidate.key),"deleted")
        if candidate.requested_action is RequestedAction.FORGET_ALL: return (self.store.delete_all(user_id),"deleted")
        rec=self.store.upsert(user_id,candidate); return rec,"ok"
    def delete(self,user_id,memory_id): return self.store.delete(user_id,memory_id)
