from __future__ import annotations
from datetime import datetime,timezone,timedelta
from .contracts import *
from .policy import MemoryPolicy
class MemoryManager:
    def __init__(self,store,consent,enabled_types=None): self.store=store; self.policy=MemoryPolicy(consent, enabled_types)
    def write_candidate(self,user_id,candidate,*,require_confirmation_on_conflict=False):
        ok,code=self.policy.validate(candidate,user_id)
        if not ok: return None,code
        subj=getattr(candidate,"subject_id","self") or "self"
        if candidate.requested_action is RequestedAction.DELETE: return (self.store.delete_by_key(user_id,candidate.memory_type,candidate.key,subject_id=subj),"deleted")
        if candidate.requested_action is RequestedAction.FORGET_ALL: return (self.store.delete_all(user_id),"deleted")
        if require_confirmation_on_conflict:
            active=self.store.list_memories(user_id,True,subject_id=subj)
            same=[r for r in active if r.memory_type==candidate.memory_type and r.key==candidate.key]
            if same and same[0].value.strip()!=candidate.value.strip():
                rec=self.store.propose_pending(user_id,candidate)
                return rec,"pending_confirmation"
        rec=self.store.upsert(user_id,candidate); return rec,"ok"
    def confirm_pending(self,user_id,memory_id): return self.store.confirm_pending(user_id,memory_id)
    def reject_pending(self,user_id,memory_id): return self.store.reject_pending(user_id,memory_id)
    def delete(self,user_id,memory_id): return self.store.delete(user_id,memory_id)
