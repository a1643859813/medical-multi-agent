from __future__ import annotations
from .ranking import score
class MemoryRetriever:
    def __init__(self,store): self.store=store
    def retrieve(self,user_id,query="",allowed_types=(),max_memories=5,subject_id=None):
        rows=self.store.list_memories(user_id,active_only=True,subject_id=subject_id)
        if allowed_types: rows=[r for r in rows if r.memory_type in set(allowed_types)]
        return sorted(rows,key=lambda r:score(r,query),reverse=True)[:max_memories]
