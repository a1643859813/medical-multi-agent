from __future__ import annotations
from datetime import datetime,timezone
from .contracts import MemoryType,MemoryRecord
TYPE_PRIORITY={MemoryType.HEALTH_CONTEXT:4,MemoryType.GOAL:3,MemoryType.PROFILE:2,MemoryType.EPISODIC:1}
def score(record:MemoryRecord,query:str=""):
    kw=sum(1 for token in query.split() if token and token in record.value)
    age=0.0
    try: age=max(0.0,(datetime.now(timezone.utc)-datetime.fromisoformat(record.updated_at)).days)
    except Exception: pass
    return kw*2+record.importance+TYPE_PRIORITY.get(record.memory_type,0)-age/365
