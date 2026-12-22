from __future__ import annotations
from .contracts import *
from .store import SQLiteMemoryStore
from .consent import ConsentManager
from .extractor import CandidateExtractor
from .manager import MemoryManager
from .retriever import MemoryRetriever
from .context import build_context
class MemoryService:
    def __init__(self,db_path=":memory:",store=None,config=None,project_root=None):
        self.store=store or SQLiteMemoryStore(db_path,project_root=project_root); self.consent=ConsentManager(self.store); self.extractor=CandidateExtractor(); self.config=config or {}
        # Opt-in is mandatory for medical memory. This flag mirrors the
        # harness config field of the same name and is asserted here so a
        # bypass of the YAML validator cannot silently flip to opt-out.
        self.write_requires_explicit_opt_in = bool(self.config.get("write_requires_explicit_opt_in", True))
        if not self.write_requires_explicit_opt_in:
            raise ValueError("write_requires_explicit_opt_in must remain True for medical memory")
        self.enabled_types={t for t, key in ((MemoryType.PROFILE,"enable_profile"),(MemoryType.HEALTH_CONTEXT,"enable_health_context"),(MemoryType.GOAL,"enable_goals"),(MemoryType.EPISODIC,"enable_episodic")) if self.config.get(key, True)}
        self.manager=MemoryManager(self.store,self.consent,self.enabled_types); self.retriever=MemoryRetriever(self.store)
    def get_consent(self,user_id): return self.consent.get_consent(user_id)
    def update_consent(self,user_id,**kwargs): return self.consent.update_consent(user_id,**kwargs)
    def disable_memory(self,user_id): return self.consent.update_consent(user_id,memory_enabled=False)
    def enable_memory_type(self,user_id,memory_type): return self.consent.enable_memory_type(user_id,memory_type)
    def disable_memory_type(self,user_id,memory_type): return self.consent.disable_memory_type(user_id,memory_type)
    def extract_candidates(self,text): return self.extractor.extract(text)
    def process_write_intent(self,user_id,text):
        if isinstance(text, str) and any(x in text for x in ("\u4ee5\u540e\u4e0d\u8981\u4fdd\u5b58", "\u4e0d\u8981\u4fdd\u5b58\u6211\u7684\u4fe1\u606f", "\u5173\u95ed\u957f\u671f\u8bb0\u5fc6", "\u4e0d\u8981\u8bb0\u4f4f")):
            self.disable_memory(user_id)
            return {"written": False, "results": [], "candidate_count": 0, "memory_disabled": True}
        candidates=[c for c in self.extract_candidates(text) if c.memory_type in self.enabled_types]; results=[]
        for c in candidates:
            rec,status=self.manager.write_candidate(user_id,c); results.append({"status":status,"memory_id":getattr(rec,"memory_id",None)})
        return {"written":any(x["status"]=="ok" for x in results),"results":results,"candidate_count":len(candidates)}
    def _allowed_types_for_user(self, user_id) -> set[MemoryType]:
        c = self.consent.get_consent(user_id)
        if not c.memory_enabled:
            return set()
        consent_map = {
            MemoryType.PROFILE: c.allow_profile,
            MemoryType.HEALTH_CONTEXT: c.allow_health_context,
            MemoryType.GOAL: c.allow_goals,
            MemoryType.EPISODIC: c.allow_episodes,
        }
        return {t for t in self.enabled_types if consent_map.get(t, False)}

    def retrieve_for_agent(self,user_id,agent_name,query=""):
        # Opt-in & category consent gate: reading memories requires both global
        # opt-in and per-category authorization to match MemoryPolicy on write.
        allowed = self._allowed_types_for_user(user_id)
        if not allowed: return []
        views={"symptom_risk":(MemoryType.HEALTH_CONTEXT,MemoryType.EPISODIC),"health_consultation":(MemoryType.HEALTH_CONTEXT,MemoryType.GOAL,MemoryType.PROFILE,MemoryType.EPISODIC),"medical_research":(MemoryType.HEALTH_CONTEXT,),"supervisor":()}
        types=tuple(t for t in views.get(agent_name,()) if t in allowed)
        rows=self.retriever.retrieve(user_id,query,types,int(self.config.get("max_retrieved_memories",5))) if types else []
        return rows
    def build_context(self,user_id,agent_name,query=""):
        rows=self.retrieve_for_agent(user_id,agent_name,query); return build_context(rows,int(self.config.get("max_retrieved_memories",5)),int(self.config.get("max_context_chars",1200)))
    def list_memories(self,user_id): return self.store.list_memories(user_id)
    def list_authorized_memories(self,user_id):
        allowed = self._allowed_types_for_user(user_id)
        if not allowed:
            return []
        return [r for r in self.store.list_memories(user_id) if r.memory_type in allowed]
    def delete(self,user_id,memory_id): return self.manager.delete(user_id,memory_id)
    def delete_by_key(self,user_id,memory_type,key): return self.store.delete_by_key(user_id,memory_type,key)
    def delete_all(self,user_id): return self.store.delete_all(user_id)
    def expire_memories(self): return self.store.expire_memories()
    def consolidate(self, episodes):
        if not self.config.get("enable_consolidation", False):
            return None
        from .consolidation import Consolidator
        return Consolidator().generate(episodes)

    # ---- Conversation summary (kept separate from stable memories) ----
    def get_summary(self, user_id, session_id):
        # Opt-in gate: summaries may contain sensitive health context, so both
        # read and write require explicit consent.
        if not self.consent.get_consent(user_id).memory_enabled: return None
        return self.store.get_summary(user_id, session_id)
    def upsert_summary(self, user_id, session_id, summary, compressed_turn_count=0):
        if not self.consent.get_consent(user_id).memory_enabled: return None
        return self.store.upsert_summary(user_id, session_id, summary, compressed_turn_count)
    def delete_summary(self, user_id, session_id):
        return self.store.delete_summary(user_id, session_id)
    def delete_summaries_for_user(self, user_id):
        return self.store.delete_summaries_for_user(user_id)
    def consolidate_episodes(self, user_id, episodes, generator=None):
        """Consolidate episodic records into stable memory via the policy gate.

        Returns ``(record, status)``; status is ``None`` when there is nothing
        to consolidate or consolidation is disabled.
        """
        if not self.config.get("enable_consolidation", False):
            return None, None
        from .consolidation import Consolidator
        consolidator = Consolidator(generator=generator)
        return consolidator.consolidate(user_id, episodes, self.manager)
