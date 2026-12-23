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
        self._purge_listeners = []
    def add_purge_listener(self, listener):
        if callable(listener) and listener not in self._purge_listeners:
            self._purge_listeners.append(listener)
    def _notify_purge(self, user_id):
        for listener in list(self._purge_listeners):
            try:
                listener(user_id)
            except Exception:
                continue
    def get_consent(self,user_id): return self.consent.get_consent(user_id)
    def update_consent(self,user_id,**kwargs):
        profile = self.consent.update_consent(user_id,**kwargs)
        if kwargs.get("memory_enabled") is False or kwargs.get("allow_health_context") is False:
            self.store.delete_summaries_for_user(user_id)
            self._notify_purge(user_id)
        return profile
    def disable_memory(self,user_id): return self.update_consent(user_id,memory_enabled=False)
    def enable_memory_type(self,user_id,memory_type): return self.consent.enable_memory_type(user_id,memory_type)
    def disable_memory_type(self,user_id,memory_type): return self.consent.disable_memory_type(user_id,memory_type)
    def extract_candidates(self,text): return self.extractor.extract(text)
    def process_write_intent(self,user_id,text):
        if isinstance(text, str) and any(x in text for x in ("\u4ee5\u540e\u4e0d\u8981\u4fdd\u5b58", "\u4e0d\u8981\u4fdd\u5b58\u6211\u7684\u4fe1\u606f", "\u5173\u95ed\u957f\u671f\u8bb0\u5fc6", "\u4e0d\u8981\u8bb0\u4f4f")):
            self.disable_memory(user_id)
            return {"written": False, "results": [], "candidate_count": 0, "memory_disabled": True, "deleted": False, "pending_count": 0}
        if isinstance(text, str):
            from ..task_state.manager import detect_health_subject, has_explicit_subject_mention
            negated_confirm = any(
                x in text
                for x in ("不确认", "不要确认", "别确认", "暂不确认", "取消更新", "拒绝更新", "不用更新", "不要保存更新")
            )
            if negated_confirm:
                pending = self.list_pending_memories(user_id)
                if has_explicit_subject_mention(text):
                    subj = detect_health_subject(text)
                    pending = [p for p in pending if p.subject_id == subj]
                rejected = [p.memory_id for p in pending if self.reject_pending(user_id, p.memory_id)]
                return {"written": False, "results": [{"status": "rejected_pending", "memory_id": mid} for mid in rejected], "candidate_count": len(pending), "rejected_pending": rejected, "deleted": False, "pending_count": len(self.list_pending_memories(user_id))}
            if any(x in text for x in ("确认更新记忆", "确认保存记忆", "确认更新")):
                pending = self.list_pending_memories(user_id)
                if not pending:
                    return {"written": False, "results": [], "candidate_count": 0, "confirmed_pending": [], "deleted": False, "pending_count": 0}
                if has_explicit_subject_mention(text):
                    target_subj = detect_health_subject(text)
                    target_pending = [p for p in pending if p.subject_id == target_subj]
                else:
                    subjects = sorted({p.subject_id for p in pending})
                    if len(subjects) > 1:
                        return {
                            "written": False,
                            "results": [],
                            "candidate_count": len(pending),
                            "confirmed_pending": [],
                            "ambiguous_subjects": subjects,
                            "deleted": False,
                            "pending_count": len(pending),
                        }
                    target_pending = pending
                confirmed = [self.confirm_pending(user_id, p.memory_id) for p in target_pending]
                confirmed_ids = [r.memory_id for r in confirmed if r is not None]
                return {"written": bool(confirmed_ids), "results": [{"status": "confirmed_pending", "memory_id": mid} for mid in confirmed_ids], "candidate_count": len(target_pending), "confirmed_pending": confirmed_ids, "deleted": False, "pending_count": len(self.list_pending_memories(user_id))}
        require_confirm = bool(self.config.get("require_confirmation_on_conflict", False))
        candidates=[c for c in self.extract_candidates(text) if c.memory_type in self.enabled_types]; results=[]
        for c in candidates:
            rec,status=self.manager.write_candidate(user_id,c,require_confirmation_on_conflict=require_confirm); results.append({"status":status,"memory_id":getattr(rec,"memory_id",None)})
        pending_count = sum(1 for x in results if x["status"] == "pending_confirmation")
        deleted = any(x["status"] == "deleted" for x in results)
        return {"written":any(x["status"]=="ok" for x in results),"results":results,"candidate_count":len(candidates),"pending_count":pending_count,"deleted":deleted}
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

    def retrieve_for_agent(self,user_id,agent_name,query="",subject_id=None):
        # Opt-in & category consent gate + subject isolation.
        allowed = self._allowed_types_for_user(user_id)
        if not allowed: return []
        from ..task_state import detect_health_subject
        active_subject = subject_id or detect_health_subject(query or "")
        views={"symptom_risk":(MemoryType.HEALTH_CONTEXT,MemoryType.EPISODIC),"health_consultation":(MemoryType.HEALTH_CONTEXT,MemoryType.GOAL,MemoryType.PROFILE,MemoryType.EPISODIC),"medical_research":(MemoryType.HEALTH_CONTEXT,),"supervisor":()}
        types=tuple(t for t in views.get(agent_name,()) if t in allowed)
        rows=self.retriever.retrieve(user_id,query,types,int(self.config.get("max_retrieved_memories",5)),subject_id=active_subject) if types else []
        return rows
    def build_context(self,user_id,agent_name,query="",subject_id=None):
        rows=self.retrieve_for_agent(user_id,agent_name,query,subject_id=subject_id); return build_context(rows,int(self.config.get("max_retrieved_memories",5)),int(self.config.get("max_context_chars",1200)))
    def list_memories(self,user_id,subject_id=None): return self.store.list_memories(user_id,subject_id=subject_id)
    def list_authorized_memories(self,user_id,subject_id=None):
        allowed = self._allowed_types_for_user(user_id)
        if not allowed:
            return []
        return [r for r in self.store.list_memories(user_id,subject_id=subject_id) if r.memory_type in allowed]
    def list_pending_memories(self,user_id,subject_id=None): return self.store.list_pending(user_id,subject_id=subject_id)
    def confirm_pending(self,user_id,memory_id): return self.manager.confirm_pending(user_id,memory_id)
    def reject_pending(self,user_id,memory_id): return self.manager.reject_pending(user_id,memory_id)
    def list_audit_history(self,user_id,subject_id=None): return self.store.list_audit_history(user_id,subject_id=subject_id)
    def delete(self,user_id,memory_id):
        deleted = self.manager.delete(user_id,memory_id)
        if deleted:
            self.store.delete_summaries_for_user(user_id)
            self._notify_purge(user_id)
        return deleted
    def delete_by_key(self,user_id,memory_type,key,subject_id=None): return self.store.delete_by_key(user_id,memory_type,key,subject_id=subject_id)
    def delete_all(self,user_id):
        count = self.store.delete_all(user_id)
        self.store.delete_summaries_for_user(user_id)
        self._notify_purge(user_id)
        return count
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
