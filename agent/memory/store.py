from __future__ import annotations
import sqlite3, threading, uuid
from pathlib import Path
from datetime import datetime, timezone, timedelta
from .contracts import *
class SQLiteMemoryStore:
    def __init__(self,path=":memory:",*,project_root=None):
        if not isinstance(path, str) or not path:
            raise ValueError("path must be a non-empty string")
        if path != ":memory:":
            candidate = Path(path)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ValueError("memory database path must be a safe relative path")
            if project_root is not None:
                from project_paths import resolve_project_path
                candidate = resolve_project_path(candidate, project_root=project_root)
            candidate.parent.mkdir(parents=True, exist_ok=True)
            path = str(candidate)
        self.path=path; self._lock=threading.RLock(); self._db=sqlite3.connect(path,check_same_thread=False)
        self._db.row_factory=sqlite3.Row; self._init()
    def _init(self):
        with self._db:
            self._db.executescript("""CREATE TABLE IF NOT EXISTS memories(memory_id TEXT PRIMARY KEY,user_id TEXT NOT NULL,memory_type TEXT NOT NULL,key TEXT NOT NULL,value TEXT NOT NULL,status TEXT NOT NULL,source_type TEXT NOT NULL,sensitivity TEXT NOT NULL,importance REAL NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,expires_at TEXT,supersedes_id TEXT,confirmed INTEGER NOT NULL,version INTEGER NOT NULL); CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_id,status); CREATE TABLE IF NOT EXISTS consent(user_id TEXT PRIMARY KEY,memory_enabled INTEGER NOT NULL,allow_profile INTEGER NOT NULL,allow_health_context INTEGER NOT NULL,allow_goals INTEGER NOT NULL,allow_episodes INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS conversation_summaries(user_id TEXT NOT NULL,session_id TEXT NOT NULL,summary TEXT NOT NULL,compressed_turn_count INTEGER NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,PRIMARY KEY(user_id,session_id));""")
    @staticmethod
    def _now(): return datetime.now(timezone.utc).isoformat()
    @staticmethod
    def _default_expiry(memory_type: MemoryType, now: datetime | None = None) -> str | None:
        """Return a type-based TTL expiry unless the caller already set one.

        HEALTH_CONTEXT defaults to 365 days and EPISODIC to 180 days; other
        types persist indefinitely (no automatic expiry). These are defaults
        only and never override an explicit ``expires_at`` supplied by the
        caller, nor do they bypass consent — consent is enforced upstream by
        :class:`MemoryPolicy`.
        """
        days = {MemoryType.HEALTH_CONTEXT: 365, MemoryType.EPISODIC: 180}.get(memory_type)
        if days is None:
            return None
        base = now or datetime.now(timezone.utc)
        return (base + timedelta(days=days)).isoformat()
    def get_consent(self,user_id):
        with self._lock:
            row=self._db.execute("SELECT * FROM consent WHERE user_id=?",(user_id,)).fetchone()
        if not row: return ConsentProfile(user_id)
        return ConsentProfile(user_id,*(bool(row[k]) for k in ("memory_enabled","allow_profile","allow_health_context","allow_goals","allow_episodes")))
    def update_consent(self,user_id,**kwargs):
        old=self.get_consent(user_id); vals={k:getattr(old,k) for k in ("memory_enabled","allow_profile","allow_health_context","allow_goals","allow_episodes")}; vals.update({k:bool(v) for k,v in kwargs.items() if k in vals})
        with self._lock,self._db:
            self._db.execute("INSERT INTO consent VALUES(?,?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET memory_enabled=excluded.memory_enabled,allow_profile=excluded.allow_profile,allow_health_context=excluded.allow_health_context,allow_goals=excluded.allow_goals,allow_episodes=excluded.allow_episodes",(user_id,int(vals["memory_enabled"]),int(vals["allow_profile"]),int(vals["allow_health_context"]),int(vals["allow_goals"]),int(vals["allow_episodes"])))
        return self.get_consent(user_id)
    def create(self,user_id,candidate):
        now=self._now(); mid=uuid.uuid4().hex
        expires_at=candidate.expires_at or self._default_expiry(candidate.memory_type)
        with self._lock,self._db:
            self._db.execute("INSERT INTO memories VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",(mid,user_id,candidate.memory_type.value,candidate.key,candidate.value,MemoryStatus.ACTIVE.value,candidate.source_type.value,candidate.sensitivity.value,candidate.importance,now,now,expires_at,None,1,1))
        return self.get(user_id,mid)
    def upsert(self,user_id,candidate):
        active=self.list_memories(user_id,True); same=[r for r in active if r.memory_type==candidate.memory_type and r.key==candidate.key]
        if same and same[0].value.strip()==candidate.value.strip(): return same[0]
        supersedes=same[0] if same else None
        if supersedes:
            with self._lock,self._db: self._db.execute("UPDATE memories SET status=? WHERE memory_id=? AND user_id=?",(MemoryStatus.SUPERSEDED.value,supersedes.memory_id,user_id))
        rec=self.create(user_id,candidate)
        if supersedes:
            with self._lock,self._db: self._db.execute("UPDATE memories SET supersedes_id=? WHERE memory_id=? AND user_id=?",(supersedes.memory_id,rec.memory_id,user_id))
            rec=self.get(user_id,rec.memory_id)
        return rec
    def _row(self,row):
        return MemoryRecord(row["memory_id"],row["user_id"],MemoryType(row["memory_type"]),row["key"],row["value"],MemoryStatus(row["status"]),SourceType(row["source_type"]),Sensitivity(row["sensitivity"]),row["importance"],row["created_at"],row["updated_at"],row["expires_at"],row["supersedes_id"],bool(row["confirmed"]),row["version"])
    def get(self,user_id,memory_id):
        with self._lock: row=self._db.execute("SELECT * FROM memories WHERE user_id=? AND memory_id=?",(user_id,memory_id)).fetchone()
        return self._row(row) if row else None
    def list_memories(self,user_id,active_only=True):
        q="SELECT * FROM memories WHERE user_id=?" + (" AND status=?" if active_only else "") + " ORDER BY updated_at DESC"
        args=(user_id,MemoryStatus.ACTIVE.value) if active_only else (user_id,)
        with self._lock: rows=self._db.execute(q,args).fetchall()
        return [self._row(r) for r in rows]
    def delete(self,user_id,memory_id):
        with self._lock,self._db: return self._db.execute("UPDATE memories SET status=? WHERE user_id=? AND memory_id=?",(MemoryStatus.DELETED.value,user_id,memory_id)).rowcount>0
    def delete_by_key(self,user_id,memory_type,key):
        with self._lock,self._db: return self._db.execute("UPDATE memories SET status=? WHERE user_id=? AND memory_type=? AND key=?",(MemoryStatus.DELETED.value,user_id,MemoryType(memory_type).value,key)).rowcount
    def delete_all(self,user_id):
        with self._lock,self._db: return self._db.execute("UPDATE memories SET status=? WHERE user_id=? AND status!=?",(MemoryStatus.DELETED.value,user_id,MemoryStatus.DELETED.value)).rowcount
    def expire_memories(self,now=None):
        now=now or self._now()
        with self._lock,self._db: return self._db.execute("UPDATE memories SET status=? WHERE status=? AND expires_at IS NOT NULL AND expires_at<=?",(MemoryStatus.EXPIRED.value,MemoryStatus.ACTIVE.value,now)).rowcount
    cleanup_expired=expire_memories
    # ---- Conversation summary storage (kept separate from stable memories) ----
    def get_summary(self,user_id,session_id):
        with self._lock: row=self._db.execute("SELECT summary,compressed_turn_count,created_at,updated_at FROM conversation_summaries WHERE user_id=? AND session_id=?",(user_id,session_id)).fetchone()
        if not row: return None
        return {"summary":row["summary"],"compressed_turn_count":row["compressed_turn_count"],"created_at":row["created_at"],"updated_at":row["updated_at"]}
    def upsert_summary(self,user_id,session_id,summary,compressed_turn_count=0):
        now=self._now()
        with self._lock,self._db:
            self._db.execute("INSERT INTO conversation_summaries VALUES(?,?,?,?,?,?) ON CONFLICT(user_id,session_id) DO UPDATE SET summary=excluded.summary,compressed_turn_count=excluded.compressed_turn_count,updated_at=excluded.updated_at",(user_id,session_id,summary,compressed_turn_count,now,now))
        return self.get_summary(user_id,session_id)
    def delete_summary(self,user_id,session_id):
        with self._lock,self._db: return self._db.execute("DELETE FROM conversation_summaries WHERE user_id=? AND session_id=?",(user_id,session_id)).rowcount>0
    def delete_summaries_for_user(self,user_id):
        with self._lock,self._db: return self._db.execute("DELETE FROM conversation_summaries WHERE user_id=?",(user_id,)).rowcount
    def close(self):
        with self._lock:
            self._db.close()
