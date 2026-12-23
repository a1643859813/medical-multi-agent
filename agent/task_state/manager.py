"""SQLite-backed lightweight Task State Machine for multi-turn clinical flows."""

from __future__ import annotations

import copy
import json
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from ..schemas import RouteType


class TaskState(str, Enum):
    IDLE = "IDLE"
    COLLECTING_SLOTS = "COLLECTING_SLOTS"
    SUSPENDED = "SUSPENDED"
    RESUMABLE = "RESUMABLE"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class TaskAction(str, Enum):
    NONE = "none"
    START_OR_UPDATE = "start_or_update"
    INTERRUPT_SUSPEND = "interrupt_suspend"
    RESUME_CONFIRMED = "resume_confirmed"
    CANCELLED_BY_USER = "cancelled_by_user"
    COMPLETED = "completed"
    EXPIRED_CLEARED = "expired_cleared"
    IDEMPOTENT_REPLAY = "idempotent_replay"


_SUBJECT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:我妈|我母亲|妈妈|老妈|母亲)"), "family:mother"),
    (re.compile(r"(?:我爸|我父亲|爸爸|老爸|父亲)"), "family:father"),
    (re.compile(r"(?:我孩子|小孩|宝宝|儿子|女儿|小朋友)"), "family:child"),
    (re.compile(r"(?:我爱人|我妻子|我老婆|我丈夫|我老公|配偶)"), "family:spouse"),
    (re.compile(r"(?:爷爷|奶奶|外公|外婆|家里老人|家中老人)"), "family:elder"),
)


def detect_health_subject(text: str) -> str:
    """Deterministically detect whether a message refers to ``self`` or a family member."""
    if not isinstance(text, str) or not text.strip():
        return "self"
    for pattern, subject_id in _SUBJECT_PATTERNS:
        if pattern.search(text):
            return subject_id
    return "self"


_EXPLICIT_SELF_RE = re.compile(
    r"(?:我自己|本人|我(?!妈|母亲|爸|父亲|孩子|儿子|女儿|爱人|妻子|老婆|丈夫|老公|爷爷|奶奶|外公|外婆))"
)


def has_explicit_subject_mention(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if detect_health_subject(text) != "self":
        return True
    return bool(_EXPLICIT_SELF_RE.search(text))
class SubjectDetector:
    @staticmethod
    def detect(text: str) -> str:
        return detect_health_subject(text)


_RESUME_CUES = (
    "继续刚才", "接着刚才", "恢复刚才", "继续问诊", "继续之前",
    "好的继续", "继续吧", "继续", "恢复任务", "回到刚才",
)
_CANCEL_CUES = (
    "取消", "算了", "不用了", "不问了", "放弃", "结束问诊", "不用继续", "别继续了",
)

_SLOT_EXTRACTORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("symptom", re.compile(r"(头痛|头晕|发热|发烧|咳嗽|胸闷|腹痛|恶心|呕吐|皮疹|乏力|心悸|咽痛|失眠)")),
    ("duration", re.compile(r"(\d+\s*(?:天|小时|周|个月|年)|昨天|前天|今天开始|持续[一二三四五六七八九十\d]+[天小时周月])")),
    ("severity", re.compile(r"(轻微|轻度|中度|重度|剧烈|越来越重|加重|隐隐作痛|高烧\d+(?:\.\d+)?[℃度]?)")),
)
REQUIRED_TRIAGE_SLOTS: tuple[str, ...] = ("symptom", "duration", "severity")
_SLOT_ROUTES: frozenset[RouteType] = frozenset({
    RouteType.SYMPTOM_COLLECTION,
    RouteType.RISK_TRIAGE,
})


def extract_task_slots(text: str) -> dict[str, str]:
    slots: dict[str, str] = {}
    if not isinstance(text, str):
        return slots
    for key, pat in _SLOT_EXTRACTORS:
        m = pat.search(text)
        if m:
            slots[key] = m.group(1)
    return slots


@dataclass
class TaskStateRecord:
    user_id: str
    session_id: str
    subject_id: str
    state: TaskState = TaskState.IDLE
    task_type: str = ""
    slots: dict[str, Any] = field(default_factory=dict)
    pending_stack: list[dict[str, Any]] = field(default_factory=list)
    version: int = 1
    updated_at: str = ""
    expires_at: str | None = None
    last_request_id: str = ""
    last_response_answer: str = ""


@dataclass
class TaskTransitionResult:
    action: TaskAction
    record: TaskStateRecord
    resumed_context: str | None = None
    resume_prompt: str | None = None
    idempotent_answer: str | None = None


class TaskStateManager:
    """Thread-safe SQLite store and state machine for multi-turn clinical tasks."""

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        default_ttl_seconds: int = 1800,
        project_root: str | Path | None = None,
    ) -> None:
        if not isinstance(db_path, str) or not db_path.strip():
            raise ValueError("db_path must be a non-empty string")
        if default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be positive")
        if db_path != ":memory:":
            candidate = Path(db_path)
            if ".." in candidate.parts:
                raise ValueError("task state db_path must not traverse parent directories")
            if not candidate.is_absolute() and project_root is not None:
                from project_paths import resolve_project_path
                candidate = resolve_project_path(candidate, project_root=project_root)
            candidate.parent.mkdir(parents=True, exist_ok=True)
            db_path = str(candidate)
        self.db_path = db_path
        self.default_ttl_seconds = int(default_ttl_seconds)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        with self._db:
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS task_states(
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    slots_json TEXT NOT NULL,
                    pending_stack_json TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT,
                    last_request_id TEXT NOT NULL,
                    last_response_answer TEXT NOT NULL,
                    PRIMARY KEY (user_id, session_id, subject_id)
                )"""
            )

    @staticmethod
    def _now(now: datetime | None = None) -> datetime:
        return now or datetime.now(timezone.utc)

    def _row_to_record(self, row: sqlite3.Row) -> TaskStateRecord:
        return TaskStateRecord(
            user_id=row["user_id"],
            session_id=row["session_id"],
            subject_id=row["subject_id"],
            state=TaskState(row["state"]),
            task_type=row["task_type"],
            slots=json.loads(row["slots_json"] or "{}"),
            pending_stack=json.loads(row["pending_stack_json"] or "[]"),
            version=int(row["version"]),
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
            last_request_id=row["last_request_id"],
            last_response_answer=row["last_response_answer"],
        )

    def get(
        self,
        user_id: str,
        session_id: str,
        subject_id: str = "self",
        *,
        now: datetime | None = None,
    ) -> TaskStateRecord:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM task_states WHERE user_id=? AND session_id=? AND subject_id=?",
                (user_id, session_id, subject_id),
            ).fetchone()
            if not row:
                return TaskStateRecord(
                    user_id=user_id,
                    session_id=session_id,
                    subject_id=subject_id,
                    state=TaskState.IDLE,
                    version=0,
                    updated_at=self._now(now).isoformat(),
                )
            rec = self._row_to_record(row)
            if self._is_expired(rec, now=now):
                rec = self._expire_record(rec, now=now)
            return rec

    def _is_expired(self, rec: TaskStateRecord, *, now: datetime | None = None) -> bool:
        if rec.state not in (TaskState.COLLECTING_SLOTS, TaskState.SUSPENDED, TaskState.RESUMABLE):
            return False
        if not rec.expires_at:
            return False
        try:
            exp = datetime.fromisoformat(rec.expires_at)
        except ValueError:
            return False
        return self._now(now) >= exp

    def _expire_record(self, rec: TaskStateRecord, *, now: datetime | None = None) -> TaskStateRecord:
        ts = self._now(now).isoformat()
        updated = TaskStateRecord(
            user_id=rec.user_id,
            session_id=rec.session_id,
            subject_id=rec.subject_id,
            state=TaskState.IDLE,
            task_type="",
            slots={},
            pending_stack=[],
            version=rec.version + 1,
            updated_at=ts,
            expires_at=None,
            last_request_id=rec.last_request_id,
            last_response_answer=rec.last_response_answer,
        )
        self._save(updated)
        return updated

    def _save(self, rec: TaskStateRecord) -> None:
        with self._lock, self._db:
            self._db.execute(
                """INSERT INTO task_states VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(user_id, session_id, subject_id) DO UPDATE SET
                     state=excluded.state,
                     task_type=excluded.task_type,
                     slots_json=excluded.slots_json,
                     pending_stack_json=excluded.pending_stack_json,
                     version=excluded.version,
                     updated_at=excluded.updated_at,
                     expires_at=excluded.expires_at,
                     last_request_id=excluded.last_request_id,
                     last_response_answer=excluded.last_response_answer""",
                (
                    rec.user_id,
                    rec.session_id,
                    rec.subject_id,
                    rec.state.value,
                    rec.task_type,
                    json.dumps(rec.slots, ensure_ascii=False),
                    json.dumps(rec.pending_stack, ensure_ascii=False),
                    rec.version,
                    rec.updated_at,
                    rec.expires_at,
                    rec.last_request_id,
                    rec.last_response_answer,
                ),
            )

    def cleanup_expired(self, *, now: datetime | None = None) -> int:
        ts = self._now(now).isoformat()
        with self._lock, self._db:
            cur = self._db.execute(
                """UPDATE task_states
                   SET state=?, task_type='', slots_json='{}', pending_stack_json='[]',
                       version=version+1, updated_at=?, expires_at=NULL
                   WHERE state IN (?,?,?) AND expires_at IS NOT NULL AND expires_at<=?""",
                (
                    TaskState.IDLE.value,
                    ts,
                    TaskState.COLLECTING_SLOTS.value,
                    TaskState.SUSPENDED.value,
                    TaskState.RESUMABLE.value,
                    ts,
                ),
            )
            return cur.rowcount

    def record_response(
        self,
        user_id: str,
        session_id: str,
        subject_id: str,
        request_id: str,
        answer: str,
    ) -> None:
        if not request_id:
            return
        with self._lock, self._db:
            self._db.execute(
                "UPDATE task_states SET last_request_id=?, last_response_answer=? "
                "WHERE user_id=? AND session_id=? AND subject_id=?",
                (request_id, answer, user_id, session_id, subject_id),
            )

    @staticmethod
    def _is_cancel_intent(text: str) -> bool:
        t = text.strip()
        return any(cue in t for cue in _CANCEL_CUES) and len(t) <= 30

    @staticmethod
    def _is_resume_intent(text: str) -> bool:
        t = text.strip()
        return any(cue in t for cue in _RESUME_CUES) and len(t) <= 30

    def _find_latest_active_subject(
        self,
        user_id: str,
        session_id: str,
        *,
        now: datetime | None = None,
    ) -> str | None:
        with self._lock:
            rows = self._db.execute(
                """SELECT * FROM task_states
                   WHERE user_id=? AND session_id=? AND state IN (?,?,?)
                   ORDER BY updated_at DESC, version DESC""",
                (
                    user_id,
                    session_id,
                    TaskState.COLLECTING_SLOTS.value,
                    TaskState.SUSPENDED.value,
                    TaskState.RESUMABLE.value,
                ),
            ).fetchall()
            for row in rows:
                rec = self._row_to_record(row)
                if not self._is_expired(rec, now=now):
                    return rec.subject_id
        return None

    def process_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: str,
        route: RouteType,
        request_id: str = "",
        subject_id: str | None = None,
        now: datetime | None = None,
    ) -> TaskTransitionResult:
        """Advance the lightweight task state machine for one non-emergency turn."""
        current_time = self._now(now)
        ts = current_time.isoformat()
        exp = (current_time + timedelta(seconds=self.default_ttl_seconds)).isoformat()

        with self._lock:
            if subject_id is not None:
                active_subject = subject_id
            elif has_explicit_subject_mention(user_message):
                active_subject = detect_health_subject(user_message)
            else:
                # Subject omitted (e.g. "继续刚才", "取消", or side question like "布洛芬副作用"):
                # bind to the most recently active non-expired task in this session if one exists.
                active_subject = (
                    self._find_latest_active_subject(user_id, session_id, now=current_time)
                    or "self"
                )
            rec = self.get(user_id, session_id, active_subject, now=current_time)

            # 1. Duplicate request_id idempotency check
            if request_id and rec.last_request_id == request_id:
                return TaskTransitionResult(
                    action=TaskAction.IDEMPOTENT_REPLAY,
                    record=copy.deepcopy(rec),
                    idempotent_answer=rec.last_response_answer or None,
                )

            # 2. Explicit user cancel (never auto-resume afterwards)
            if rec.state in (TaskState.COLLECTING_SLOTS, TaskState.SUSPENDED, TaskState.RESUMABLE) and self._is_cancel_intent(user_message):
                cancelled = TaskStateRecord(
                    user_id=user_id,
                    session_id=session_id,
                    subject_id=active_subject,
                    state=TaskState.CANCELLED,
                    task_type=rec.task_type,
                    slots={},
                    pending_stack=[],
                    version=rec.version + 1,
                    updated_at=ts,
                    expires_at=None,
                    last_request_id=request_id,
                )
                self._save(cancelled)
                return TaskTransitionResult(action=TaskAction.CANCELLED_BY_USER, record=cancelled)

            # 3. Explicit user confirmation to resume a RESUMABLE task
            if rec.state is TaskState.RESUMABLE and self._is_resume_intent(user_message):
                stack = list(rec.pending_stack)
                restored = stack.pop() if stack else {"task_type": rec.task_type, "slots": dict(rec.slots)}
                merged_slots = dict(restored.get("slots") or {})
                merged_slots.update(extract_task_slots(user_message))
                done = all(k in merged_slots for k in REQUIRED_TRIAGE_SLOTS)
                next_state = TaskState.COMPLETED if done else TaskState.COLLECTING_SLOTS
                resumed = TaskStateRecord(
                    user_id=user_id,
                    session_id=session_id,
                    subject_id=active_subject,
                    state=next_state,
                    task_type=str(restored.get("task_type") or rec.task_type or "symptom_collection"),
                    slots=merged_slots,
                    pending_stack=stack,
                    version=rec.version + 1,
                    updated_at=ts,
                    expires_at=None if done else exp,
                    last_request_id=request_id,
                )
                self._save(resumed)
                ctx = f"已恢复之前挂起的症状收集任务（主体：{active_subject}，已记录槽位：{json.dumps(merged_slots, ensure_ascii=False)}）。"
                return TaskTransitionResult(
                    action=TaskAction.RESUME_CONFIRMED,
                    record=resumed,
                    resumed_context=ctx,
                )

            # 4. Active slot-collecting task interrupted by a side question (e.g. medication / QA / guideline)
            if rec.state in (TaskState.COLLECTING_SLOTS, TaskState.RESUMABLE) and route not in _SLOT_ROUTES:
                stack = list(rec.pending_stack)
                if rec.state is TaskState.COLLECTING_SLOTS:
                    # Push active task onto pending stack (SUSPENDED -> RESUMABLE after side answer)
                    stack.append({
                        "task_type": rec.task_type,
                        "slots": dict(rec.slots),
                    })
                # Transition through SUSPENDED -> RESUMABLE while preserving original stack
                resumable = TaskStateRecord(
                    user_id=user_id,
                    session_id=session_id,
                    subject_id=active_subject,
                    state=TaskState.RESUMABLE,
                    task_type=rec.task_type,
                    slots=dict(rec.slots),
                    pending_stack=stack,
                    version=rec.version + 1,
                    updated_at=ts,
                    expires_at=exp,
                    last_request_id=request_id,
                )
                self._save(resumable)
                prompt = "如需继续刚才未完成的症状整理，可回复“继续”；如需结束，请回复“取消”。"
                return TaskTransitionResult(
                    action=TaskAction.INTERRUPT_SUSPEND,
                    record=resumable,
                    resume_prompt=prompt,
                )

            # 5. Start or advance a slot-collecting task
            if route in _SLOT_ROUTES:
                # Never auto-resume CANCELLED or COMPLETED tasks: start fresh!
                base_slots = (
                    dict(rec.slots)
                    if rec.state is TaskState.COLLECTING_SLOTS
                    else {}
                )
                new_slots = extract_task_slots(user_message)
                base_slots.update(new_slots)
                done = all(k in base_slots for k in REQUIRED_TRIAGE_SLOTS)
                next_state = TaskState.COMPLETED if done else TaskState.COLLECTING_SLOTS
                updated = TaskStateRecord(
                    user_id=user_id,
                    session_id=session_id,
                    subject_id=active_subject,
                    state=next_state,
                    task_type=route.value,
                    slots=base_slots,
                    pending_stack=[] if done else list(rec.pending_stack),
                    version=rec.version + 1,
                    updated_at=ts,
                    expires_at=None if done else exp,
                    last_request_id=request_id,
                )
                self._save(updated)
                return TaskTransitionResult(
                    action=TaskAction.COMPLETED if done else TaskAction.START_OR_UPDATE,
                    record=updated,
                )

            # 6. Idle / non-slot turn
            return TaskTransitionResult(action=TaskAction.NONE, record=rec)

    def close(self) -> None:
        with self._lock:
            self._db.close()
