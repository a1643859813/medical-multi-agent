"""Lightweight multi-turn Task State Machine for clinical consultation flows.

Design scope (explicitly NOT a full execution-graph checkpoint):
- Persists lightweight task/slot state per ``(user_id, session_id, subject_id)``
  in SQLite with optimistic version numbers, TTL expiration, and duplicate
  ``request_id`` idempotency.
- Supports temporary side-question interruptions (``SUSPENDED`` -> ``RESUMABLE``),
  explicit user-confirmed resume, explicit user cancel, and expiry cleanup.
- Emergency/high-risk safety alerts ALWAYS preempt state transitions upstream
  in ``MedicalAgentOrchestrator``.
"""

from __future__ import annotations

from .manager import (
    SubjectDetector,
    TaskAction,
    TaskState,
    TaskStateManager,
    TaskStateRecord,
    TaskTransitionResult,
    detect_health_subject,
)

__all__ = [
    "SubjectDetector",
    "TaskAction",
    "TaskState",
    "TaskStateManager",
    "TaskStateRecord",
    "TaskTransitionResult",
    "detect_health_subject",
]
