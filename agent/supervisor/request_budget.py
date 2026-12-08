"""Thread-safe RequestBudget for the parallel supervisor.

Stage D redesign. The budget now tracks:

* ``max_agents`` — maximum number of *unique AgentGroups* allowed to
  be in flight at the same time. An AgentGroup is a per-Agent bucket
  (see ``parallel_executor.AgentGroup``). Two SubTasks for the same
  Agent share one slot.
* ``max_model_calls`` — maximum cumulative model-call cost. The
  planner pre-reserves ``planner_model_calls``; the remaining capacity
  is shared between every AgentGroup. Each AgentGroup declares its
  cost (sum of per-route static costs from
  ``contracts.model_call_cost_for_route``); the budget reserves the
  full declared cost when the group is acquired.
* ``total_deadline_seconds`` — wall-clock budget.

The two reservations (``agent-group slot + declared model-call cost``)
are performed atomically under a single ``RLock``.

Cancelled groups and tasks are tracked. The main thread polls
``is_group_cancelled`` and ``is_task_cancelled`` from worker callbacks
so late results can be detected and dropped before they reach the
Aggregator.
"""

from __future__ import annotations

import threading
from time import perf_counter


class RequestBudget:
    """Atomic per-request supervisor budget."""

    def __init__(
        self,
        max_agents: int,
        max_model_calls: int,
        total_deadline_seconds: float,
        planner_model_calls: int = 1,
    ) -> None:
        if max_agents <= 0:
            raise ValueError("max_agents must be a positive integer")
        if max_model_calls <= 0:
            raise ValueError("max_model_calls must be a positive integer")
        if total_deadline_seconds <= 0:
            raise ValueError("total_deadline_seconds must be a positive number")
        if planner_model_calls < 0:
            raise ValueError("planner_model_calls must be non-negative")
        self._lock = threading.RLock()
        self.max_agents = max_agents
        self.max_model_calls = max_model_calls
        self.total_deadline_seconds = total_deadline_seconds
        self.planner_model_calls = planner_model_calls
        self._started_at = perf_counter()
        # committed = already-finished work that consumed model calls.
        self._committed_model_calls = planner_model_calls
        # in_flight = currently running (reserved but not finished).
        self._in_flight_model_calls = 0
        self._in_flight_agent_groups = 0
        # ids for cancellation polling.
        self._cancelled_groups: set[str] = set()
        self._cancelled_tasks: set[str] = set()
        self._completed_groups: set[str] = set()
        self._completed_tasks: set[str] = set()
        self._failed_groups: set[str] = set()
        self._failed_tasks: set[str] = set()
        self._active_groups: set[str] = set()
        self._active_tasks: set[str] = set()
        # task_id → owning group_id, so cancel_group can mark
        # the tasks in that group as cancelled too.
        self._task_to_group: dict[str, str] = {}
        self._global_cancel = threading.Event()

    @property
    def started_at(self) -> float:
        return self._started_at

    def try_acquire_group(
        self, group_id: str, declared_model_call_cost: int
    ) -> bool:
        """Atomically reserve one agent slot + ``declared_model_call_cost``.

        Returns True only if the group can be admitted.
        """

        if not isinstance(group_id, str) or not group_id:
            return False
        if declared_model_call_cost < 0:
            return False
        with self._lock:
            if self._global_cancel.is_set():
                return False
            if group_id in self._cancelled_groups or group_id in self._active_groups:
                return False
            if self._deadline_exceeded_unlocked():
                return False
            if self._in_flight_agent_groups >= self.max_agents:
                return False
            if (
                self._committed_model_calls
                + self._in_flight_model_calls
                + declared_model_call_cost
            ) > self.max_model_calls:
                return False
            self._in_flight_agent_groups += 1
            self._in_flight_model_calls += declared_model_call_cost
            self._active_groups.add(group_id)
            return True

    def try_acquire_task(self, task_id: str, group_id: str | None = None) -> bool:
        """Mark a task as active within an already-reserved group.

        This is informational; the budget's model-call cost has
        already been reserved by ``try_acquire_group``. The task
        bookkeeping lets workers poll for per-task cancellation.
        ``group_id`` associates the task with its owning group so
        ``cancel_group`` can mark the task as cancelled too.
        """

        if not isinstance(task_id, str) or not task_id:
            return False
        with self._lock:
            if self._global_cancel.is_set():
                return False
            if task_id in self._cancelled_tasks or task_id in self._active_tasks:
                return False
            if group_id is not None and group_id in self._cancelled_groups:
                return False
            self._active_tasks.add(task_id)
            if group_id is not None:
                self._task_to_group[task_id] = group_id
            return True

    def release_group(
        self,
        group_id: str,
        declared_model_call_cost: int,
        success: bool,
    ) -> None:
        """Release a previously-acquired group slot."""
        with self._lock:
            if group_id not in self._active_groups:
                return
            self._in_flight_agent_groups = max(
                0, self._in_flight_agent_groups - 1
            )
            self._in_flight_model_calls = max(
                0, self._in_flight_model_calls - declared_model_call_cost
            )
            self._active_groups.discard(group_id)
            if success:
                self._committed_model_calls += declared_model_call_cost
                self._completed_groups.add(group_id)
            else:
                self._failed_groups.add(group_id)

    def release_task(self, task_id: str, success: bool) -> None:
        with self._lock:
            if task_id not in self._active_tasks:
                return
            self._active_tasks.discard(task_id)
            self._task_to_group.pop(task_id, None)
            if success:
                self._completed_tasks.add(task_id)
            else:
                self._failed_tasks.add(task_id)

    def cancel_all(self) -> None:
        with self._lock:
            self._global_cancel.set()

    def cancel_group(self, group_id: str) -> None:
        with self._lock:
            self._cancelled_groups.add(group_id)
            # Also mark every task that belongs to this group.
            for task_id, owner in list(self._task_to_group.items()):
                if owner == group_id:
                    self._cancelled_tasks.add(task_id)

    def cancel_task(self, task_id: str) -> None:
        with self._lock:
            self._cancelled_tasks.add(task_id)

    def is_cancelled(self) -> bool:
        return self._global_cancel.is_set()

    def is_group_cancelled(self, group_id: str) -> bool:
        with self._lock:
            return self._global_cancel.is_set() or group_id in self._cancelled_groups

    def is_task_cancelled(self, task_id: str) -> bool:
        with self._lock:
            if self._global_cancel.is_set():
                return True
            if task_id in self._cancelled_tasks:
                return True
            owner = self._task_to_group.get(task_id)
            if owner is not None and owner in self._cancelled_groups:
                return True
            return False

    def deadline_exceeded(self) -> bool:
        with self._lock:
            return self._deadline_exceeded_unlocked()

    def remaining_seconds(self) -> float:
        with self._lock:
            elapsed = perf_counter() - self._started_at
            return max(0.0, self.total_deadline_seconds - elapsed)

    def _deadline_exceeded_unlocked(self) -> bool:
        return perf_counter() - self._started_at > self.total_deadline_seconds

    def committed_model_calls(self) -> int:
        with self._lock:
            return self._committed_model_calls

    def in_flight_agent_groups(self) -> int:
        with self._lock:
            return self._in_flight_agent_groups

    def in_flight_model_calls(self) -> int:
        with self._lock:
            return self._in_flight_model_calls
