from __future__ import annotations

from threading import Lock


class AdmissionGate:
    """Non-queueing service admission limit retained through worker completion."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._active = 0
        self._lock = Lock()

    def try_acquire(self) -> "WorkerLease | None":
        with self._lock:
            if self._active >= self.capacity:
                return None
            self._active += 1
        return WorkerLease(self)

    def _release(self) -> None:
        with self._lock:
            if self._active <= 0:
                raise RuntimeError("admission gate release without acquisition")
            self._active -= 1


class WorkerLease:
    """One request slot, released by the worker if it outlives its caller."""

    def __init__(self, gate: AdmissionGate) -> None:
        self._gate = gate
        self._lock = Lock()
        self._started = False
        self._released = False

    def try_start(self) -> bool:
        with self._lock:
            if self._released:
                return False
            self._started = True
            return True

    def release_if_not_started(self) -> None:
        release = False
        with self._lock:
            if not self._started and not self._released:
                self._released = True
                release = True
        if release:
            self._gate._release()

    def release_from_worker(self) -> None:
        release = False
        with self._lock:
            if not self._released:
                self._released = True
                release = True
        if release:
            self._gate._release()
