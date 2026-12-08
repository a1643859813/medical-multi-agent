"""Request-scoped, content-free timing instrumentation."""

from __future__ import annotations

from concurrent.futures import Executor, Future
from contextvars import ContextVar, copy_context
from contextlib import contextmanager
from threading import Lock
from time import perf_counter
from typing import Any, Callable, Iterator, TypeVar

from .schemas import StageTiming


STAGES = frozenset({
    "Safety", "Router", "Retrieval", "Skill", "LLM", "OutputGuard", "Supervisor"
})
STATUSES = frozenset({"ok", "error"})
T = TypeVar("T")


class StageTraceCollector:
    """Thread-safe accumulator shared by a request and its copied contexts."""

    def __init__(self, request_id: str) -> None:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be non-empty")
        self.request_id = request_id
        self._items: list[StageTiming] = []
        self._lock = Lock()

    def record(self, stage: str, latency_ms: float, status: str) -> None:
        try:
            timing = StageTiming(
                request_id=self.request_id,
                stage=stage,
                latency_ms=max(0.0, round(float(latency_ms), 3)),
                status=status,
            )
            with self._lock:
                self._items.append(timing)
        except Exception:
            # Observation failures must never affect the Agent request.
            return

    def snapshot(self) -> list[StageTiming]:
        with self._lock:
            return list(self._items)


_CURRENT_COLLECTOR: ContextVar[StageTraceCollector | None] = ContextVar(
    "medical_agent_stage_trace_collector", default=None
)


@contextmanager
def stage_trace_scope(collector: StageTraceCollector) -> Iterator[None]:
    token = _CURRENT_COLLECTOR.set(collector)
    try:
        yield
    finally:
        _CURRENT_COLLECTOR.reset(token)


@contextmanager
def measure_stage(stage: str) -> Iterator[None]:
    if stage not in STAGES:
        raise ValueError("unsupported trace stage")
    collector = _CURRENT_COLLECTOR.get()
    if collector is None:
        yield
        return

    started = perf_counter()
    status = "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        collector.record(stage, (perf_counter() - started) * 1000.0, status)


def submit_with_trace_context(
    executor: Executor,
    function: Callable[..., T],
    /,
    *args: Any,
    **kwargs: Any,
) -> Future[T]:
    """Submit the same callable with a copied context; scheduling is unchanged."""

    request_context = copy_context()
    return executor.submit(request_context.run, function, *args, **kwargs)


class MeasuredModelClient:
    """Transparent model-client adapter that records only call duration/status."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        repetition_penalty: float | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        with measure_stage("LLM"):
            kwargs: dict[str, Any] = {"tools": tools}
            if repetition_penalty is not None:
                kwargs["repetition_penalty"] = repetition_penalty
            if temperature is not None:
                kwargs["temperature"] = temperature
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            return self._client.chat(messages, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class MeasuredRetriever:
    """Transparent Retriever adapter; never inspects query or returned chunks."""

    def __init__(self, retriever: Any) -> None:
        self._retriever = retriever

    def retrieve(self, *args: Any, **kwargs: Any) -> Any:
        with measure_stage("Retrieval"):
            return self._retriever.retrieve(*args, **kwargs)

    def retrieve_with_status(self, *args: Any, **kwargs: Any) -> Any:
        """Time the path the RAG skills actually use.

        Retriever.retrieve delegates to the raw object's retrieve_with_status,
        so wrapping both here cannot double count: a single skill call reaches
        exactly one of these methods.
        """

        with measure_stage("Retrieval"):
            return self._retriever.retrieve_with_status(*args, **kwargs)

    def vector_candidates(self, *args: Any, **kwargs: Any) -> Any:
        with measure_stage("Retrieval"):
            return self._retriever.vector_candidates(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._retriever, name)
