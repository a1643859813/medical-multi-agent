from __future__ import annotations

import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.model_client import ModelClientError
from agent.schemas import AgentResponse, RiskLevel, RouteType, TraceInfo
from app.config import AppSettings
from app.main import create_app


class FakeOrchestrator:
    def __init__(self, *, answer="普通回答", error=None, wait_event=None):
        self.answer = answer
        self.error = error
        self.wait_event = wait_event
        self.started = threading.Event()
        self.finished = threading.Event()
        self.calls = []

    def handle(self, user_id, session_id, user_message, request_id=None):
        self.started.set()
        self.calls.append((user_id, session_id, user_message, request_id))
        try:
            if self.wait_event is not None:
                self.wait_event.wait(timeout=3)
            if self.error is not None:
                raise self.error
            trace = TraceInfo(request_id=request_id or "internal-id")
            trace.events.extend(["PRIVATE_TRACE_MARKER", "PROMPT_SECRET"])
            trace.error_type = "PrivateErrorType"
            return AgentResponse(
                answer=self.answer,
                session_id=session_id,
                route=RouteType.MEDICAL_QA,
                risk_level=RiskLevel.LOW,
                disclaimer="仅供健康知识参考。",
                follow_up_questions=["还想了解什么？"],
                trace=trace,
            )
        finally:
            self.finished.set()


def test_health_ready_and_chat_reuse_request_id_and_hide_trace_data():
    orchestrator = FakeOrchestrator()
    runtime_factory_calls = []

    def should_not_build_runtime(settings):
        runtime_factory_calls.append(settings)
        raise AssertionError("injected orchestrator should bypass runtime construction")

    with TestClient(create_app(
        orchestrator=orchestrator,
        runtime_factory=should_not_build_runtime,
        settings=AppSettings(),
    )) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        response = client.post("/v1/chat", json={
            "message": "  什么是高血压？ ", "user_id": " user-1 ", "session_id": " session-1 "
        })

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json() == {"ready": True, "rag_initialized": False}
    assert response.status_code == 200
    request_id = response.headers["X-Request-ID"]
    assert response.json()["request_id"] == request_id
    assert orchestrator.calls == [("user-1", "session-1", "什么是高血压？", request_id)]
    assert set(response.json()) == {
        "request_id", "answer", "route", "risk_level", "disclaimer", "follow_up_questions"
    }
    serialized = response.text
    for secret in ("PRIVATE_TRACE_MARKER", "PROMPT_SECRET", "PrivateErrorType", "trace"):
        assert secret not in serialized
    assert runtime_factory_calls == []


def test_extra_control_fields_return_redacted_validation_envelope():
    with TestClient(create_app(orchestrator=FakeOrchestrator())) as client:
        response = client.post("/v1/chat", json={
            "message": "问题", "user_id": "u", "session_id": "s",
            "route": "risk_triage", "tool_args": {"secret": "must-not-leak"},
        })

    assert response.status_code == 422
    assert response.headers["X-Request-ID"] == response.json()["request_id"]
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "must-not-leak" not in response.text
    assert "risk_triage" not in response.text


def test_business_safety_fallback_is_a_normal_success_response():
    safe_answer = "可能存在紧急风险，请立即寻求线下帮助。"
    with TestClient(create_app(orchestrator=FakeOrchestrator(answer=safe_answer))) as client:
        response = client.post("/v1/chat", json={
            "message": "胸痛", "user_id": "u", "session_id": "s"
        })
    assert response.status_code == 200
    assert response.json()["answer"] == safe_answer


def test_model_and_internal_errors_are_sanitized():
    for exception, expected_status, expected_code, secret in (
        (ModelClientError("provider secret"), 503, "MODEL_UNAVAILABLE", "provider secret"),
        (RuntimeError("traceback with secret"), 500, "INTERNAL_ERROR", "traceback with secret"),
    ):
        with TestClient(
            create_app(orchestrator=FakeOrchestrator(error=exception)),
            raise_server_exceptions=False,
        ) as client:
            response = client.post("/v1/chat", json={
                "message": "问题", "user_id": "u", "session_id": "s"
            })
        assert response.status_code == expected_status
        assert response.headers["X-Request-ID"] == response.json()["request_id"]
        assert response.json()["error"]["code"] == expected_code
        assert secret not in response.text


def test_startup_failure_keeps_health_but_not_ready_and_chat_are_sanitized():
    def fail_startup(settings):
        raise RuntimeError("local path and credential must not leak")

    with TestClient(create_app(runtime_factory=fail_startup)) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        chat = client.post("/v1/chat", json={
            "message": "问题", "user_id": "u", "session_id": "s"
        })

    assert health.status_code == 200
    assert ready.status_code == 503
    assert chat.status_code == 503
    assert ready.json()["error"]["code"] == "SERVICE_NOT_READY"
    assert chat.json()["error"]["code"] == "SERVICE_NOT_READY"
    assert "credential" not in ready.text + chat.text


def test_invalid_environment_keeps_health_available(monkeypatch):
    monkeypatch.setenv("APP_PORT", "not-a-port")

    with TestClient(create_app()) as client:
        health = client.get("/health")
        ready = client.get("/ready")

    assert health.status_code == 200
    assert ready.status_code == 503
    assert ready.json()["error"]["code"] == "SERVICE_NOT_READY"
    assert "not-a-port" not in ready.text


def test_timeout_abandons_waiting_but_worker_remains_bounded_until_it_finishes():
    release_worker = threading.Event()
    orchestrator = FakeOrchestrator(wait_event=release_worker)
    settings = AppSettings(max_concurrency=1, request_timeout_seconds=0.1)

    with TestClient(create_app(orchestrator=orchestrator, settings=settings)) as client:
        timed_out = client.post("/v1/chat", json={
            "message": "问题", "user_id": "u", "session_id": "s"
        })
        assert orchestrator.started.wait(timeout=1)
        busy = client.post("/v1/chat", json={
            "message": "第二个问题", "user_id": "u", "session_id": "s"
        })
        assert orchestrator.finished.is_set() is False
        release_worker.set()
        assert orchestrator.finished.wait(timeout=2)
        recovered = client.post("/v1/chat", json={
            "message": "第三个问题", "user_id": "u", "session_id": "s"
        })

    assert timed_out.status_code == 504
    assert busy.status_code == 503
    assert busy.json()["error"]["code"] == "SERVICE_BUSY"
    assert recovered.status_code == 200


def test_runtime_memory_store_is_closed_on_shutdown():
    orchestrator = FakeOrchestrator()
    store = SimpleNamespace(closed=False)
    store.close = lambda: setattr(store, "closed", True)
    runtime = SimpleNamespace(
        orchestrator=orchestrator,
        rag_initialized=False,
        config_loaded=True,
        ready=True,
        harness_runtime=SimpleNamespace(memory_service=SimpleNamespace(store=store)),
    )

    with TestClient(create_app(runtime_factory=lambda settings: runtime)):
        assert store.closed is False

    assert store.closed is True
