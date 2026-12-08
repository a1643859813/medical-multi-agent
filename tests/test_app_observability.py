from __future__ import annotations

import json

from fastapi.testclient import TestClient

from agent.schemas import AgentResponse, RiskLevel, RouteType, StageTiming, TraceInfo
from app.config import AppSettings
from app.main import create_app
from app.observability import configure_logging, log_event


class _FakeOrchestrator:
    def __init__(self, answer: str = "模型回答哨兵") -> None:
        self.answer = answer
        self.calls = []

    def handle(self, user_id, session_id, user_message, request_id=None):
        self.calls.append((user_id, session_id, user_message, request_id))
        trace = TraceInfo(request_id=request_id or "internal-id")
        trace.events.append("PRIVATE_TRACE_SENTINEL")
        return AgentResponse(
            answer=self.answer,
            session_id=session_id,
            route=RouteType.MEDICAL_QA,
            risk_level=RiskLevel.LOW,
            trace=trace,
        )


def _json_log_records(stderr: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in stderr.splitlines() if line.strip()]


def test_request_logs_are_structured_correlated_and_exclude_payloads(capsys):
    prompt = "用户文本敏感哨兵"
    answer = "模型答案敏感哨兵"
    orchestrator = _FakeOrchestrator(answer)

    with TestClient(create_app(
        orchestrator=orchestrator,
        settings=AppSettings(),
    )) as client:
        response = client.post("/v1/chat", json={
            "message": prompt,
            "user_id": "user-1",
            "session_id": "session-1",
        })

    stderr = capsys.readouterr().err
    records = _json_log_records(stderr)
    request_id = response.headers["X-Request-ID"]
    completed = [item for item in records if item.get("event") == "http.request.completed"]

    assert response.status_code == 200
    assert len(completed) == 1
    assert completed[0]["request_id"] == request_id
    assert completed[0]["method"] == "POST"
    assert completed[0]["route"] == "/v1/chat"
    assert completed[0]["status_code"] == 200
    assert isinstance(completed[0]["duration_ms"], (int, float))
    assert prompt not in stderr
    assert answer not in stderr
    assert "PRIVATE_TRACE_SENTINEL" not in stderr
    assert "user-1" not in stderr
    assert "session-1" not in stderr
    assert all(
        set(item).issubset({
            "timestamp", "level", "event", "request_id", "method", "route",
            "status_code", "duration_ms", "error_code", "rag_initialized",
        })
        for item in records
    )


def test_startup_failure_log_omits_exception_message_and_keeps_health_available(capsys):
    secret = "LOCAL_PATH_AND_API_KEY_SENTINEL"

    def fail_runtime(settings):
        raise RuntimeError(secret)

    with TestClient(create_app(runtime_factory=fail_runtime)) as client:
        health = client.get("/health")
        ready = client.get("/ready")

    stderr = capsys.readouterr().err
    records = _json_log_records(stderr)
    failures = [
        item for item in records
        if item.get("event") == "runtime.initialization_failed"
    ]

    assert health.status_code == 200
    assert ready.status_code == 503
    assert len(failures) == 1
    assert failures[0]["error_code"] == "RUNTIME_INITIALIZATION_FAILED"
    assert failures[0]["level"] == "ERROR"
    assert secret not in stderr


def test_invalid_log_level_keeps_startup_diagnostic_safe(monkeypatch, capsys):
    monkeypatch.setenv("APP_LOG_LEVEL", "TRACE")

    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503

    records = _json_log_records(capsys.readouterr().err)
    failures = [
        item for item in records
        if item.get("event") == "runtime.initialization_failed"
    ]
    assert len(failures) == 1
    assert failures[0]["error_code"] == "RUNTIME_INITIALIZATION_FAILED"


def test_request_error_log_uses_fixed_error_code_without_query_or_body(capsys):
    secret = "VALIDATION_BODY_SECRET"
    with TestClient(create_app(orchestrator=_FakeOrchestrator())) as client:
        response = client.post("/v1/chat?patient=QUERY_SECRET", json={
            "message": secret,
            "user_id": "u",
            "session_id": "s",
            "unexpected": "EXTRA_FIELD_SECRET",
        })

    stderr = capsys.readouterr().err
    records = _json_log_records(stderr)
    completed = [item for item in records if item.get("event") == "http.request.completed"]

    assert response.status_code == 422
    assert len(completed) == 1
    assert completed[0]["status_code"] == 422
    assert completed[0]["error_code"] == "VALIDATION_ERROR"
    assert completed[0]["level"] == "WARNING"
    for marker in (secret, "QUERY_SECRET", "EXTRA_FIELD_SECRET"):
        assert marker not in stderr


def test_repeated_lifespans_do_not_duplicate_each_request_event(capsys):
    for index in range(2):
        with TestClient(create_app(
            orchestrator=_FakeOrchestrator(),
            settings=AppSettings(),
        )) as client:
            assert client.get("/health").status_code == 200

    records = _json_log_records(capsys.readouterr().err)
    completed = [item for item in records if item.get("event") == "http.request.completed"]
    assert len(completed) == 2
    assert len({item["request_id"] for item in completed}) == 2


def test_stage_complete_logs_only_allowlisted_observability_fields(capsys):
    configure_logging("INFO")
    log_event(
        "stage_complete",
        request_id="safe-request-id",
        stage="LLM",
        latency_ms=12.5,
        status="ok",
    )

    stderr = capsys.readouterr().err
    records = _json_log_records(stderr)
    assert len(records) == 1
    assert records[0]["event"] == "stage_complete"
    assert records[0]["request_id"] == "safe-request-id"
    assert records[0]["stage"] == "LLM"
    assert records[0]["latency_ms"] == 12.5
    assert records[0]["status"] == "ok"
    assert set(records[0]) == {
        "timestamp", "level", "event", "request_id", "stage", "latency_ms", "status"
    }

    for marker in ("query", "answer", "prompt", "memory", "rag正文", "tool参数", "secret"):
        assert marker not in stderr


def test_stage_complete_rejects_unbounded_stage_and_status_values():
    import pytest

    with pytest.raises(ValueError):
        log_event(
            "stage_complete", request_id="r", stage="private query", latency_ms=1, status="ok"
        )
    with pytest.raises(ValueError):
        log_event(
            "stage_complete", request_id="r", stage="LLM", latency_ms=1, status="query text"
        )
    with pytest.raises(ValueError):
        log_event(
            "stage_complete", request_id="r", stage="LLM", latency_ms=float("nan"), status="ok"
        )


def test_api_emits_stage_trace_without_exposing_trace_or_payload(capsys):
    prompt = "PRIVATE_MEDICAL_QUERY_SENTINEL"
    answer = "PRIVATE_MEDICAL_ANSWER_SENTINEL"
    orchestrator = _FakeOrchestrator(answer)
    original_handle = orchestrator.handle

    def handle_with_stage(*args, **kwargs):
        response = original_handle(*args, **kwargs)
        response.trace.stage_timings.append(StageTiming(
            request_id=kwargs["request_id"],
            stage="LLM",
            latency_ms=8.25,
            status="ok",
        ))
        return response

    orchestrator.handle = handle_with_stage
    with TestClient(create_app(
        orchestrator=orchestrator,
        settings=AppSettings(),
    )) as client:
        response = client.post("/v1/chat", json={
            "message": prompt,
            "user_id": "user-1",
            "session_id": "session-1",
        })

    stderr = capsys.readouterr().err
    records = _json_log_records(stderr)
    stage_records = [item for item in records if item.get("event") == "stage_complete"]
    assert response.status_code == 200
    assert len(stage_records) == 1
    assert stage_records[0] == {
        "timestamp": stage_records[0]["timestamp"],
        "level": "INFO",
        "event": "stage_complete",
        "request_id": response.headers["X-Request-ID"],
        "stage": "LLM",
        "latency_ms": 8.25,
        "status": "ok",
    }
    assert "PRIVATE_TRACE_SENTINEL" not in response.text
    assert '"stage"' not in response.text
    for marker in (prompt, answer, "user-1", "session-1", "PRIVATE_TRACE_SENTINEL"):
        assert marker not in stderr
