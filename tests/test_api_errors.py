from agent.model_client import ModelClientError
from app.errors import APIServiceError, error_response_for


def test_model_error_is_mapped_to_safe_public_error():
    error = error_response_for(ModelClientError("private detail", RuntimeError("secret")), "rid")
    assert error.status_code == 503
    assert error.body.model_dump() == {
        "request_id": "rid",
        "error": {"code": "MODEL_UNAVAILABLE", "message": "模型服务暂时不可用"},
    }
    assert "private detail" not in str(error.body.model_dump())
    assert "secret" not in str(error.body.model_dump())


def test_timeout_and_unknown_errors_are_redacted():
    timeout = error_response_for(TimeoutError("private timeout"), "rid")
    internal = error_response_for(RuntimeError("private traceback"), "rid")
    assert (timeout.status_code, timeout.body.error.code) == (504, "REQUEST_TIMEOUT")
    assert (internal.status_code, internal.body.error.code) == (500, "INTERNAL_ERROR")
    assert "private" not in str(timeout.body.model_dump())
    assert "private" not in str(internal.body.model_dump())


def test_known_service_error_keeps_only_stable_contract():
    error = error_response_for(
        APIServiceError(503, "SERVICE_NOT_READY", "private path detail"), "rid"
    )
    assert error.status_code == 503
    assert error.body.error.message == "服务尚未就绪"
    assert "private path detail" not in str(error.body.model_dump())


def test_unknown_service_error_code_falls_back_to_fixed_internal_error():
    error = error_response_for(
        APIServiceError(500, "CUSTOM_SECRET_CODE", "private credential"), "rid"
    )
    assert error.status_code == 500
    assert error.body.error.code == "INTERNAL_ERROR"
    assert error.body.error.message == "请求未能完成"
    assert "private credential" not in str(error.body.model_dump())
