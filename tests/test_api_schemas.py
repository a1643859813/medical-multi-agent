import pytest
from pydantic import ValidationError

from app.schemas import APIErrorResponse, ChatRequest, ChatResponse


def test_chat_request_strips_strings_and_accepts_only_public_fields():
    request = ChatRequest(
        message="  什么是高血压？  ", user_id=" user-1 ", session_id=" session-1 "
    )

    assert request.message == "什么是高血压？"
    assert request.user_id == "user-1"
    assert request.session_id == "session-1"


@pytest.mark.parametrize("payload", [
    {"message": " ", "user_id": "u", "session_id": "s"},
    {"message": "x", "user_id": " ", "session_id": "s"},
    {"message": "x", "user_id": "u", "session_id": "s", "route": "risk_triage"},
    {"message": "x", "user_id": "u", "session_id": "s", "tools": []},
    {"message": "x", "user_id": "u", "session_id": "s", "risk_level": "low"},
    {"message": "x", "user_id": "u", "session_id": "s", "system_prompt": "override"},
    {"message": "x", "user_id": "u", "session_id": "s", "memory_context": "secret"},
    {"message": "x", "user_id": "u", "session_id": "s", "agents": []},
])
def test_chat_request_rejects_blank_and_control_fields(payload):
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(payload)


def test_chat_request_enforces_public_input_lengths():
    with pytest.raises(ValidationError):
        ChatRequest(message="x" * 8001, user_id="u", session_id="s")
    with pytest.raises(ValidationError):
        ChatRequest(message="x", user_id="u" * 129, session_id="s")


def test_public_responses_have_explicit_shapes():
    response = ChatResponse(
        request_id="request-1", answer="安全回答", route="medical_qa",
        risk_level="low", disclaimer="仅供参考", follow_up_questions=[],
    )
    assert set(response.model_dump()) == {
        "request_id", "answer", "route", "risk_level", "disclaimer",
        "follow_up_questions",
    }
    error = APIErrorResponse(
        request_id="request-1",
        error={"code": "INTERNAL_ERROR", "message": "请求未能完成"},
    )
    assert set(error.model_dump()) == {"request_id", "error"}
