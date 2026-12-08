from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ChatRequest(_StrictModel):
    message: str = Field(max_length=8000)
    user_id: str = Field(max_length=128)
    session_id: str = Field(max_length=128)

    @field_validator("message", "user_id", "session_id", mode="before")
    @classmethod
    def normalize_nonblank_string(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("must be a string")
        normalized = value.strip()
        if not normalized:
            raise ValueError("must not be blank")
        return normalized


class ChatResponse(_StrictModel):
    request_id: str
    answer: str
    route: str
    risk_level: str
    disclaimer: str
    follow_up_questions: list[str]


class ErrorDetail(_StrictModel):
    code: str
    message: str


class APIErrorResponse(_StrictModel):
    request_id: str
    error: ErrorDetail


class HealthResponse(_StrictModel):
    status: Literal["ok"] = "ok"


class ReadinessResponse(_StrictModel):
    ready: bool
    rag_initialized: bool
