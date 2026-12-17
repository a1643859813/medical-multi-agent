from __future__ import annotations

import base64
import binascii
from typing import Any, Literal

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


MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_IMAGE_BASE64_CHARS = 5_600_000


class MultimodalChatRequest(_StrictModel):
    message: str = Field(max_length=8000)
    user_id: str = Field(max_length=128)
    session_id: str = Field(max_length=128)
    image_base64: str = Field(max_length=MAX_IMAGE_BASE64_CHARS)
    image_mime: Literal["image/png", "image/jpeg", "image/webp"]

    @field_validator("message", "user_id", "session_id", mode="before")
    @classmethod
    def normalize_nonblank_string(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("must be a string")
        normalized = value.strip()
        if not normalized:
            raise ValueError("must not be blank")
        return normalized

    @field_validator("image_base64", mode="before")
    @classmethod
    def validate_image_base64(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("image_base64 must be a string")
        normalized = value.strip()
        if not normalized:
            raise ValueError("image_base64 must not be blank")
        if len(normalized) > MAX_IMAGE_BASE64_CHARS:
            raise ValueError("image exceeds 4MB limit")
        try:
            raw = base64.b64decode(normalized, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image_base64 must be valid base64") from exc
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("decoded image size out of allowed bounds")
        return normalized


class MultimodalChatResponse(_StrictModel):
    request_id: str
    answer: str
    route: str
    risk_level: str
    disclaimer: str
    follow_up_questions: list[str]
    visual_extraction: dict[str, Any]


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


class MemoryConsentResponse(_StrictModel):
    user_id: str
    memory_enabled: bool
    allow_profile: bool
    allow_health_context: bool
    allow_goals: bool
    allow_episodes: bool


class MemoryConsentUpdateRequest(_StrictModel):
    user_id: str = Field(max_length=128)
    memory_enabled: bool | None = None
    allow_profile: bool | None = None
    allow_health_context: bool | None = None
    allow_goals: bool | None = None
    allow_episodes: bool | None = None

    @field_validator("user_id", mode="before")
    @classmethod
    def normalize_uid(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("user_id must be a non-blank string")
        return value.strip()


class MemoryRecordItem(_StrictModel):
    memory_id: str
    memory_type: str
    key: str
    value: str
    source_type: str
    sensitivity: str
    status: str
    updated_at: str = ""


class MemoryListResponse(_StrictModel):
    user_id: str
    memory_enabled: bool
    records: list[MemoryRecordItem]


class MemoryDeleteResponse(_StrictModel):
    user_id: str
    deleted: bool
