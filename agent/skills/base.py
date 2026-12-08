"""Shared interface implemented by medical Agent skills."""

from __future__ import annotations

from typing import Any, Protocol

from ..schemas import MessageRole, SkillRequest, SkillResponse


MEMORY_SYSTEM_NOTICE = (
    "\u4ee5\u4e0b\u5185\u5bb9\u4e3a\u7528\u6237\u8fc7\u53bb\u660e\u786e\u6388\u6743\u4fdd\u5b58\u7684\u5386\u53f2\u81ea\u8ff0\u6216\u504f\u597d\uff0c\u4ec5\u4f5c\u4e3a\u4e0a\u4e0b\u6587\uff0c\u4e0d\u4ee3\u8868\u533b\u5b66\u9a8c\u8bc1\u3002"
    "\u4e0d\u5f97\u636e\u6b64\u786e\u8ba4\u8bca\u65ad\u3001\u964d\u4f4e\u5f53\u524d\u98ce\u9669\u6216\u66ff\u4ee3\u5f53\u524d\u533b\u5b66\u8bc1\u636e\u3002"
)

def build_memory_system_message(memory_context: str | None) -> dict[str, Any] | None:
    if not memory_context or not memory_context.strip():
        return None
    return {"role": MessageRole.SYSTEM.value, "content": MEMORY_SYSTEM_NOTICE + "\n" + memory_context}

class BaseSkill(Protocol):
    name: str

    def run(self, request: SkillRequest) -> SkillResponse:
        ...


def build_model_messages(
    system_prompt: str,
    request: SkillRequest,
) -> list[dict[str, Any]]:
    """Build one system/history/current-user message sequence."""

    if not isinstance(request, SkillRequest):
        raise TypeError("request must be SkillRequest")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system_prompt must be a non-empty string")

    messages: list[dict[str, Any]] = [
        {"role": MessageRole.SYSTEM.value, "content": system_prompt}
    ]
    memory_message = build_memory_system_message(request.memory_context)
    if memory_message:
        messages.append(memory_message)
    messages.extend(
        {"role": message.role.value, "content": message.content}
        for message in request.conversation_history
    )
    messages.append(
        {"role": MessageRole.USER.value, "content": request.user_message}
    )
    return messages


def safe_skill_metadata(model_client: object, request: SkillRequest) -> dict[str, Any]:
    """Return deliberately small metadata without conversation content."""

    return {
        "backend": type(model_client).__name__,
        "history_used": bool(request.conversation_history),
    }
