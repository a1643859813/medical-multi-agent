from __future__ import annotations

import asyncio
from dataclasses import dataclass

from agent.model_client import ModelClientError

from .schemas import APIErrorResponse

_PUBLIC_ERRORS = {
    "VALIDATION_ERROR": (422, "请求格式不正确"),
    "SERVICE_NOT_READY": (503, "服务尚未就绪"),
    "REQUEST_TIMEOUT": (504, "请求处理超时，请稍后重试"),
    "MODEL_UNAVAILABLE": (503, "模型服务暂时不可用"),
    "VLM_NOT_CONFIGURED": (503, "多模态视觉模型尚未配置"),
    "VLM_UNAVAILABLE": (503, "多模态视觉服务暂时不可用"),
    "MEMORY_DISABLED": (503, "长期记忆服务尚未启用"),
    "MEMORY_FORBIDDEN": (403, "无权访问该用户的长期记忆数据"),
    "AUTH_FORBIDDEN": (403, "无权访问该用户的会话或数据"),
    "NOT_FOUND": (404, "未找到对应记录"),
    "SERVICE_BUSY": (503, "服务繁忙，请稍后重试"),
    "INTERNAL_ERROR": (500, "请求未能完成"),
}


class APIServiceError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        del message  # Public text is selected from the fixed allowlist below.
        super().__init__(code)
        self.status_code = status_code
        self.code = code


@dataclass(frozen=True)
class MappedAPIError:
    status_code: int
    body: APIErrorResponse


def error_response_for(exc: BaseException, request_id: str) -> MappedAPIError:
    if isinstance(exc, APIServiceError):
        if exc.code in _PUBLIC_ERRORS:
            status, message = _PUBLIC_ERRORS[exc.code]
            code = exc.code
        else:
            status, code, message = 500, "INTERNAL_ERROR", "请求未能完成"
    elif isinstance(exc, ModelClientError):
        status, message = _PUBLIC_ERRORS["MODEL_UNAVAILABLE"]
        code = "MODEL_UNAVAILABLE"
    elif isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        status, message = _PUBLIC_ERRORS["REQUEST_TIMEOUT"]
        code = "REQUEST_TIMEOUT"
    else:
        status, code, message = 500, "INTERNAL_ERROR", "请求未能完成"
    return MappedAPIError(
        status_code=status,
        body=APIErrorResponse(
            request_id=request_id,
            error={"code": code, "message": message},
        ),
    )
