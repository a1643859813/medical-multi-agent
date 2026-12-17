from __future__ import annotations

from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4
from typing import Any, Callable

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from agent.multimodal import MultimodalMedicalPipeline, VLMClientError
from agent.schemas import AgentResponse

from .config import AppSettings, Settings
from .dependencies import AdmissionGate
from .errors import APIServiceError, error_response_for
from .observability import configure_logging, log_event
from .runtime import create_application_runtime
from .schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    MultimodalChatRequest,
    MultimodalChatResponse,
    ReadinessResponse,
)


def create_app(
    *,
    orchestrator: Any | None = None,
    runtime_factory: Callable[[AppSettings | Settings], Any] = create_application_runtime,
    settings: AppSettings | Settings | None = None,
    vlm_client: Any | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.runtime = None
        application.state.orchestrator = None
        application.state.vlm_client = None
        application.state.ready = False
        application.state.rag_initialized = False
        application.state.settings = None
        application.state.admission_gate = None
        application.state.thread_limiter = None
        configure_logging("INFO")
        log_event("runtime.startup_started")
        try:
            active_settings = settings or Settings.from_env()
            configure_logging(active_settings.log_level)
            application.state.settings = active_settings
            application.state.admission_gate = AdmissionGate(
                active_settings.max_concurrency
            )
            application.state.thread_limiter = anyio.CapacityLimiter(
                active_settings.max_concurrency
            )
            if orchestrator is not None:
                application.state.runtime = None
                application.state.orchestrator = orchestrator
                application.state.vlm_client = vlm_client
                application.state.ready = True
                log_event("runtime.ready", rag_initialized=False)
            else:
                runtime = runtime_factory(active_settings)
                application.state.runtime = runtime
                application.state.orchestrator = getattr(runtime, "orchestrator", None)
                application.state.vlm_client = (
                    vlm_client
                    if vlm_client is not None
                    else getattr(runtime, "vlm_client", None)
                )
                application.state.rag_initialized = bool(
                    getattr(runtime, "rag_initialized", False)
                )
                application.state.ready = _runtime_is_ready(runtime)
                if application.state.ready:
                    log_event(
                        "runtime.ready",
                        rag_initialized=application.state.rag_initialized,
                    )
                else:
                    log_event(
                        "runtime.initialization_failed",
                        error_code="RUNTIME_NOT_READY",
                    )
        except Exception:
            # Construction errors are retained only as a readiness bit. Never
            # expose the original exception, path, or credentials to clients.
            application.state.ready = False
            log_event(
                "runtime.initialization_failed",
                error_code="RUNTIME_INITIALIZATION_FAILED",
            )
        try:
            yield
        finally:
            _close_runtime_memory(
                application.state.runtime,
                application.state.orchestrator,
            )

    application = FastAPI(
        title="Medical Agent API",
        version="1.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def add_request_id(request: Request, call_next):
        started = perf_counter()
        request.state.request_id = uuid4().hex
        request.state.error_code = None
        log_event(
            "http.request.started",
            request_id=request.state.request_id,
            method=request.method,
        )
        try:
            response = await call_next(request)
        except Exception as exc:
            response = _error_response(exc, _request_id(request), request)
        route = _route_template(request)
        response.headers["X-Request-ID"] = request.state.request_id
        log_event(
            "http.request.completed",
            request_id=request.state.request_id,
            method=request.method,
            route=route,
            status_code=response.status_code,
            duration_ms=max(0.0, (perf_counter() - started) * 1000.0),
            error_code=getattr(request.state, "error_code", None),
        )
        return response

    @application.exception_handler(RequestValidationError)
    async def request_validation_error(request: Request, exc: RequestValidationError):
        return _error_response(
            APIServiceError(422, "VALIDATION_ERROR", "请求格式不正确"),
            _request_id(request),
            request,
        )

    @application.exception_handler(APIServiceError)
    async def service_error(request: Request, exc: APIServiceError):
        return _error_response(exc, _request_id(request), request)

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        return _error_response(exc, _request_id(request), request)

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.get("/ready", response_model=ReadinessResponse)
    async def readiness(request: Request) -> ReadinessResponse:
        if not request.app.state.ready:
            raise APIServiceError(503, "SERVICE_NOT_READY", "服务尚未就绪")
        return ReadinessResponse(
            ready=True,
            rag_initialized=request.app.state.rag_initialized,
        )

    @application.post("/v1/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        if not request.app.state.ready or request.app.state.orchestrator is None:
            raise APIServiceError(503, "SERVICE_NOT_READY", "服务尚未就绪")
        gate = request.app.state.admission_gate
        if gate is None:
            raise APIServiceError(503, "SERVICE_NOT_READY", "服务尚未就绪")
        lease = gate.try_acquire()
        if lease is None:
            raise APIServiceError(503, "SERVICE_BUSY", "服务繁忙，请稍后重试")

        def invoke() -> AgentResponse | None:
            if not lease.try_start():
                return None
            try:
                return request.app.state.orchestrator.handle(
                    user_id=payload.user_id,
                    session_id=payload.session_id,
                    user_message=payload.message,
                    request_id=_request_id(request),
                )
            finally:
                lease.release_from_worker()

        try:
            with anyio.fail_after(request.app.state.settings.request_timeout_seconds):
                result = await anyio.to_thread.run_sync(
                    invoke,
                    abandon_on_cancel=True,
                    limiter=request.app.state.thread_limiter,
                )
            if result is None:
                raise APIServiceError(503, "SERVICE_BUSY", "服务繁忙，请稍后重试")
            public_response = _public_chat_response(result, _request_id(request))
            for timing in result.trace.stage_timings:
                try:
                    log_event(
                        "stage_complete",
                        request_id=timing.request_id,
                        stage=timing.stage,
                        latency_ms=timing.latency_ms,
                        status=timing.status,
                    )
                except (AttributeError, TypeError, ValueError):
                    # A malformed optional trace must not alter the API result.
                    continue
            return public_response
        except TimeoutError as exc:
            raise APIServiceError(
                504, "REQUEST_TIMEOUT", "请求处理超时，请稍后重试"
            ) from exc
        finally:
            # If cancellation happened before the sync function began, the
            # lease is released here. A started worker owns the lease until it
            # actually exits, even after the HTTP caller has timed out.
            lease.release_if_not_started()

    @application.post("/v1/chat/multimodal", response_model=MultimodalChatResponse)
    async def chat_multimodal(
        payload: MultimodalChatRequest,
        request: Request,
    ) -> MultimodalChatResponse:
        if not request.app.state.ready or request.app.state.orchestrator is None:
            raise APIServiceError(503, "SERVICE_NOT_READY", "服务尚未就绪")
        active_vlm = getattr(request.app.state, "vlm_client", None)
        if active_vlm is None:
            raise APIServiceError(
                503,
                "VLM_NOT_CONFIGURED",
                "多模态视觉模型尚未配置，请设置 VLM_API_KEY 或切换到离线演示。",
            )
        gate = request.app.state.admission_gate
        if gate is None:
            raise APIServiceError(503, "SERVICE_NOT_READY", "服务尚未就绪")
        lease = gate.try_acquire()
        if lease is None:
            raise APIServiceError(503, "SERVICE_BUSY", "服务繁忙，请稍后重试")

        pipeline = MultimodalMedicalPipeline(active_vlm, request.app.state.orchestrator)

        def invoke():
            if not lease.try_start():
                return None
            try:
                return pipeline.handle(
                    user_id=payload.user_id,
                    session_id=payload.session_id,
                    user_message=payload.message,
                    image_base64=payload.image_base64,
                    image_mime=payload.image_mime,
                    request_id=_request_id(request),
                )
            finally:
                lease.release_from_worker()

        try:
            with anyio.fail_after(request.app.state.settings.request_timeout_seconds):
                mm_result = await anyio.to_thread.run_sync(
                    invoke,
                    abandon_on_cancel=True,
                    limiter=request.app.state.thread_limiter,
                )
            if mm_result is None:
                raise APIServiceError(503, "SERVICE_BUSY", "服务繁忙，请稍后重试")
            resp = mm_result.agent_response
            return MultimodalChatResponse(
                request_id=_request_id(request),
                answer=resp.answer,
                route=resp.route.value,
                risk_level=resp.risk_level.value,
                disclaimer=resp.disclaimer,
                follow_up_questions=list(resp.follow_up_questions),
                visual_extraction=mm_result.assessment.to_public_dict(),
            )
        except VLMClientError as exc:
            raise APIServiceError(503, "VLM_UNAVAILABLE", exc.public_message) from exc
        except TimeoutError as exc:
            raise APIServiceError(
                504, "REQUEST_TIMEOUT", "多模态请求处理超时，请稍后重试"
            ) from exc
        finally:
            lease.release_if_not_started()

    return application


def _runtime_is_ready(runtime: Any) -> bool:
    ready = getattr(runtime, "ready", None)
    if isinstance(ready, bool):
        return ready
    return bool(
        getattr(runtime, "config_loaded", False)
        and getattr(runtime, "orchestrator", None) is not None
    )


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "")


def _public_chat_response(result: AgentResponse, request_id: str) -> ChatResponse:
    if not isinstance(result, AgentResponse):
        raise TypeError("orchestrator returned an invalid response")
    return ChatResponse(
        request_id=request_id,
        answer=result.answer,
        route=result.route.value,
        risk_level=result.risk_level.value,
        disclaimer=result.disclaimer,
        follow_up_questions=list(result.follow_up_questions),
    )


def _route_template(request: Request) -> str | None:
    route = request.scope.get("route")
    template = getattr(route, "path", None)
    return template if isinstance(template, str) else None


def _error_response(
    exc: BaseException,
    request_id: str,
    request: Request | None = None,
) -> JSONResponse:
    mapped = error_response_for(exc, request_id)
    if request is not None:
        request.state.error_code = mapped.body.error.code
    return JSONResponse(
        status_code=mapped.status_code,
        content=mapped.body.model_dump(),
    )


def _close_runtime_memory(runtime: Any, orchestrator: Any = None) -> None:
    orchestrator = orchestrator or getattr(runtime, "orchestrator", None)
    memory_service = getattr(orchestrator, "memory_service", None)
    if memory_service is None:
        harness = getattr(runtime, "harness_runtime", None)
        memory_service = getattr(harness, "memory_service", None)
    store = getattr(memory_service, "store", None)
    close = getattr(store, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


app = create_app()
