from __future__ import annotations

from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4
from typing import Any, Callable

import json
import anyio
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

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
    MemoryConsentResponse,
    MemoryConsentUpdateRequest,
    MemoryDeleteResponse,
    MemoryListResponse,
    MemoryRecordItem,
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
    memory_auth_verifier: Callable[[Request, str], bool] | None = None,
    auth_verifier: Callable[[Request, str], bool] | None = None,
    require_auth_for_memory: bool = False,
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

    def _verify_user_ownership(request: Request, target_user_id: str) -> None:
        verifier = auth_verifier or memory_auth_verifier
        if verifier is not None and not verifier(request, target_user_id):
            raise APIServiceError(403, "AUTH_FORBIDDEN", "无权访问该用户的会话或数据")

    @application.post("/v1/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        if not request.app.state.ready or request.app.state.orchestrator is None:
            raise APIServiceError(503, "SERVICE_NOT_READY", "服务尚未就绪")
        _verify_user_ownership(request, payload.user_id)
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
        _verify_user_ownership(request, payload.user_id)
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

    @application.post("/v1/chat/stream")
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        if not request.app.state.ready or request.app.state.orchestrator is None:
            raise APIServiceError(503, "SERVICE_NOT_READY", "服务尚未就绪")
        _verify_user_ownership(request, payload.user_id)
        gate = request.app.state.admission_gate
        if gate is None:
            raise APIServiceError(503, "SERVICE_NOT_READY", "服务尚未就绪")
        lease = gate.try_acquire()
        if lease is None:
            raise APIServiceError(503, "SERVICE_BUSY", "服务繁忙，请稍后重试")

        req_id = _request_id(request)

        def _sse(event: str, data: dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        def invoke() -> AgentResponse | None:
            if not lease.try_start():
                return None
            try:
                return request.app.state.orchestrator.handle(
                    user_id=payload.user_id,
                    session_id=payload.session_id,
                    user_message=payload.message,
                    request_id=req_id,
                )
            finally:
                lease.release_from_worker()

        async def event_generator():
            try:
                yield _sse("stage", {"stage": "safety", "label": "前置安全闸检查中"})
                yield _sse("stage", {"stage": "orchestrate", "label": "路由与多 Agent 推理中"})
                with anyio.fail_after(request.app.state.settings.request_timeout_seconds):
                    result = await anyio.to_thread.run_sync(
                        invoke,
                        abandon_on_cancel=True,
                        limiter=request.app.state.thread_limiter,
                    )
                if result is None:
                    yield _sse("error", {"code": "SERVICE_BUSY", "message": "服务繁忙，请稍后重试", "request_id": req_id})
                    return
                pub = _public_chat_response(result, req_id)
                yield _sse(
                    "stage",
                    {
                        "stage": "guard",
                        "label": "出口安全防护校验完成",
                        "route": pub.route,
                        "risk_level": pub.risk_level,
                    },
                )
                # Stream guarded answer in compact chunks so unsafe tokens never leak before OutputGuard.
                text = pub.answer
                chunk_size = 18
                for start in range(0, len(text), chunk_size):
                    yield _sse("delta", {"text": text[start : start + chunk_size]})
                yield _sse("done", pub.model_dump())
            except TimeoutError:
                yield _sse("error", {"code": "REQUEST_TIMEOUT", "message": "请求处理超时，请稍后重试", "request_id": req_id})
            except Exception:
                yield _sse("error", {"code": "INTERNAL_ERROR", "message": "请求未能完成", "request_id": req_id})
            finally:
                lease.release_if_not_started()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Request-ID": req_id,
            },
        )

    def _require_memory_service(request: Request, target_user_id: str | None = None):
        orch = getattr(request.app.state, "orchestrator", None)
        svc = getattr(orch, "memory_service", None)
        if svc is None:
            raise APIServiceError(503, "MEMORY_DISABLED", "长期记忆服务尚未启用")
        verifier = memory_auth_verifier or auth_verifier
        if require_auth_for_memory and verifier is None:
            raise APIServiceError(403, "MEMORY_FORBIDDEN", "未配置身份归属校验，长期记忆接口已安全关闭")
        if verifier is not None and target_user_id is not None:
            if not verifier(request, target_user_id):
                raise APIServiceError(403, "MEMORY_FORBIDDEN", "无权访问该用户的长期记忆数据")
        return svc

    @application.get("/v1/memory/consent", response_model=MemoryConsentResponse)
    async def get_memory_consent(
        request: Request,
        user_id: str = Query(..., min_length=1, max_length=128),
    ) -> MemoryConsentResponse:
        uid = user_id.strip()
        svc = _require_memory_service(request, uid)
        profile = svc.get_consent(uid)
        return MemoryConsentResponse(
            user_id=profile.user_id,
            memory_enabled=bool(profile.memory_enabled),
            allow_profile=bool(profile.allow_profile),
            allow_health_context=bool(profile.allow_health_context),
            allow_goals=bool(profile.allow_goals),
            allow_episodes=bool(profile.allow_episodes),
        )

    def _purge_orchestrator_session_context(request: Request, uid: str) -> None:
        orch = getattr(request.app.state, "orchestrator", None)
        purge = getattr(orch, "purge_user_session_context", None)
        if callable(purge):
            purge(uid)

    @application.put("/v1/memory/consent", response_model=MemoryConsentResponse)
    async def update_memory_consent(
        payload: MemoryConsentUpdateRequest,
        request: Request,
    ) -> MemoryConsentResponse:
        svc = _require_memory_service(request, payload.user_id)
        updates = {
            k: v
            for k, v in (
                ("memory_enabled", payload.memory_enabled),
                ("allow_profile", payload.allow_profile),
                ("allow_health_context", payload.allow_health_context),
                ("allow_goals", payload.allow_goals),
                ("allow_episodes", payload.allow_episodes),
            )
            if v is not None
        }
        profile = svc.update_consent(payload.user_id, **updates)
        if not profile.memory_enabled or not profile.allow_health_context:
            _purge_orchestrator_session_context(request, payload.user_id)
        return MemoryConsentResponse(
            user_id=profile.user_id,
            memory_enabled=bool(profile.memory_enabled),
            allow_profile=bool(profile.allow_profile),
            allow_health_context=bool(profile.allow_health_context),
            allow_goals=bool(profile.allow_goals),
            allow_episodes=bool(profile.allow_episodes),
        )

    @application.get("/v1/memory", response_model=MemoryListResponse)
    async def list_user_memories(
        request: Request,
        user_id: str = Query(..., min_length=1, max_length=128),
    ) -> MemoryListResponse:
        uid = user_id.strip()
        svc = _require_memory_service(request, uid)
        profile = svc.get_consent(uid)
        if not profile.memory_enabled:
            return MemoryListResponse(user_id=uid, memory_enabled=False, records=[])
        rows = (
            svc.list_authorized_memories(uid)
            if hasattr(svc, "list_authorized_memories")
            else svc.list_memories(uid)
        )
        items = [
            MemoryRecordItem(
                memory_id=r.memory_id,
                memory_type=r.memory_type.value,
                key=r.key,
                value=r.value,
                source_type=r.source_type.value,
                sensitivity=r.sensitivity.value,
                status=r.status.value,
                updated_at=str(r.updated_at or ""),
            )
            for r in rows
            if getattr(r.status, "value", "") == "active"
        ]
        return MemoryListResponse(user_id=uid, memory_enabled=True, records=items)

    @application.delete("/v1/memory/{memory_id}", response_model=MemoryDeleteResponse)
    async def delete_user_memory(
        memory_id: str,
        request: Request,
        user_id: str = Query(..., min_length=1, max_length=128),
    ) -> MemoryDeleteResponse:
        uid = user_id.strip()
        svc = _require_memory_service(request, uid)
        deleted = bool(svc.delete(uid, memory_id))
        if deleted:
            svc.delete_summaries_for_user(uid)
            _purge_orchestrator_session_context(request, uid)
        return MemoryDeleteResponse(user_id=uid, deleted=deleted)

    @application.delete("/v1/memory", response_model=MemoryDeleteResponse)
    async def delete_all_user_memories(
        request: Request,
        user_id: str = Query(..., min_length=1, max_length=128),
    ) -> MemoryDeleteResponse:
        uid = user_id.strip()
        svc = _require_memory_service(request, uid)
        svc.delete_all(uid)
        svc.delete_summaries_for_user(uid)
        _purge_orchestrator_session_context(request, uid)
        return MemoryDeleteResponse(user_id=uid, deleted=True)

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
    task_mgr = getattr(orchestrator, "task_state_manager", None)
    close_ts = getattr(task_mgr, "close", None)
    if callable(close_ts):
        try:
            close_ts()
        except Exception:
            pass


app = create_app()
