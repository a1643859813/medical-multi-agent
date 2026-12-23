from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Mapping
from urllib.parse import urlsplit

from project_paths import PROJECT_ROOT


class SettingsError(ValueError):
    """Raised when an application environment setting is invalid."""


_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


@dataclass(frozen=True)
class AppSettings:
    host: str = "127.0.0.1"
    port: int = 8080
    max_concurrency: int = 2
    request_timeout_seconds: float = 45.0
    model_base_url: str = "http://127.0.0.1:8000/v1"
    model_name: str = "glm4-med-30000"
    model_api_key: str | None = None
    rag_index_path: str | None = None
    rag_cache_path: str | None = None
    rag_cache_only: bool = False
    rag_retrieval_mode: str = "dense"
    rag_rrf_k: int = 60
    task_state_enabled: bool = False
    task_state_db_path: str | None = None
    task_state_ttl_seconds: int = 1800
    icd10_data_path: str | None = None
    session_store_backend: str = "memory"
    session_db_path: str | None = None
    summary_threshold_turns: int | None = None
    project_root: Path = PROJECT_ROOT
    log_level: str = "INFO"
    reranker_enabled: bool = False
    reranker_model_path: str | None = None
    reranker_candidate_k: int = 20
    reranker_batch_size: int = 16
    reranker_max_length: int | None = None
    reranker_device: str = "cpu"
    reranker_torch_threads: int | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AppSettings":
        values = os.environ if env is None else env
        host, port = cls.server_address_from_env(values)
        max_concurrency = _integer(values, "APP_MAX_CONCURRENCY", 2)
        if not 1 <= max_concurrency <= 32:
            raise SettingsError("APP_MAX_CONCURRENCY is out of range")
        timeout_raw = values.get("APP_REQUEST_TIMEOUT_SECONDS", "45")
        try:
            timeout = float(timeout_raw)
        except (TypeError, ValueError) as exc:
            raise SettingsError("APP_REQUEST_TIMEOUT_SECONDS must be numeric") from exc
        if not math.isfinite(timeout) or not 0.1 <= timeout <= 600:
            raise SettingsError("APP_REQUEST_TIMEOUT_SECONDS is out of range")

        log_level = values.get("APP_LOG_LEVEL", "INFO").strip().upper()
        if log_level not in _LOG_LEVELS:
            raise SettingsError("APP_LOG_LEVEL is invalid")

        model_base_url = values.get("MODEL_BASE_URL", "http://127.0.0.1:8000/v1").strip()
        parsed_url = urlsplit(model_base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise SettingsError("MODEL_BASE_URL must be an HTTP(S) URL")
        model_name = values.get("MODEL_NAME", "glm4-med-30000").strip()
        if not model_name:
            raise SettingsError("MODEL_NAME must not be blank")
        model_api_key = values.get("MODEL_API_KEY") or None
        rag_index_path = values.get("RAG_INDEX_PATH")
        if rag_index_path is not None:
            rag_index_path = rag_index_path.strip()
            if not rag_index_path:
                raise SettingsError("RAG_INDEX_PATH must not be blank")
        rag_cache_path = values.get("RAG_CACHE_PATH")
        if rag_cache_path is not None:
            rag_cache_path = rag_cache_path.strip()
            if not rag_cache_path:
                raise SettingsError("RAG_CACHE_PATH must not be blank")
        rag_cache_only = _boolean(values, "RAG_CACHE_ONLY", False)
        rag_retrieval_mode = values.get("RAG_RETRIEVAL_MODE", "dense").strip().lower()
        if rag_retrieval_mode not in {"dense", "bm25", "hybrid"}:
            raise SettingsError("RAG_RETRIEVAL_MODE must be 'dense', 'bm25', or 'hybrid'")
        rag_rrf_k = _integer(values, "RAG_RRF_K", 60)
        if rag_rrf_k <= 0:
            raise SettingsError("RAG_RRF_K must be a positive integer")
        task_state_enabled = _boolean(values, "TASK_STATE_ENABLED", False)
        task_state_db_path = values.get("TASK_STATE_DB_PATH")
        if task_state_db_path is not None:
            task_state_db_path = task_state_db_path.strip() or None
        task_state_ttl_seconds = _integer(values, "TASK_STATE_TTL_SECONDS", 1800)
        if task_state_ttl_seconds <= 0:
            raise SettingsError("TASK_STATE_TTL_SECONDS must be a positive integer")
        icd10_data_path = values.get("ICD10_DATA_PATH")
        if icd10_data_path is not None:
            icd10_data_path = icd10_data_path.strip()
            if not icd10_data_path:
                raise SettingsError("ICD10_DATA_PATH must not be blank")
        session_store_backend = values.get("SESSION_STORE_BACKEND", "memory").strip().lower()
        if session_store_backend not in {"memory", "sqlite"}:
            raise SettingsError("SESSION_STORE_BACKEND must be 'memory' or 'sqlite'")
        session_db_path = values.get("SESSION_DB_PATH")
        if session_db_path is not None:
            session_db_path = session_db_path.strip()
            if not session_db_path:
                raise SettingsError("SESSION_DB_PATH must not be blank")
        if session_store_backend == "sqlite" and session_db_path is None:
            raise SettingsError("SESSION_DB_PATH is required when SESSION_STORE_BACKEND is sqlite")
        summary_threshold_turns = None
        if values.get("SUMMARY_THRESHOLD_TURNS"):
            summary_threshold_turns = _integer(values, "SUMMARY_THRESHOLD_TURNS", 0)
            if summary_threshold_turns <= 0:
                raise SettingsError("SUMMARY_THRESHOLD_TURNS must be a positive integer")
        reranker_enabled = _boolean(values, "RERANKER_ENABLED", False)
        reranker_model_path = values.get("RERANKER_MODEL_PATH", "")
        if not isinstance(reranker_model_path, str):
            raise SettingsError("RERANKER_MODEL_PATH must be a string")
        reranker_model_path = reranker_model_path.strip() or None

        reranker_candidate_k = _integer(values, "RERANKER_CANDIDATE_K", 20)
        if reranker_candidate_k <= 0:
            raise SettingsError("RERANKER_CANDIDATE_K must be a positive integer")
        reranker_batch_size = _integer(values, "RERANKER_BATCH_SIZE", 16)
        if reranker_batch_size <= 0:
            raise SettingsError("RERANKER_BATCH_SIZE must be a positive integer")
        reranker_max_length = _integer_optional(values, "RERANKER_MAX_LENGTH")
        if reranker_max_length is not None and reranker_max_length <= 0:
            raise SettingsError("RERANKER_MAX_LENGTH must be a positive integer")
        reranker_device = values.get("RERANKER_DEVICE", "cpu").strip().lower()
        if reranker_device not in {"cpu"}:
            raise SettingsError("RERANKER_DEVICE must be 'cpu'")
        reranker_torch_threads = _integer_optional(values, "RERANKER_TORCH_THREADS")
        if reranker_torch_threads is not None and reranker_torch_threads <= 0:
            raise SettingsError("RERANKER_TORCH_THREADS must be a positive integer")

        return cls(
            host=host,
            port=port,
            max_concurrency=max_concurrency,
            request_timeout_seconds=timeout,
            model_base_url=model_base_url,
            model_name=model_name,
            model_api_key=model_api_key,
            rag_index_path=rag_index_path,
            rag_cache_path=rag_cache_path,
            rag_cache_only=rag_cache_only,
            rag_retrieval_mode=rag_retrieval_mode,
            rag_rrf_k=rag_rrf_k,
            task_state_enabled=task_state_enabled,
            task_state_db_path=task_state_db_path,
            task_state_ttl_seconds=task_state_ttl_seconds,
            icd10_data_path=icd10_data_path,
            session_store_backend=session_store_backend,
            session_db_path=session_db_path,
            summary_threshold_turns=summary_threshold_turns,
            log_level=log_level,
            reranker_enabled=reranker_enabled,
            reranker_model_path=reranker_model_path,
            reranker_candidate_k=reranker_candidate_k,
            reranker_batch_size=reranker_batch_size,
            reranker_max_length=reranker_max_length,
            reranker_device=reranker_device,
            reranker_torch_threads=reranker_torch_threads,
        )

    @staticmethod
    def server_address_from_env(
        env: Mapping[str, str] | None = None,
    ) -> tuple[str, int]:
        values = os.environ if env is None else env
        host = values.get("APP_HOST", "127.0.0.1").strip()
        if not host:
            raise SettingsError("APP_HOST must not be blank")
        port = _integer(values, "APP_PORT", 8080)
        if not 1 <= port <= 65535:
            raise SettingsError("APP_PORT is out of range")
        return host, port


@dataclass(frozen=True)
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 8080
    max_concurrency: int = 2
    request_timeout_seconds: float = 45.0


@dataclass(frozen=True)
class ModelSettings:
    base_url: str = "http://127.0.0.1:8000/v1"
    name: str = "glm4-med-30000"
    api_key: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class RAGSettings:
    index_path: str | None = None
    cache_path: str | None = None
    cache_only: bool = False
    retrieval_mode: str = "dense"
    rrf_k: int = 60
    reranker_enabled: bool = False
    reranker_model_path: str | None = None
    reranker_candidate_k: int = 20
    reranker_batch_size: int = 16
    reranker_max_length: int | None = None
    reranker_device: str = "cpu"
    reranker_torch_threads: int | None = None


@dataclass(frozen=True)
class TaskStateSettings:
    """Optional multi-turn task state machine configuration."""

    enabled: bool = False
    db_path: str | None = None
    ttl_seconds: int = 1800


@dataclass(frozen=True)
class MemorySettings:
    """Operational memory override; policy remains owned by Harness YAML."""

    db_path_override: str | None = None


@dataclass(frozen=True)
class SessionSettings:
    """Short-term conversation store selection; defaults to in-memory."""

    backend: str = "memory"
    db_path: str | None = None
    summary_threshold_turns: int | None = None


@dataclass(frozen=True)
class ICD10Settings:
    """Optional local ICD-10 data source; ``None`` means safe degradation."""

    data_path: str | None = None


@dataclass(frozen=True)
class LoggingSettings:
    level: str = "INFO"


@dataclass(frozen=True)
class Settings:
    """Layered application settings sourced from defaults and process env.

    This is deliberately separate from ``HarnessConfig``: the Harness YAML
    remains authoritative for Agent policy, including whether Memory is on.
    """

    server: ServerSettings = field(default_factory=ServerSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    rag: RAGSettings = field(default_factory=RAGSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    task_state: TaskStateSettings = field(default_factory=TaskStateSettings)
    session: SessionSettings = field(default_factory=SessionSettings)
    icd10: ICD10Settings = field(default_factory=ICD10Settings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    project_root: Path = PROJECT_ROOT

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        values = os.environ if env is None else env
        legacy = AppSettings.from_env(values)
        memory_db_path = _safe_memory_db_path(values.get("MEMORY_DB_PATH"))
        return cls.from_legacy(legacy, memory_db_path_override=memory_db_path)

    @classmethod
    def from_legacy(
        cls,
        settings: AppSettings,
        *,
        memory_db_path_override: str | None = None,
    ) -> "Settings":
        """Adapt the established flat settings object without changing callers."""

        if not isinstance(settings, AppSettings):
            raise TypeError("settings must be AppSettings")
        return cls(
            server=ServerSettings(
                host=settings.host,
                port=settings.port,
                max_concurrency=settings.max_concurrency,
                request_timeout_seconds=settings.request_timeout_seconds,
            ),
            model=ModelSettings(
                base_url=settings.model_base_url,
                name=settings.model_name,
                api_key=settings.model_api_key,
            ),
            rag=RAGSettings(
                index_path=settings.rag_index_path,
                cache_path=settings.rag_cache_path,
                cache_only=settings.rag_cache_only,
                retrieval_mode=settings.rag_retrieval_mode,
                rrf_k=settings.rag_rrf_k,
                reranker_enabled=settings.reranker_enabled,
                reranker_model_path=settings.reranker_model_path,
                reranker_candidate_k=settings.reranker_candidate_k,
                reranker_batch_size=settings.reranker_batch_size,
                reranker_max_length=settings.reranker_max_length,
                reranker_device=settings.reranker_device,
                reranker_torch_threads=settings.reranker_torch_threads,
            ),
            memory=MemorySettings(
                db_path_override=_safe_memory_db_path(memory_db_path_override)
            ),
            task_state=TaskStateSettings(
                enabled=settings.task_state_enabled,
                db_path=settings.task_state_db_path,
                ttl_seconds=settings.task_state_ttl_seconds,
            ),
            session=SessionSettings(
                backend=settings.session_store_backend,
                db_path=_safe_session_db_path(settings.session_db_path),
                summary_threshold_turns=settings.summary_threshold_turns,
            ),
            icd10=ICD10Settings(data_path=settings.icd10_data_path),
            logging=LoggingSettings(level=settings.log_level),
            project_root=Path(settings.project_root),
        )

    # Flat read-only properties preserve the existing AppSettings access API
    # for app/main.py and external runtime-factory integrations.
    @property
    def host(self) -> str:
        return self.server.host

    @property
    def port(self) -> int:
        return self.server.port

    @property
    def max_concurrency(self) -> int:
        return self.server.max_concurrency

    @property
    def request_timeout_seconds(self) -> float:
        return self.server.request_timeout_seconds

    @property
    def model_base_url(self) -> str:
        return self.model.base_url

    @property
    def model_name(self) -> str:
        return self.model.name

    @property
    def model_api_key(self) -> str | None:
        return self.model.api_key

    @property
    def rag_index_path(self) -> str | None:
        return self.rag.index_path

    @property
    def log_level(self) -> str:
        return self.logging.level


def _is_unsafe_sqlite_path(candidate_text: str) -> bool:
    candidate = Path(candidate_text)
    windows_candidate = PureWindowsPath(candidate_text)
    return (
        not candidate_text
        or candidate.is_absolute()
        or windows_candidate.is_absolute()
        or bool(windows_candidate.drive)
        or ".." in candidate.parts
        or ".." in windows_candidate.parts
        or candidate.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}
    )


def _safe_memory_db_path(value: str | None) -> str | None:
    if value is None:
        return None
    candidate_text = value.strip()
    if _is_unsafe_sqlite_path(candidate_text):
        raise SettingsError("MEMORY_DB_PATH must be a safe relative SQLite path")
    return candidate_text


def _safe_session_db_path(value: str | None) -> str | None:
    if value is None:
        return None
    candidate_text = value.strip()
    if _is_unsafe_sqlite_path(candidate_text):
        raise SettingsError("SESSION_DB_PATH must be a safe relative SQLite path")
    return candidate_text


def _integer(env: Mapping[str, str], name: str, default: int) -> int:
    value = env.get(name, str(default))
    try:
        # Reject floats, booleans, and other permissive conversions.
        if not isinstance(value, str) or not value.isdecimal():
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"{name} must be an integer") from exc


def _integer_optional(env: Mapping[str, str], name: str) -> int | None:
    """Parse an optionally-set integer; an unset/blank value yields ``None``."""
    raw = env.get(name, "")
    if raw is None or not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    # Reject floats, booleans, negatives, and other permissive conversions.
    if not text.isdecimal():
        raise SettingsError(f"{name} must be an integer")
    return int(text)


def _boolean(env: Mapping[str, str], name: str, default: bool) -> bool:
    value = env.get(name, "true" if default else "false")
    if not isinstance(value, str):
        raise SettingsError(f"{name} must be true or false")
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise SettingsError(f"{name} must be true or false")
