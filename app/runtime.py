from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent.harness import HarnessFactory, load_harness_config
from agent.model_client import OpenAICompatibleModelClient
from agent.multimodal import OpenAICompatibleVLMClient
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import LLMMedicalRouter, RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.session_store import InMemorySessionStore
from agent.sqlite_session_store import SQLiteSessionStore
from agent.stage_trace import MeasuredModelClient, MeasuredRetriever
from project_paths import resolve_project_path
from rag.reranker import LocalCrossEncoderReranker
from rag.runtime import create_openai_compatible_retriever
from rag.semantic_chunker import SemanticChunkingConfig

from .config import AppSettings, Settings

_RERANKER_LOG = logging.getLogger("medical_agent.reranker")


@dataclass
class ApplicationRuntime:
    orchestrator: MedicalAgentOrchestrator
    rag_initialized: bool
    config_loaded: bool
    model_client: Any
    retriever: Any = None
    harness_runtime: Any = None
    vlm_client: Any = None

    @property
    def ready(self) -> bool:
        agent = self.orchestrator
        harness = self.harness_runtime
        return bool(
            self.config_loaded
            and agent is not None
            and agent.router is not None
            and agent.safety_checker is not None
            and agent.session_store is not None
            and agent.skill_registry is not None
            and agent.output_guard is not None
            and harness is not None
            and harness.config is not None
            and harness.policy is not None
            and harness.tool_registry is not None
            and (self.rag_initialized or self.retriever is None)
        )


def _build_session_store(session_settings: Any, project_root: Path):
    """Build the short-term conversation store.

    ``memory`` (the default) keeps the process-local, side-effect-free store.
    ``sqlite`` opts into persistence; its path must already be validated as a
    safe project-relative SQLite path by the settings layer.
    """

    if session_settings is None or session_settings.backend == "memory":
        return InMemorySessionStore(max_messages=20)
    db_path = resolve_project_path(
        session_settings.db_path, project_root=project_root
    )
    return SQLiteSessionStore(str(db_path), project_root=project_root)


def _build_optional_reranker(rag_settings: Any, project_root: Path):
    """Return a local reranker only when explicitly enabled and available.

    The CrossEncoder itself loads lazily on the first rerank call. That keeps
    missing optional model dependencies or corrupt weights from preventing the
    application runtime from starting; Retriever owns inference fallback.
    """

    if not rag_settings.reranker_enabled or not rag_settings.reranker_model_path:
        return None
    try:
        model_path = resolve_project_path(
            rag_settings.reranker_model_path,
            project_root=project_root,
        )
        if not model_path.is_dir():
            _RERANKER_LOG.warning(
                "reranker enabled but local model path missing; serving vector-only retrieval"
            )
            return None
        return LocalCrossEncoderReranker(
            str(model_path),
            device=rag_settings.reranker_device,
            batch_size=rag_settings.reranker_batch_size,
            max_length=rag_settings.reranker_max_length,
            torch_threads=rag_settings.reranker_torch_threads,
        )
    except Exception:
        # Optional local assets are fail-closed: keep vector-only retrieval.
        _RERANKER_LOG.warning(
            "reranker construction failed; serving vector-only retrieval"
        )
        return None


def _build_optional_icd10_index(icd10_settings: Any, project_root: Path):
    """Load the local ICD-10 search index only when a real data source is set.

    ``data_path is None`` means "not configured" and degrades safely: the
    ICD-10 skill then returns its honest "not configured" message. An explicit
    path that is missing or invalid is a configuration error and is reported
    loudly rather than silently degrading, so a mistyped path never masquerades
    as "no data".
    """

    if icd10_settings is None or icd10_settings.data_path is None:
        return None
    from tools.icd10 import load_icd10
    from tools.icd10.search import ICD10SearchIndex

    data_path = resolve_project_path(
        icd10_settings.data_path, project_root=project_root
    )
    if not data_path.is_file():
        raise FileNotFoundError(
            f"ICD10_DATA_PATH does not point to a file: {data_path}"
        )
    entries = load_icd10(data_path)
    if not entries:
        raise ValueError("ICD10_DATA_PATH loaded zero entries")
    return ICD10SearchIndex(entries)


def create_application_runtime(
    settings: AppSettings | Settings | None = None,
) -> ApplicationRuntime:
    """Compose the existing synchronous Agent runtime; make no model calls."""

    selected = (
        Settings.from_env()
        if settings is None
        else settings
        if isinstance(settings, Settings)
        else Settings.from_legacy(settings)
    )
    project_root = Path(selected.project_root).resolve()
    raw_model_client = OpenAICompatibleModelClient(
        base_url=selected.model.base_url,
        model=selected.model.name,
        api_key=selected.model.api_key,
    )
    model_client = MeasuredModelClient(raw_model_client)

    raw_retriever = None
    if selected.rag.index_path is not None:
        reranker = _build_optional_reranker(selected.rag, project_root)
        index_dir = resolve_project_path(
            selected.rag.index_path, project_root=project_root
        )
        semantic_config_path = resolve_project_path(
            "config/semantic_chunking.json", project_root=project_root
        )
        embedding_config = SemanticChunkingConfig.from_json(semantic_config_path)
        if embedding_config.selector_type != "embedding":
            raise ValueError("configured RAG index requires embedding configuration")
        if embedding_config.require_api_key and not os.environ.get(
            embedding_config.api_key_env, ""
        ).strip():
            raise RuntimeError("configured RAG embedding credential is unavailable")
        # The embedding cache is a verified, byte-reproducible local asset; it is
        # only used for read-through (and strict read-only under cache-only mode).
        cache_path = (
            resolve_project_path(selected.rag.cache_path, project_root=project_root)
            if selected.rag.cache_path is not None
            else resolve_project_path(
                "evaluation/cache/text_embedding_v4_core39.sqlite3",
                project_root=project_root,
            )
        )
        raw_retriever = create_openai_compatible_retriever(
            index_dir,
            base_url=embedding_config.base_url,
            model=embedding_config.model,
            api_key_env=embedding_config.api_key_env,
            cache_path=cache_path,
            dimensions=embedding_config.embedding_dimensions,
            batch_size=embedding_config.embedding_batch_size,
            timeout_seconds=embedding_config.timeout_seconds,
            max_retries=embedding_config.max_retries,
            reranker=reranker,
            reranker_candidate_k=selected.rag.reranker_candidate_k,
            cache_only=selected.rag.cache_only,
            retrieval_mode=selected.rag.retrieval_mode,
            rrf_k=selected.rag.rrf_k,
        )
    retriever = MeasuredRetriever(raw_retriever) if raw_retriever is not None else None

    harness_config, _, config_error_code = load_harness_config(project_root)
    if selected.memory.db_path_override is not None:
        harness_config = replace(
            harness_config,
            memory=replace(
                harness_config.memory,
                db_path=selected.memory.db_path_override,
            ),
        )
    icd10_index = _build_optional_icd10_index(selected.icd10, project_root)
    harness_runtime = HarnessFactory(
        model_client, retriever=retriever, icd10_index=icd10_index
    ).build(harness_config)
    session_store = _build_session_store(selected.session, project_root)
    summary_threshold_turns = (
        selected.session.summary_threshold_turns
        if selected.session.summary_threshold_turns is not None
        else 6
    )
    from agent.memory.summarizer import ConversationSummarizer
    summarizer = ConversationSummarizer(recent_turns=4)
    task_state_manager = None
    if selected.task_state.enabled:
        from agent.task_state import TaskStateManager
        ts_path = selected.task_state.db_path or "data/memory/task_states.db"
        task_state_manager = TaskStateManager(
            db_path=ts_path,
            default_ttl_seconds=selected.task_state.ttl_seconds,
            project_root=project_root,
        )
    orchestrator = MedicalAgentOrchestrator(
        router=LLMMedicalRouter(model_client, RuleBasedMedicalRouter()),
        safety_checker=MedicalSafetyChecker(),
        session_store=session_store,
        skill_registry=harness_runtime.skill_registry,
        output_guard=harness_runtime.output_guard,
        supervisor=harness_runtime.supervisor,
        supervisor_legacy_medical_qa_skill=harness_runtime.legacy_medical_qa_skill,
        supervisor_execution_mode=harness_runtime.execution_mode,
        supervisor_model_client=model_client,
        supervisor_retriever=retriever,
        supervisor_icd10_index=icd10_index,
        memory_service=harness_runtime.memory_service,
        summarizer=summarizer,
        summary_threshold_turns=summary_threshold_turns,
        task_state_manager=task_state_manager,
    )
    # Keep the legacy inspection attribute identical to the raw retriever;
    # the already-injected Supervisor and Skill dependencies retain the
    # transparent measured adapter for request-scoped timing.
    orchestrator.supervisor_retriever = raw_retriever
    return ApplicationRuntime(
        orchestrator=orchestrator,
        rag_initialized=retriever is not None,
        config_loaded=config_error_code is None,
        model_client=raw_model_client,
        retriever=raw_retriever,
        harness_runtime=harness_runtime,
        vlm_client=OpenAICompatibleVLMClient.from_env(),
    )
