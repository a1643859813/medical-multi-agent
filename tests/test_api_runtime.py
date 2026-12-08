import json

import pytest

from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import LLMMedicalRouter
from app.config import AppSettings
import app.runtime as runtime_module


def test_default_runtime_assembles_existing_orchestrator_without_model_or_rag_calls(
    tmp_path, monkeypatch
):
    model = MockModelClient(ModelReply(content="unused"))
    monkeypatch.setattr(runtime_module, "OpenAICompatibleModelClient", lambda **kwargs: model)
    settings = AppSettings(project_root=tmp_path)

    runtime = runtime_module.create_application_runtime(settings)

    assert isinstance(runtime.orchestrator, MedicalAgentOrchestrator)
    assert isinstance(runtime.orchestrator.router, LLMMedicalRouter)
    assert runtime.config_loaded is True
    assert runtime.rag_initialized is False
    assert runtime.model_client is model
    assert runtime.retriever is None
    assert runtime.orchestrator.skill_registry.registered_routes()
    assert model.requests == []


def test_configured_local_rag_uses_existing_retriever_factory_without_embedding_call(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SEMANTIC_CHUNK_API_KEY", "test-only-key")
    model = MockModelClient(ModelReply(content="unused"))
    monkeypatch.setattr(runtime_module, "OpenAICompatibleModelClient", lambda **kwargs: model)
    index_dir = tmp_path / "local-index"
    index_dir.mkdir()
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "semantic_chunking.json").write_text(
        json.dumps({
            "base_url": "https://embedding.example/v1",
            "model": "text-embedding-v4",
            "selector_type": "embedding",
            "embedding_dimensions": 1024,
        }),
        encoding="utf-8",
    )
    calls = []
    retriever = object()

    def fake_retriever_factory(path, **kwargs):
        calls.append((path, kwargs))
        return retriever

    monkeypatch.setattr(
        runtime_module, "create_openai_compatible_retriever", fake_retriever_factory
    )
    settings = AppSettings(rag_index_path="local-index", project_root=tmp_path)

    runtime = runtime_module.create_application_runtime(settings)

    assert runtime.rag_initialized is True
    assert runtime.retriever is retriever
    assert len(calls) == 1
    assert calls[0][0] == index_dir
    assert calls[0][1]["model"] == "text-embedding-v4"
    assert calls[0][1]["dimensions"] == 1024
    assert calls[0][1]["api_key_env"] == "SEMANTIC_CHUNK_API_KEY"
    assert runtime.orchestrator.supervisor_retriever is retriever
    assert model.requests == []


def test_rag_cache_path_and_cache_only_are_forwarded(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMANTIC_CHUNK_API_KEY", "test-only-key")
    model = MockModelClient(ModelReply(content="unused"))
    monkeypatch.setattr(runtime_module, "OpenAICompatibleModelClient", lambda **kwargs: model)
    index_dir = tmp_path / "local-index"
    index_dir.mkdir()
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "semantic_chunking.json").write_text(
        json.dumps({
            "base_url": "https://embedding.example/v1",
            "model": "text-embedding-v4",
            "selector_type": "embedding",
            "embedding_dimensions": 1024,
        }),
        encoding="utf-8",
    )
    calls = []

    def fake_retriever_factory(path, **kwargs):
        calls.append((path, kwargs))
        return object()

    monkeypatch.setattr(
        runtime_module, "create_openai_compatible_retriever", fake_retriever_factory
    )
    settings = AppSettings(
        rag_index_path="local-index",
        rag_cache_path="evaluation/cache/text_embedding_v4_core39.sqlite3",
        rag_cache_only=True,
        project_root=tmp_path,
    )
    runtime_module.create_application_runtime(settings)

    kwargs = calls[0][1]
    assert kwargs["cache_path"] == tmp_path / "evaluation" / "cache" / "text_embedding_v4_core39.sqlite3"
    assert kwargs["cache_only"] is True


def test_invalid_harness_config_marks_runtime_not_ready_without_exposing_error_text(
    tmp_path, monkeypatch
):
    model = MockModelClient(ModelReply(content="unused"))
    monkeypatch.setattr(runtime_module, "OpenAICompatibleModelClient", lambda **kwargs: model)
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "agent_harness.yaml").write_text("invalid: [yaml", encoding="utf-8")

    runtime = runtime_module.create_application_runtime(AppSettings(project_root=tmp_path))

    assert runtime.config_loaded is False
    assert runtime.orchestrator is not None
    assert model.requests == []


def test_icd10_unconfigured_degrades_safely(tmp_path):
    from app.config import ICD10Settings
    index = runtime_module._build_optional_icd10_index(
        ICD10Settings(data_path=None), tmp_path
    )
    assert index is None


def test_icd10_missing_file_reports_error(tmp_path):
    from app.config import ICD10Settings
    settings = ICD10Settings(data_path="data/icd10/missing.csv")
    with pytest.raises(FileNotFoundError):
        runtime_module._build_optional_icd10_index(settings, tmp_path)


def test_icd10_valid_data_loads_index(tmp_path):
    from app.config import ICD10Settings
    icd10_dir = tmp_path / "data" / "icd10"
    icd10_dir.mkdir(parents=True)
    (icd10_dir / "real.csv").write_text(
        "code,name,category,parent_code,aliases,description\n"
        "I10,原发性高血压,循环系统疾病,I10,高血压,测试\n",
        encoding="utf-8",
    )
    settings = ICD10Settings(data_path="data/icd10/real.csv")
    index = runtime_module._build_optional_icd10_index(settings, tmp_path)
    assert index is not None
    assert len(index.entries) == 1


def test_session_store_defaults_to_in_memory(tmp_path):
    from app.config import SessionSettings
    from agent.session_store import InMemorySessionStore
    store = runtime_module._build_session_store(SessionSettings(), tmp_path)
    assert isinstance(store, InMemorySessionStore)


def test_session_store_sqlite_when_configured(tmp_path):
    from app.config import SessionSettings
    from agent.sqlite_session_store import SQLiteSessionStore
    store = runtime_module._build_session_store(
        SessionSettings(backend="sqlite", db_path="data/sessions.db"), tmp_path
    )
    assert isinstance(store, SQLiteSessionStore)
    store.close()


def test_summary_threshold_requires_positive_int():
    from app.config import AppSettings, SettingsError
    with pytest.raises(SettingsError):
        AppSettings.from_env({"SUMMARY_THRESHOLD_TURNS": "0"})
    with pytest.raises(SettingsError):
        AppSettings.from_env({"SUMMARY_THRESHOLD_TURNS": "-3"})


