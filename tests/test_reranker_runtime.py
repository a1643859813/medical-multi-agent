from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from agent.model_client import MockModelClient, ModelReply
from app.config import AppSettings, Settings, SettingsError
import app.runtime as app_runtime
import rag.runtime as rag_runtime
from rag.retriever import Retriever
from rag.schemas import DocumentChunk, IndexManifest, SearchHit


class _Embedder:
    model_name = "text-embedding-v4"
    dimension = 4

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _VectorStore:
    count = 25
    dimension = 4

    def __init__(self) -> None:
        self.hits = [_make_hit(index) for index in range(25)]
        self.search_sizes: list[int] = []
        self.manifest = IndexManifest(
            index_version="rag-index-v1",
            created_at="2026-01-01T00:00:00+00:00",
            embedding_backend="openai-compatible",
            embedding_model="text-embedding-v4",
            embedding_dimension=4,
            chunker_name="test-chunker",
            chunker_config={},
            document_count=5,
            chunk_count=25,
        )

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        self.search_sizes.append(top_k)
        return self.hits[:top_k]


def _make_hit(index: int) -> SearchHit:
    chunk = DocumentChunk(
        chunk_id=f"chunk-{index:02d}",
        doc_id=f"doc-{index % 5}",
        text=f"保留的证据正文 {index}",
        title=f"官方指南 {index % 5}",
        section_path=["治疗", f"第{index}节"],
        chunk_index=index,
        char_start=0,
        char_end=len(f"保留的证据正文 {index}"),
        metadata={
            "publisher": "官方机构",
            "source_url": f"https://example.invalid/source-{index}",
            "source_type": "official",
        },
    )
    return SearchHit(chunk=chunk, score=1.0 - index / 100.0, rank=index + 1)


class _ReverseReranker:
    model_name = "fake-local-cross-encoder"

    def __init__(self) -> None:
        self.received_ids: list[str] = []

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        self.received_ids = [hit.chunk.chunk_id for hit in hits]
        chosen = list(reversed(hits))[:top_k]
        return [
            SearchHit(hit.chunk, score=0.99 - rank / 100.0, rank=rank + 1)
            for rank, hit in enumerate(chosen)
        ]


def _install_fake_faiss_runtime(monkeypatch, tmp_path: Path, store: _VectorStore) -> Path:
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    for name in ("manifest.json", "chunks.jsonl", "index.faiss"):
        (index_dir / name).write_text("placeholder", encoding="utf-8")

    monkeypatch.setattr(
        rag_runtime.FaissVectorStore,
        "load",
        classmethod(lambda cls, path: store),
    )
    monkeypatch.setattr(rag_runtime, "OpenAICompatibleEmbedder", lambda **kwargs: _Embedder())
    return index_dir


def _prepare_application_runtime(tmp_path: Path, monkeypatch, reranker_path: str):
    monkeypatch.setenv("SEMANTIC_CHUNK_API_KEY", "test-only-key")
    index_dir = tmp_path / "index"
    index_dir.mkdir(exist_ok=True)
    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "semantic_chunking.json").write_text(
        json.dumps({
            "base_url": "https://embedding.example.invalid/v1",
            "model": "text-embedding-v4",
            "selector_type": "embedding",
            "embedding_dimensions": 4,
        }),
        encoding="utf-8",
    )
    settings = replace(
        Settings.from_env({
            "RAG_INDEX_PATH": "index",
            "RERANKER_ENABLED": "true",
            "RERANKER_MODEL_PATH": reranker_path,
        }),
        project_root=tmp_path,
    )
    model_client = MockModelClient(ModelReply(content="unused"))
    monkeypatch.setattr(
        app_runtime, "OpenAICompatibleModelClient", lambda **kwargs: model_client
    )
    return settings


def test_reranker_settings_default_to_vector_only_and_parse_opt_in():
    defaults = Settings.from_env({})
    enabled = Settings.from_env({
        "RERANKER_ENABLED": "true",
        "RERANKER_MODEL_PATH": " ./models/bge-reranker ",
    })
    enabled_without_path = Settings.from_env({"RERANKER_ENABLED": "true"})

    assert getattr(defaults.rag, "reranker_enabled", None) is False
    assert getattr(defaults.rag, "reranker_model_path", None) is None
    assert getattr(AppSettings(), "reranker_enabled", None) is False
    assert getattr(enabled.rag, "reranker_enabled", None) is True
    assert getattr(enabled.rag, "reranker_model_path", None) == "./models/bge-reranker"
    assert enabled_without_path.rag.reranker_enabled is True
    assert enabled_without_path.rag.reranker_model_path is None


def test_reranker_enabled_setting_rejects_ambiguous_boolean_values():
    with pytest.raises(SettingsError):
        Settings.from_env({"RERANKER_ENABLED": "sometimes"})


def test_runtime_injects_local_reranker_only_when_opted_in_and_path_exists(
    tmp_path, monkeypatch
):
    model_path = tmp_path / "models" / "reranker"
    model_path.mkdir(parents=True)
    settings = _prepare_application_runtime(tmp_path, monkeypatch, str(model_path))
    fake_reranker = _ReverseReranker()
    loaded_paths: list[str] = []
    loaded_kwargs: list[dict] = []

    def fake_reranker_factory(path: str, **kwargs):
        loaded_paths.append(path)
        loaded_kwargs.append(kwargs)
        return fake_reranker

    monkeypatch.setattr(
        app_runtime, "LocalCrossEncoderReranker", fake_reranker_factory, raising=False
    )
    factory_calls: list[dict] = []

    def fake_retriever_factory(index_path, **kwargs):
        factory_calls.append(kwargs)
        return Retriever(_Embedder(), _VectorStore(), kwargs.get("reranker"),
                         kwargs.get("reranker_candidate_k", 20))

    monkeypatch.setattr(
        app_runtime, "create_openai_compatible_retriever", fake_retriever_factory
    )

    runtime = app_runtime.create_application_runtime(settings)

    assert loaded_paths == [str(model_path.resolve())]
    assert loaded_kwargs == [{"device": "cpu", "batch_size": 16, "max_length": None, "torch_threads": None}]
    assert factory_calls[0]["reranker"] is fake_reranker
    assert runtime.retriever.reranker is fake_reranker
    assert runtime.retriever.reranker_candidate_k == 20
    assert runtime.orchestrator.supervisor_retriever is runtime.retriever


def test_missing_reranker_path_keeps_runtime_vector_only(tmp_path, monkeypatch):
    settings = _prepare_application_runtime(tmp_path, monkeypatch, "missing/reranker")
    factory_calls: list[dict] = []

    def fake_retriever_factory(index_path, **kwargs):
        factory_calls.append(kwargs)
        return Retriever(_Embedder(), _VectorStore(), kwargs.get("reranker"),
                         kwargs.get("reranker_candidate_k", 20))

    monkeypatch.setattr(
        app_runtime, "create_openai_compatible_retriever", fake_retriever_factory
    )
    monkeypatch.setattr(
        app_runtime,
        "LocalCrossEncoderReranker",
        lambda path: pytest.fail("missing model path must not construct a reranker"),
        raising=False,
    )

    runtime = app_runtime.create_application_runtime(settings)

    assert "reranker" in factory_calls[0]
    assert factory_calls[0]["reranker"] is None
    assert runtime.retriever.reranker is None
    assert runtime.rag_initialized is True


def test_reranker_adapter_load_error_does_not_prevent_runtime_startup(
    tmp_path, monkeypatch
):
    model_path = tmp_path / "models" / "broken-reranker"
    model_path.mkdir(parents=True)
    settings = _prepare_application_runtime(tmp_path, monkeypatch, str(model_path))
    factory_calls: list[dict] = []

    def fail_loading(path: str, **kwargs):
        raise RuntimeError("fake local reranker load error")

    def fake_retriever_factory(index_path, **kwargs):
        factory_calls.append(kwargs)
        return Retriever(_Embedder(), _VectorStore(), kwargs.get("reranker"))

    monkeypatch.setattr(app_runtime, "LocalCrossEncoderReranker", fail_loading, raising=False)
    monkeypatch.setattr(
        app_runtime, "create_openai_compatible_retriever", fake_retriever_factory
    )

    runtime = app_runtime.create_application_runtime(settings)

    assert runtime.orchestrator is not None
    assert runtime.rag_initialized is True
    assert factory_calls[0]["reranker"] is None
    assert runtime.retriever.reranker is None


def test_openai_retriever_factory_passes_optional_reranker_and_uses_top20_to_top5(
    tmp_path, monkeypatch
):
    store = _VectorStore()
    index_dir = _install_fake_faiss_runtime(monkeypatch, tmp_path, store)
    reranker = _ReverseReranker()

    retriever = rag_runtime.create_openai_compatible_retriever(
        index_dir,
        base_url="https://embedding.example.invalid/v1",
        model="text-embedding-v4",
        api_key_env="UNUSED_TEST_KEY",
        cache_path=tmp_path / "cache.sqlite3",
        dimensions=4,
        reranker=reranker,
        reranker_candidate_k=20,
    )
    source_chunks = {hit.chunk.chunk_id: hit.chunk.to_dict() for hit in store.hits}

    hits = retriever.retrieve("query", top_k=5)

    # Stage 17B: the retriever now asks FAISS for exactly the needed pool
    # (candidate_k=20) instead of materialising all 25 stored vectors.
    assert store.search_sizes == [20]
    assert len(reranker.received_ids) == 20
    assert retriever.reranker is reranker
    assert len(hits) == 5
    assert [hit.chunk.chunk_id for hit in hits] == [
        f"chunk-{index:02d}" for index in list(reversed(range(20)))[:5]
    ]
    assert {
        hit.chunk.chunk_id: hit.chunk.to_dict() for hit in hits
    } == {hit.chunk.chunk_id: source_chunks[hit.chunk.chunk_id] for hit in hits}


def test_vector_only_factory_default_returns_top5_without_changing_order(
    tmp_path, monkeypatch
):
    store = _VectorStore()
    index_dir = _install_fake_faiss_runtime(monkeypatch, tmp_path, store)

    retriever = rag_runtime.create_openai_compatible_retriever(
        index_dir,
        base_url="https://embedding.example.invalid/v1",
        model="text-embedding-v4",
        api_key_env="UNUSED_TEST_KEY",
        cache_path=tmp_path / "cache.sqlite3",
        dimensions=4,
    )

    hits = retriever.retrieve("query", top_k=5)

    assert retriever.reranker is None
    assert len(hits) == 5
    assert [hit.chunk.chunk_id for hit in hits] == [
        f"chunk-{index:02d}" for index in range(5)
    ]


def test_reranker_failure_returns_original_vector_results_with_provenance():
    store = _VectorStore()

    class _LoadFailingReranker:
        model_name = "fake-load-failure"

        def rerank(self, query: str, hits: list[SearchHit], top_k: int):
            raise RuntimeError("fake local model load failure")

    retriever = Retriever(_Embedder(), store, reranker=_LoadFailingReranker())
    expected = [hit.chunk.to_dict() for hit in store.hits[:5]]

    hits = retriever.retrieve("query", top_k=5)

    assert [hit.chunk.to_dict() for hit in hits] == expected
    assert [hit.rank for hit in hits] == [1, 2, 3, 4, 5]


# --------------------------------------------------------------------------
# Stage 4: reranker parameterization (config parsing + runtime wiring)
# --------------------------------------------------------------------------


def test_new_reranker_settings_default_to_backward_compatible_values():
    defaults = Settings.from_env({})
    assert getattr(defaults.rag, "reranker_enabled", None) is False
    assert defaults.rag.reranker_candidate_k == 20
    assert defaults.rag.reranker_batch_size == 16
    assert defaults.rag.reranker_max_length is None
    assert defaults.rag.reranker_device == "cpu"
    assert defaults.rag.reranker_torch_threads is None


def test_new_reranker_settings_parse_explicit_values():
    settings = Settings.from_env({
        "RERANKER_CANDIDATE_K": "10",
        "RERANKER_BATCH_SIZE": "4",
        "RERANKER_MAX_LENGTH": "1024",
        "RERANKER_DEVICE": "cpu",
        "RERANKER_TORCH_THREADS": "16",
    })
    assert settings.rag.reranker_candidate_k == 10
    assert settings.rag.reranker_batch_size == 4
    assert settings.rag.reranker_max_length == 1024
    assert settings.rag.reranker_device == "cpu"
    assert settings.rag.reranker_torch_threads == 16


@pytest.mark.parametrize(
    "env",
    [
        {"RERANKER_CANDIDATE_K": "0"},
        {"RERANKER_CANDIDATE_K": "-1"},
        {"RERANKER_CANDIDATE_K": "not-an-int"},
        {"RERANKER_BATCH_SIZE": "0"},
        {"RERANKER_MAX_LENGTH": "0"},
        {"RERANKER_TORCH_THREADS": "0"},
        {"RERANKER_TORCH_THREADS": "1.5"},
        {"RERANKER_DEVICE": "cuda"},
        {"RERANKER_DEVICE": "gpu"},
    ],
)
def test_new_reranker_settings_reject_invalid_values(env):
    with pytest.raises(SettingsError):
        Settings.from_env(env)


def test_runtime_wires_candidate_k_from_settings(tmp_path, monkeypatch):
    model_path = tmp_path / "models" / "reranker"
    model_path.mkdir(parents=True)
    settings = _prepare_application_runtime(tmp_path, monkeypatch, str(model_path))
    # candidate_k=10 proves the config value is no longer hardcoded to 20.
    settings = replace(
        settings,
        rag=replace(settings.rag, reranker_candidate_k=10, reranker_batch_size=4,
                    reranker_max_length=1024, reranker_torch_threads=16),
    )
    fake_reranker = _ReverseReranker()
    factory_calls: list[dict] = []
    loaded_kwargs: list[dict] = []

    def fake_reranker_factory(path, **kwargs):
        loaded_kwargs.append(kwargs)
        return fake_reranker

    def fake_retriever_factory(index_path, **kwargs):
        factory_calls.append(kwargs)
        return Retriever(_Embedder(), _VectorStore(), kwargs.get("reranker"),
                         kwargs.get("reranker_candidate_k", 20))

    monkeypatch.setattr(app_runtime, "LocalCrossEncoderReranker", fake_reranker_factory, raising=False)
    monkeypatch.setattr(app_runtime, "create_openai_compatible_retriever", fake_retriever_factory)

    runtime = app_runtime.create_application_runtime(settings)

    assert loaded_kwargs == [{"device": "cpu", "batch_size": 4, "max_length": 1024, "torch_threads": 16}]
    assert factory_calls[0]["reranker_candidate_k"] == 10
    assert runtime.retriever.reranker_candidate_k == 10
