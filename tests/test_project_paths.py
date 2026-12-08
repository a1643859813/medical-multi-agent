from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent.harness.defaults import DEFAULT_HARNESS_CONFIG
from agent.harness.factory import HarnessFactory
from agent.harness.loader import load_harness_config
from agent.model_client import MockModelClient
from rag.runtime import _resolved_local_path


def test_relative_harness_config_root_is_independent_of_working_directory(
    monkeypatch, tmp_path: Path,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    cwd_a = tmp_path / "cwd-a"
    cwd_b = tmp_path / "cwd-b"
    cwd_a.mkdir()
    cwd_b.mkdir()

    monkeypatch.chdir(cwd_a)
    config_a, source_a, error_a = load_harness_config(".")

    monkeypatch.chdir(cwd_b)
    config_b, source_b, error_b = load_harness_config(".")

    assert source_a == source_b == "yaml"
    assert error_a is error_b is None
    assert config_a.schema_version == config_b.schema_version == 1
    assert project_root.joinpath("config/agent_harness.yaml").is_file()


def test_relative_rag_index_path_is_independent_of_working_directory(
    monkeypatch, tmp_path: Path,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    cwd_a = tmp_path / "cwd-a"
    cwd_b = tmp_path / "cwd-b"
    cwd_a.mkdir()
    cwd_b.mkdir()
    (cwd_a / "data/rag/index").mkdir(parents=True)
    (cwd_b / "data/rag/index").mkdir(parents=True)

    monkeypatch.chdir(cwd_a)
    path_a = _resolved_local_path("data/rag/index", "index_dir")

    monkeypatch.chdir(cwd_b)
    path_b = _resolved_local_path("data/rag/index", "index_dir")

    assert path_a == path_b == (project_root / "data/rag/index").resolve()


def test_harness_memory_database_path_is_project_rooted_from_any_cwd(
    monkeypatch, tmp_path: Path,
) -> None:
    import agent.harness.factory as harness_factory

    project_root = tmp_path / "project"
    cwd_a = tmp_path / "run-a"
    cwd_b = tmp_path / "run-b"
    project_root.mkdir()
    cwd_a.mkdir()
    cwd_b.mkdir()
    monkeypatch.setattr(harness_factory, "PROJECT_ROOT", project_root, raising=False)

    memory_config = replace(DEFAULT_HARNESS_CONFIG.memory, enabled=True)
    config = replace(DEFAULT_HARNESS_CONFIG, memory=memory_config)

    monkeypatch.chdir(cwd_a)
    runtime_a = HarnessFactory(MockModelClient()).build(config)
    path_a = Path(runtime_a.memory_service.store.path).resolve()
    runtime_a.memory_service.store.close()

    monkeypatch.chdir(cwd_b)
    runtime_b = HarnessFactory(MockModelClient()).build(config)
    path_b = Path(runtime_b.memory_service.store.path).resolve()
    runtime_b.memory_service.store.close()

    expected = (project_root / memory_config.db_path).resolve()
    assert path_a == path_b == expected
    assert expected.is_file()
