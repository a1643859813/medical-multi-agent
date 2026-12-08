from __future__ import annotations

from pathlib import Path

import pytest

from app.config import AppSettings, Settings, SettingsError


def test_layered_settings_preserve_current_defaults():
    settings = Settings.from_env({})

    assert settings.server.host == "127.0.0.1"
    assert settings.server.port == 8080
    assert settings.server.max_concurrency == 2
    assert settings.server.request_timeout_seconds == 45.0
    assert settings.model.base_url == "http://127.0.0.1:8000/v1"
    assert settings.model.name == "glm4-med-30000"
    assert settings.model.api_key is None
    assert settings.rag.index_path is None
    assert settings.memory.db_path_override is None
    assert settings.logging.level == "INFO"


def test_layered_settings_allow_environment_overrides():
    settings = Settings.from_env({
        "APP_HOST": "0.0.0.0",
        "APP_PORT": "8091",
        "APP_MAX_CONCURRENCY": "4",
        "APP_REQUEST_TIMEOUT_SECONDS": "90.5",
        "APP_LOG_LEVEL": "debug",
        "MODEL_BASE_URL": "http://model.internal:8000/v1",
        "MODEL_NAME": "test-model",
        "MODEL_API_KEY": "test-key",
        "RAG_INDEX_PATH": "data/rag/index/test",
        "MEMORY_DB_PATH": "./data/memory/test.sqlite3",
    })

    assert settings.server.host == "0.0.0.0"
    assert settings.server.port == 8091
    assert settings.server.max_concurrency == 4
    assert settings.server.request_timeout_seconds == 90.5
    assert settings.logging.level == "DEBUG"
    assert settings.model.base_url == "http://model.internal:8000/v1"
    assert settings.model.name == "test-model"
    assert settings.model.api_key == "test-key"
    assert settings.rag.index_path == "data/rag/index/test"
    assert settings.memory.db_path_override == "./data/memory/test.sqlite3"
    assert "test-key" not in repr(settings)


@pytest.mark.parametrize(
    "value",
    ["../outside.db", "C:/outside.db", "./data/memory/file.txt", ""],
)
def test_memory_storage_override_must_be_safe_project_relative_sqlite_path(value):
    with pytest.raises(SettingsError):
        Settings.from_env({"MEMORY_DB_PATH": value})


def test_app_settings_constructor_and_environment_api_remain_compatible(tmp_path):
    legacy = AppSettings(
        host="localhost",
        port=9000,
        max_concurrency=3,
        request_timeout_seconds=22.0,
        model_base_url="https://model.example/v1",
        model_name="legacy-name",
        rag_index_path="local-index",
        project_root=tmp_path,
        log_level="WARNING",
    )

    settings = Settings.from_legacy(legacy)
    from_environment = AppSettings.from_env({"APP_PORT": "8081"})

    assert settings.server.port == 9000
    assert settings.model.name == "legacy-name"
    assert settings.rag.index_path == "local-index"
    assert settings.project_root == Path(tmp_path)
    assert from_environment.port == 8081


def test_env_file_is_not_implicitly_loaded(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("APP_PORT=9999\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert Settings.from_env({}).server.port == 8080
