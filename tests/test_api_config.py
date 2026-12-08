import pytest

from app.config import AppSettings, SettingsError


def test_defaults_are_local_and_bounded():
    settings = AppSettings.from_env({})
    assert settings.host == "127.0.0.1"
    assert settings.port == 8080
    assert settings.max_concurrency == 2
    assert settings.request_timeout_seconds == 45.0
    assert settings.model_base_url == "http://127.0.0.1:8000/v1"
    assert settings.model_name == "glm4-med-30000"
    assert settings.model_api_key is None
    assert settings.rag_index_path is None
    assert getattr(settings, "log_level", None) == "INFO"


def test_environment_overrides_are_read_without_loading_dotenv():
    settings = AppSettings.from_env({
        "APP_HOST": "0.0.0.0",
        "APP_PORT": "8090",
        "APP_MAX_CONCURRENCY": "3",
        "APP_REQUEST_TIMEOUT_SECONDS": "12.5",
        "MODEL_BASE_URL": "http://127.0.0.1:8000/v1",
        "MODEL_NAME": "glm4-base",
        "MODEL_API_KEY": "test-only",
        "RAG_INDEX_PATH": "data/rag/index/test",
        "APP_LOG_LEVEL": "debug",
    })
    assert settings.host == "0.0.0.0"
    assert settings.port == 8090
    assert settings.max_concurrency == 3
    assert settings.request_timeout_seconds == 12.5
    assert settings.model_name == "glm4-base"
    assert settings.model_api_key == "test-only"
    assert settings.rag_index_path == "data/rag/index/test"
    assert getattr(settings, "log_level", None) == "DEBUG"


def test_icd10_data_path_is_read_from_env():
    settings = AppSettings.from_env({"ICD10_DATA_PATH": "data/icd10/real.csv"})
    assert settings.icd10_data_path == "data/icd10/real.csv"


def test_icd10_data_path_blank_is_rejected():
    with pytest.raises(SettingsError):
        AppSettings.from_env({"ICD10_DATA_PATH": "   "})


def test_rag_cache_settings_are_read_from_env():
    settings = AppSettings.from_env({
        "RAG_CACHE_PATH": "evaluation/cache/text_embedding_v4_core39.sqlite3",
        "RAG_CACHE_ONLY": "true",
    })
    assert settings.rag_cache_path == "evaluation/cache/text_embedding_v4_core39.sqlite3"
    assert settings.rag_cache_only is True


@pytest.mark.parametrize("env", [
    {"APP_PORT": "0"},
    {"APP_PORT": "65536"},
    {"APP_PORT": "abc"},
    {"APP_MAX_CONCURRENCY": "0"},
    {"APP_MAX_CONCURRENCY": "2.5"},
    {"APP_REQUEST_TIMEOUT_SECONDS": "nan"},
    {"APP_REQUEST_TIMEOUT_SECONDS": "0"},
    {"APP_LOG_LEVEL": "TRACE"},
    {"APP_LOG_LEVEL": " "},
    {"MODEL_NAME": "  "},
])
def test_invalid_settings_are_rejected(env):
    with pytest.raises(SettingsError):
        AppSettings.from_env(env)
