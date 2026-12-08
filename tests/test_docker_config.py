from pathlib import Path
import shutil
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_docker_deployment_files_exist():
    required = (
        ROOT / "Dockerfile",
        ROOT / "docker-compose.yml",
        ROOT / ".dockerignore",
        ROOT / ".env.example",
        ROOT / "docs" / "deployment.md",
    )

    missing = [path.relative_to(ROOT).as_posix() for path in required if not path.is_file()]
    assert not missing, f"missing deployment files: {missing}"


def test_default_pytest_console_can_collect_tests_that_import_project_packages():
    pytest_executable = shutil.which("pytest")
    assert pytest_executable is not None

    result = subprocess.run(
        [pytest_executable, "--collect-only", "-q", "tests/test_api_config.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_dockerfile_uses_python_311_non_root_and_module_entrypoint():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    normalized = "\n".join(line.strip() for line in dockerfile.splitlines())

    assert "FROM python:3.11-slim" in normalized
    assert "WORKDIR /app" in normalized
    assert "USER app" in normalized
    assert 'CMD ["python", "-m", "app"]' in normalized
    assert "requirements.txt" in normalized
    lowered = dockerfile.lower()
    assert "huggingface.co" not in lowered
    assert "snapshot_download" not in lowered
    assert "build_precomputed_index" not in lowered


def test_compose_runs_only_api_and_leaves_model_external():
    compose_text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_text)

    assert set(compose["services"]) == {"medical-agent-api"}
    service = compose["services"]["medical-agent-api"]
    environment = service["environment"]
    assert environment["APP_HOST"] == "0.0.0.0"
    assert environment["MODEL_BASE_URL"] == (
        "${MODEL_ENDPOINT:-http://host.docker.internal:8000/v1}"
    )
    assert "host.docker.internal:host-gateway" in service["extra_hosts"]

    service_names = " ".join(compose["services"]).lower()
    forbidden_download_markers = (
        "huggingface.co",
        "snapshot_download",
        "build_precomputed_index",
        "vllm.entrypoints.openai.api_server",
    )
    lowered_compose = compose_text.lower()
    assert not any(marker in service_names for marker in ("vllm", "model"))
    assert not any(marker in lowered_compose for marker in forbidden_download_markers)


def test_compose_mounts_external_index_read_only_and_runtime_caches_writable():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    service = compose["services"]["medical-agent-api"]
    mounts = service["volumes"]

    index_mount = next(
        mount
        for mount in mounts
        if mount.get("target") == "/app/data/rag/index/embedding_v4_core39_faiss"
    )
    assert index_mount["read_only"] is True

    targets = {mount.get("target") for mount in mounts}
    assert "/app/data/rag/cache" in targets
    assert "/app/data/memory" in targets


def test_environment_example_has_requested_variables_without_real_credentials():
    env_text = (ROOT / ".env.example").read_text(encoding="utf-8")
    values = {}
    for line in env_text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            name, value = stripped.split("=", 1)
            values[name] = value

    assert {
        "APP_HOST",
        "APP_PORT",
        "APP_LOG_LEVEL",
        "MODEL_ENDPOINT",
        "MODEL_NAME",
        "RAG_INDEX_PATH",
    } <= values.keys()
    assert values.get("MODEL_API_KEY", "") == ""
    assert values.get("SEMANTIC_CHUNK_API_KEY", "") == ""
    assert "192.168." not in env_text
    assert "/home/" not in env_text


def test_dockerignore_excludes_runtime_assets_but_keeps_application_sources():
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    required_patterns = (
        ".git",
        "__pycache__",
        ".pytest_cache",
        "logs",
        "*.db",
        "data/rag/index",
        "data/rag/cache",
        "checkpoints",
        "models",
    )
    assert all(pattern in dockerignore for pattern in required_patterns)

    for source_name in ("requirements.txt", "app", "agent", "rag", "config"):
        assert source_name not in {
            line.strip().lstrip("/").rstrip("/")
            for line in dockerignore.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
