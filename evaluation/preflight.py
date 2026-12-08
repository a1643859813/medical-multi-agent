"""Read-only preflight checks for the reranker A/B evaluation.

Nothing here downloads, installs, or contacts a network endpoint. Every check
returns a fixed status/code so a failed preflight can never be mistaken for a
successful experiment run.

Two readiness levels are reported separately:

* ``vector_ready``   — the Vector baseline (group A) can run.
* ``reranker_ready`` — the reranker group (group B) can run; implies A's checks.

Cache-only mode
---------------
With ``cache_only=True`` the run may not create or extend the embedding cache,
so the preflight additionally proves that:

* the cache file exists and is a legacy-journal SQLite database (never WAL),
* every text the run must embed is already cached **and** decodes to a usable
  vector (dimension, numeric, finite, non-zero norm),
* no cache key is stored twice (a duplicate would force an arbitrary choice),
* a missing API key is irrelevant and therefore not a blocker.

The cache inspection is delegated to :func:`rag.api_embeddings.inspect_cache`;
preflight never issues its own SQLite query.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

MINIMUM_PYTHON = (3, 10)
RECOMMENDED_PYTHON = (3, 11)

VECTOR_DEPENDENCIES = ("numpy", "faiss")
RERANKER_DEPENDENCIES = ("torch", "sentence_transformers", "transformers")
INDEX_FILES = ("manifest.json", "chunks.jsonl", "index.faiss")
MODEL_MARKERS = (
    "config.json",
    "modules.json",
    "model.safetensors",
    "pytorch_model.bin",
)

STATUS_OK = "OK"
STATUS_MISSING = "MISSING"
STATUS_INVALID = "INVALID"
STATUS_MISMATCH = "MISMATCH"
STATUS_UNKNOWN = "UNKNOWN"


@dataclass
class PreflightItem:
    name: str
    status: str
    code: str
    subject: str | None = None
    blocking_for: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "code": self.code,
            "subject": self.subject,
            "blocking_for": list(self.blocking_for),
        }


@dataclass
class PreflightReport:
    items: list[PreflightItem] = field(default_factory=list)
    python_version: str = ""
    platform: str = ""
    checked_at: str = ""

    def add(
        self,
        name: str,
        status: str,
        code: str,
        *,
        subject: str | None = None,
        blocking_for: tuple[str, ...] = (),
    ) -> None:
        self.items.append(
            PreflightItem(
                name=name,
                status=status,
                code=code,
                subject=subject,
                blocking_for=blocking_for,
            )
        )

    def blockers(self, group: str) -> list[str]:
        return [
            f"{item.code}:{item.subject}" if item.subject else item.code
            for item in self.items
            if item.status != STATUS_OK and group in item.blocking_for
        ]

    @property
    def vector_ready(self) -> bool:
        return not self.blockers("vector")

    @property
    def reranker_ready(self) -> bool:
        return self.vector_ready and not self.blockers("reranker")

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked_at": self.checked_at,
            "python_version": self.python_version,
            "platform": self.platform,
            "vector_ready": self.vector_ready,
            "reranker_ready": self.reranker_ready,
            "vector_blockers": self.blockers("vector"),
            "reranker_blockers": self.blockers("reranker"),
            "items": [item.to_dict() for item in self.items],
        }


def _default_dependency_probe(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _default_cuda_probe() -> bool:
    try:
        import torch  # noqa: PLC0415 - optional dependency
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def file_sha256(path: str | Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _check_python(report: PreflightReport, python_version: tuple[int, ...]) -> None:
    version = tuple(python_version[:3])
    text = ".".join(str(part) for part in version)
    if version[:2] >= MINIMUM_PYTHON:
        report.add("python", STATUS_OK, "OK", subject=text, blocking_for=("vector",))
    else:
        report.add(
            "python",
            STATUS_MISMATCH,
            "PYTHON_VERSION_TOO_OLD",
            subject=text,
            blocking_for=("vector",),
        )


def _check_dependencies(
    report: PreflightReport,
    probe: Callable[[str], bool],
    names: tuple[str, ...],
    *,
    group: str,
) -> None:
    for name in names:
        if probe(name):
            report.add(f"dependency:{name}", STATUS_OK, "OK", subject=name)
        else:
            report.add(
                f"dependency:{name}",
                STATUS_MISSING,
                "MISSING_DEPENDENCY",
                subject=name,
                blocking_for=(group,),
            )


def _check_index(
    report: PreflightReport,
    index_path: Path,
    *,
    embedding_dimension: int | None = None,
    embedding_backend: str | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] = {"path": str(index_path)}
    if not index_path.is_dir():
        report.add(
            "index",
            STATUS_MISSING,
            "MISSING_INDEX_DIR",
            subject=str(index_path),
            blocking_for=("vector",),
        )
        return info
    report.add("index", STATUS_OK, "OK", subject=str(index_path))
    missing_files = [name for name in INDEX_FILES if not (index_path / name).is_file()]
    if missing_files:
        for name in missing_files:
            report.add(
                f"index:{name}",
                STATUS_MISSING,
                "MISSING_INDEX_FILE",
                subject=name,
                blocking_for=("vector",),
            )
        return info
    report.add("index:files", STATUS_OK, "OK", subject="index.faiss+chunks+manifest")
    try:
        manifest = json.loads((index_path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = None
    if not isinstance(manifest, dict) or "chunk_count" not in manifest:
        report.add(
            "index:manifest",
            STATUS_INVALID,
            "INVALID_INDEX_MANIFEST",
            subject="manifest.json",
            blocking_for=("vector",),
        )
        return info
    report.add("index:manifest", STATUS_OK, "OK", subject="manifest.json")
    info.update(
        {
            "index_version": manifest.get("index_version"),
            "chunk_count": manifest.get("chunk_count"),
            "embedding_dimension": manifest.get("embedding_dimension"),
            "embedding_backend": manifest.get("embedding_backend"),
            "manifest_sha256": file_sha256(index_path / "manifest.json"),
            "index_sha256": file_sha256(index_path / "index.faiss"),
        }
    )
    manifest_dim = manifest.get("embedding_dimension")
    if (
        embedding_dimension is not None
        and isinstance(manifest_dim, int)
        and manifest_dim != embedding_dimension
    ):
        report.add(
            "index:dimension",
            STATUS_MISMATCH,
            "INDEX_DIMENSION_MISMATCH",
            subject=f"manifest={manifest_dim} cli/config={embedding_dimension}",
            blocking_for=("vector",),
        )
    elif isinstance(manifest_dim, int):
        report.add(
            "index:dimension",
            STATUS_OK,
            "OK",
            subject=str(manifest_dim),
        )
    if (
        embedding_backend is not None
        and manifest.get("embedding_backend") not in (None, embedding_backend)
    ):
        report.add(
            "index:backend",
            STATUS_MISMATCH,
            "INDEX_BACKEND_MISMATCH",
            subject=f"manifest={manifest.get('embedding_backend')} expected={embedding_backend}",
            blocking_for=("vector",),
        )
    return info


def _check_dataset(report: PreflightReport, dataset_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"path": str(dataset_path)}
    if not dataset_path.is_file():
        report.add(
            "dataset",
            STATUS_MISSING,
            "MISSING_DATASET",
            subject=str(dataset_path),
            blocking_for=("vector",),
        )
        return info
    try:
        from evaluation.chunking_benchmark import load_benchmark_cases

        cases = load_benchmark_cases(dataset_path)
    except Exception:
        report.add(
            "dataset",
            STATUS_INVALID,
            "INVALID_DATASET",
            subject=str(dataset_path),
            blocking_for=("vector",),
        )
        return info
    report.add("dataset", STATUS_OK, "OK", subject=f"{len(cases)} cases")
    info.update(
        {
            "case_count": len(cases),
            "sha256": file_sha256(dataset_path),
            "case_ids_unique": len({case.case_id for case in cases}) == len(cases),
            "gold_source": "expected_doc_id + evidence_terms in the same file",
        }
    )
    return info


def _check_embedding_credential(
    report: PreflightReport,
    env: Mapping[str, str],
    api_key_env: str | None,
    *,
    cache_only: bool = False,
) -> None:
    if cache_only:
        # A cache-only run must never call the API, so a credential can neither
        # help nor block it. Reported, never required.
        report.add(
            "embedding_credential",
            STATUS_OK,
            "EMBEDDING_CREDENTIAL_UNUSED_IN_CACHE_ONLY",
            subject="cache-only",
        )
        return
    if not api_key_env:
        report.add(
            "embedding_credential",
            STATUS_UNKNOWN,
            "EMBEDDING_CREDENTIAL_NOT_REQUIRED",
            subject="none",
        )
        return
    # Presence only; the value is never read, printed, or stored.
    if str(env.get(api_key_env, "")).strip():
        report.add("embedding_credential", STATUS_OK, "OK", subject=api_key_env)
    else:
        report.add(
            "embedding_credential",
            STATUS_MISSING,
            "MISSING_EMBEDDING_CREDENTIAL",
            subject=api_key_env,
            blocking_for=("vector",),
        )


def _check_embedding_identity(
    report: PreflightReport,
    *,
    chunking_config_path: str | Path | None,
    embedding_model: str | None,
    embedding_dimension: int | None,
) -> dict[str, Any]:
    """Reconcile the CLI identity with the chunking config that produced the corpus.

    The cache key binds ``(model, dimension, text)``. If two of the three places
    that use the identity (CLI, chunking config, embedder) disagree, every lookup
    silently misses, so a disagreement is reported as a hard mismatch instead of
    being resolved arbitrarily.
    """

    info: dict[str, Any] = {
        "model": embedding_model,
        "dimension": embedding_dimension,
        "source": "cli" if embedding_model is not None else "unresolved",
        "config_path": str(chunking_config_path) if chunking_config_path else None,
        "config_model": None,
        "config_dimension": None,
    }
    config_model: str | None = None
    config_dimension: int | None = None
    if chunking_config_path is not None:
        try:
            from rag.semantic_chunker import SemanticChunkingConfig

            config = SemanticChunkingConfig.from_json(chunking_config_path)
        except (OSError, ValueError, TypeError):
            report.add(
                "embedding_identity",
                STATUS_INVALID,
                "INVALID_CHUNKING_CONFIG",
                subject=Path(chunking_config_path).name,
                blocking_for=("vector",),
            )
            return info
        config_model, config_dimension = config.model, config.embedding_dimensions
        info["config_model"], info["config_dimension"] = config_model, config_dimension

    conflicts = [
        name
        for name, explicit, configured in (
            ("model", embedding_model, config_model),
            ("dimension", embedding_dimension, config_dimension),
        )
        if explicit is not None and configured is not None and explicit != configured
    ]
    model = embedding_model if embedding_model is not None else config_model
    dimension = embedding_dimension if embedding_dimension is not None else config_dimension
    info.update({"model": model, "dimension": dimension})

    if conflicts:
        report.add(
            "embedding_identity",
            STATUS_MISMATCH,
            "EMBEDDING_IDENTITY_MISMATCH",
            subject=",".join(conflicts),
            blocking_for=("vector",),
        )
    elif model is None or dimension is None:
        report.add(
            "embedding_identity",
            STATUS_UNKNOWN,
            "EMBEDDING_IDENTITY_UNRESOLVED",
            subject="not configured",
        )
    else:
        info["source"] = (
            "chunking_config"
            if embedding_model is None or embedding_dimension is None
            else "cli"
        )
        report.add("embedding_identity", STATUS_OK, "OK", subject=f"{model}/{dimension}")
    return info


def _check_embedding_cache(
    report: PreflightReport,
    *,
    cache_path: str | Path | None,
    cache_only: bool,
    identity: Mapping[str, Any],
    cache_check_texts: Sequence[str] | None,
    cache_scope: str,
    cache_batch_size: int,
) -> dict[str, Any]:
    """Prove cache coverage without writing, creating or repairing anything."""

    from rag.api_embeddings import (
        CacheCorruptError,
        CacheNotFoundError,
        CacheParameterError,
        CacheReadOnlyViolation,
        CacheUnsupportedJournalError,
        inspect_cache,
        verify_cache_ready,
    )

    info: dict[str, Any] = {
        "path": str(cache_path) if cache_path is not None else None,
        "cache_only": cache_only,
    }
    blocking: tuple[str, ...] = ("vector",) if cache_only else ()
    if cache_path is None:
        if cache_only:
            report.add(
                "embedding_cache",
                STATUS_MISSING,
                "MISSING_CACHE_PATH",
                subject="not configured",
                blocking_for=blocking,
            )
        return info

    path = Path(cache_path)
    if not path.is_file():
        report.add(
            "embedding_cache",
            STATUS_MISSING,
            "MISSING_EMBEDDING_CACHE",
            subject=path.name,
            blocking_for=blocking,
        )
        return info

    try:
        info.update(verify_cache_ready(path))
    except CacheNotFoundError:
        report.add(
            "embedding_cache",
            STATUS_MISSING,
            "MISSING_EMBEDDING_CACHE",
            subject=path.name,
            blocking_for=blocking,
        )
        return info
    except CacheUnsupportedJournalError:
        if cache_only:
            report.add(
                "embedding_cache",
                STATUS_INVALID,
                "CACHE_WAL_NOT_ALLOWED",
                subject=path.name,
                blocking_for=blocking,
            )
        else:
            report.add(
                "embedding_cache",
                STATUS_OK,
                "CACHE_WAL_ALLOWED_IN_WRITE_MODE",
                subject=path.name,
            )
        return info
    except (CacheCorruptError, CacheParameterError):
        report.add(
            "embedding_cache",
            STATUS_INVALID,
            "CACHE_UNREADABLE",
            subject=path.name,
            blocking_for=("vector",),
        )
        return info
    except CacheReadOnlyViolation:
        report.add(
            "embedding_cache",
            STATUS_INVALID,
            "CACHE_READ_ONLY_VIOLATION",
            subject=path.name,
            blocking_for=("vector",),
        )
        return info

    report.add(
        "embedding_cache",
        STATUS_OK,
        "OK",
        subject=f"{info.get('journal_mode')} journal",
    )

    texts = list(cache_check_texts or ())
    if not texts:
        report.add(
            "embedding_cache:coverage",
            STATUS_UNKNOWN,
            "CACHE_COVERAGE_NOT_CHECKED",
            subject="no texts supplied",
        )
        return info

    model, dimension = identity.get("model"), identity.get("dimension")
    if model is None or dimension is None:
        report.add(
            "embedding_cache:coverage",
            STATUS_INVALID,
            "EMBEDDING_IDENTITY_UNRESOLVED",
            subject="cannot compute cache keys",
            blocking_for=blocking,
        )
        return info

    try:
        inspection = inspect_cache(
            texts,
            path,
            str(model),
            int(dimension),
            batch_size=cache_batch_size,
            scope=cache_scope,
        )
    except (CacheUnsupportedJournalError, CacheCorruptError, CacheNotFoundError):
        report.add(
            "embedding_cache:coverage",
            STATUS_INVALID,
            "CACHE_UNREADABLE",
            subject=path.name,
            blocking_for=("vector",),
        )
        return info
    except (CacheParameterError, ValueError):
        # Empty text or an out-of-range batch size: a caller bug, never a pass.
        report.add(
            "embedding_cache:coverage",
            STATUS_INVALID,
            "INVALID_CACHE_INPUT",
            subject="empty text or bad batch_size",
            blocking_for=("vector",),
        )
        return info

    info["coverage"] = inspection.to_dict()
    info["coverage"]["scope"] = cache_scope
    subject = f"{inspection.found_keys}/{inspection.unique_keys} keys"
    if inspection.ok:
        report.add("embedding_cache:coverage", STATUS_OK, "CACHE_COVERAGE_OK", subject=subject)
        return info
    if inspection.missing_keys:
        report.add(
            "embedding_cache:coverage",
            STATUS_MISSING,
            "CACHE_MISS",
            subject=f"{inspection.missing_count} missing of {inspection.unique_keys}",
            blocking_for=blocking,
        )
    if inspection.invalid_keys:
        report.add(
            "embedding_cache:coverage",
            STATUS_INVALID,
            "CACHE_INVALID_VECTOR",
            subject=f"{inspection.invalid_count} invalid of {inspection.unique_keys}",
            blocking_for=blocking,
        )
    if inspection.duplicate_keys:
        report.add(
            "embedding_cache:coverage",
            STATUS_INVALID,
            "CACHE_DUPLICATE_KEY",
            subject=f"{inspection.duplicate_count} duplicated of {inspection.unique_keys}",
            blocking_for=blocking,
        )
    return info


def _check_reranker_model(
    report: PreflightReport, model_path: Path | None
) -> dict[str, Any]:
    info: dict[str, Any] = {"model_path": str(model_path) if model_path else None}
    if model_path is None:
        report.add(
            "reranker_model",
            STATUS_MISSING,
            "MISSING_RERANKER_MODEL",
            subject="not configured",
            blocking_for=("reranker",),
        )
        return info
    if not model_path.is_dir():
        report.add(
            "reranker_model",
            STATUS_MISSING,
            "MISSING_RERANKER_MODEL",
            subject=str(model_path),
            blocking_for=("reranker",),
        )
        return info
    markers = [name for name in MODEL_MARKERS if (model_path / name).is_file()]
    if not markers:
        report.add(
            "reranker_model",
            STATUS_INVALID,
            "INVALID_RERANKER_MODEL",
            subject=str(model_path),
            blocking_for=("reranker",),
        )
        return info
    report.add("reranker_model", STATUS_OK, "OK", subject=str(model_path))
    identity: dict[str, Any] = {"markers": markers}
    config_path = model_path / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            identity["model_type"] = config.get("model_type")
            identity["architectures"] = config.get("architectures")
            identity["config_sha256"] = file_sha256(config_path)
        except (OSError, ValueError):
            identity["config_parse"] = "unreadable"
    info.update(identity)
    return info


def _check_cuda(
    report: PreflightReport, device: str, cuda_probe: Callable[[], bool]
) -> None:
    if not device.startswith("cuda"):
        report.add("cuda", STATUS_OK, "OK", subject=f"device={device} (no GPU required)")
        return
    if cuda_probe():
        report.add("cuda", STATUS_OK, "OK", subject=device)
    else:
        report.add(
            "cuda",
            STATUS_MISSING,
            "CUDA_UNAVAILABLE",
            subject=device,
            blocking_for=("reranker",),
        )


def run_preflight(
    *,
    project_root: str | Path,
    index_path: str | Path,
    dataset_path: str | Path,
    reranker_model_path: str | Path | None = None,
    device: str = "cpu",
    embedding_api_key_env: str | None = None,
    dependency_probe: Callable[[str], bool] | None = None,
    cuda_probe: Callable[[], bool] | None = None,
    env: Mapping[str, str] | None = None,
    python_version: tuple[int, ...] | None = None,
    cache_only: bool = False,
    embedding_cache_path: str | Path | None = None,
    embedding_model: str | None = None,
    embedding_dimension: int | None = None,
    chunking_config_path: str | Path | None = None,
    cache_check_texts: Iterable[str] | None = None,
    cache_scope: str = "queries",
    cache_batch_size: int = 500,
) -> dict[str, Any]:
    """Collect readiness facts. Never mutates the filesystem or the environment.

    ``cache_only`` switches the cache checks from advisory to blocking and drops
    the API-key requirement, because a cache-only run may not contact the API at
    all. Without a cache path the cache checks are omitted entirely, so the
    historical report shape is preserved.
    """

    import datetime as _dt

    if not isinstance(cache_only, bool):
        raise ValueError("cache_only must be boolean")
    probe = dependency_probe or _default_dependency_probe
    cuda = cuda_probe or _default_cuda_probe
    environment = os.environ if env is None else env
    version = tuple(python_version or sys.version_info[:3])

    report = PreflightReport(
        python_version=".".join(str(part) for part in version),
        platform=platform.platform(),
        checked_at=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    )
    root = Path(project_root).resolve()

    def _resolve(value: str | Path | None) -> Path | None:
        if value is None:
            return None
        path = Path(value)
        return path if path.is_absolute() else (root / path)

    _check_python(report, version)
    _check_dependencies(report, probe, VECTOR_DEPENDENCIES, group="vector")
    _check_dependencies(report, probe, RERANKER_DEPENDENCIES, group="reranker")

    index_info = _check_index(
        report,
        _resolve(index_path) or root,
        embedding_dimension=embedding_dimension,
        embedding_backend="openai-compatible",
    )
    dataset_info = _check_dataset(report, _resolve(dataset_path) or root)
    _check_embedding_credential(
        report, environment, embedding_api_key_env, cache_only=cache_only
    )
    identity_info = _check_embedding_identity(
        report,
        chunking_config_path=_resolve(chunking_config_path),
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
    )
    cache_info = _check_embedding_cache(
        report,
        cache_path=_resolve(embedding_cache_path),
        cache_only=cache_only,
        identity=identity_info,
        cache_check_texts=list(cache_check_texts) if cache_check_texts is not None else None,
        cache_scope=cache_scope,
        cache_batch_size=cache_batch_size,
    )
    model_info = _check_reranker_model(report, _resolve(reranker_model_path))
    _check_cuda(report, device, cuda)

    payload = report.to_dict()
    payload["index"] = index_info
    payload["dataset"] = dataset_info
    payload["reranker"] = model_info
    payload["device"] = device
    payload["recommended_python"] = ".".join(str(p) for p in RECOMMENDED_PYTHON)
    payload["cache_only"] = cache_only
    payload["embedding"] = identity_info
    payload["embedding_cache"] = cache_info
    return payload


def format_report(report: Mapping[str, Any]) -> str:
    """Human-readable rendering used by the CLI."""

    lines = [
        "=" * 72,
        "reranker A/B preflight (read-only, no download, no network)",
        "=" * 72,
        f"checked at   : {report.get('checked_at')}",
        f"python       : {report.get('python_version')} "
        f"(recommended {report.get('recommended_python')})",
        f"device        : {report.get('device')}",
        f"cache-only    : {report.get('cache_only')}",
        f"vector ready : {report.get('vector_ready')}",
        f"reranker ready: {report.get('reranker_ready')}",
        "-" * 72,
    ]
    items = report.get("items", [])
    # Fixed status codes can exceed any hard-coded width (cache-only emits a
    # deliberately long one), so the code column is sized from the data.
    code_width = max([len(str(item.get("code") or "")) + 2 for item in items] or [38])
    for item in items:
        subject = f" ({item['subject']})" if item.get("subject") else ""
        code = str(item.get("code") or "")
        lines.append(f"  [{item['status']:<7}] {code:<{code_width}}{item['name']}{subject}")
    vector_blockers = report.get("vector_blockers") or []
    reranker_blockers = report.get("reranker_blockers") or []
    if vector_blockers:
        lines.append("-" * 72)
        lines.append("vector baseline blockers: " + ", ".join(vector_blockers))
    if reranker_blockers:
        lines.append("reranker group blockers : " + ", ".join(reranker_blockers))
    lines.append("=" * 72)
    return "\n".join(lines)
