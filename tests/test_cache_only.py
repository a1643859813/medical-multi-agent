"""Cache-only (strict read-only) embedding cache: safety and coverage tests.

Every test builds its own SQLite database under ``tmp_path``. The real project
cache is never opened read-write, mutated, or used as a fixture.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from rag.api_embeddings import (
    CacheCorruptError,
    CacheDuplicateKeyError,
    CacheMissError,
    CacheNotFoundError,
    CacheParameterError,
    CacheReadOnlyViolation,
    CacheUnsupportedJournalError,
    OpenAICompatibleEmbedder,
    cache_key_for,
    count_cache_misses,
    inspect_cache,
    open_cache_read_only,
    read_only_uri,
    validate_vector,
    verify_cache_ready,
)

MODEL = "text-embedding-v4"
DIM = 8


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _vector(seed: float = 1.0, dim: int = DIM) -> list[float]:
    return [seed] + [0.0] * (dim - 1)


def _make_cache(path: Path, entries, *, primary_key: bool = True, dim: int = DIM) -> Path:
    """Build a local cache. ``entries`` is ``[(text, payload), ...]``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        if primary_key:
            db.execute(
                "CREATE TABLE embeddings (cache_key TEXT PRIMARY KEY, model TEXT NOT NULL, "
                "dimensions INTEGER NOT NULL, vector_json TEXT NOT NULL)"
            )
        else:
            db.execute(
                "CREATE TABLE embeddings (cache_key TEXT, model TEXT, dimensions INTEGER, "
                "vector_json TEXT)"
            )
        for text, payload in entries:
            if not isinstance(payload, str):
                payload = json.dumps(payload, separators=(",", ":"))
            db.execute(
                "INSERT INTO embeddings VALUES (?,?,?,?)",
                (cache_key_for(text, MODEL, dim), MODEL, dim, payload),
            )
        db.commit()
    return path


def _embedder(cache: Path, *, cache_only: bool = True, dim: int = DIM):
    return OpenAICompatibleEmbedder(
        base_url="https://api.invalid/v1",
        model=MODEL,
        api_key_env="TEST_CACHE_ONLY_KEY",
        dimensions=dim,
        batch_size=4,
        timeout_seconds=5,
        max_retries=0,
        cache_path=cache,
        cache_only=cache_only,
    )


def _fingerprint(path: Path) -> tuple[str, int]:
    return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns


def _sidecars(path: Path) -> list[str]:
    return sorted(
        candidate.name
        for suffix in ("-wal", "-shm", "-journal")
        for candidate in [path.with_name(path.name + suffix)]
        if candidate.exists()
    )


def _trailing_json(text: str) -> dict:
    """The CLI prints a human report first and a pretty JSON payload last."""

    lines = text.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip() == "{":
            return json.loads("\n".join(lines[index:]))
    raise AssertionError("no JSON payload found in CLI output")


class _RecordingConnection:
    """Counts SELECT statements so batching is observable without touching SQL."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self.selects = 0

    def execute(self, sql, parameters=()):
        if sql.lstrip().upper().startswith("SELECT"):
            self.selects += 1
        return self._connection.execute(sql, parameters)

    def close(self) -> None:
        self._connection.close()


# ---------------------------------------------------------------------------
# 1-2. URI construction for non-ASCII paths
# ---------------------------------------------------------------------------


def test_read_only_uri_percent_encodes_chinese_and_spaces():
    path = Path("D:/项目 目录/缓存 文件.sqlite3")

    uri = read_only_uri(path)

    assert uri.endswith("?mode=ro")
    assert uri.startswith("file:///")
    assert " " not in uri
    assert "%20" in uri
    assert "%" in uri


def test_chinese_and_space_path_cache_is_readable_and_never_created(tmp_path):
    cache = tmp_path / "中文 目录 2" / "缓存 文件.sqlite3"
    assert count_cache_misses([], cache, MODEL, DIM) == 0  # empty input: no open
    assert not cache.exists()

    _make_cache(cache, [("已缓存文本", _vector())])
    ready = verify_cache_ready(cache)
    assert ready["journal_mode"] == "delete"
    assert ready["table_present"] is True
    assert count_cache_misses(["已缓存文本"], cache, MODEL, DIM) == 0
    assert _sidecars(cache) == []


# ---------------------------------------------------------------------------
# 3-4. Empty and duplicated input
# ---------------------------------------------------------------------------


def test_empty_input_does_not_open_the_database(tmp_path):
    absent = tmp_path / "absent" / "cache.sqlite3"

    inspection = inspect_cache([], absent, MODEL, DIM)

    assert inspection.requested_texts == 0
    assert inspection.unique_keys == 0
    assert inspection.ok is True
    assert count_cache_misses([], absent, MODEL, DIM) == 0
    assert not absent.parent.exists()


def test_duplicate_texts_count_once_by_unique_cache_key(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("已知", _vector())])

    inspection = inspect_cache(["已知", "已知", "已知", "未知"], cache, MODEL, DIM)

    assert inspection.requested_texts == 4
    assert inspection.unique_keys == 2
    assert inspection.found_keys == 1
    assert inspection.missing_count == 1
    assert count_cache_misses(["已知", "已知", "未知", "未知"], cache, MODEL, DIM) == 1


# ---------------------------------------------------------------------------
# 5-6. Batch-size contract and real batching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 501, 1000, True, "500", None, 5.0])
def test_batch_size_out_of_range_is_rejected(tmp_path, bad):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("a", _vector())])

    with pytest.raises(CacheParameterError) as excinfo:
        count_cache_misses(["a"], cache, MODEL, DIM, batch_size=bad)

    assert isinstance(excinfo.value, ValueError)
    assert "batch_size" in str(excinfo.value)


@pytest.mark.parametrize("batch_size", [1, 500])
def test_batch_size_boundaries_are_accepted(tmp_path, batch_size):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("a", _vector())])

    assert count_cache_misses(["a"], cache, MODEL, DIM, batch_size=batch_size) == 0


def test_keys_are_queried_in_batches(tmp_path, monkeypatch):
    texts = [f"文本-{index}" for index in range(4)]
    cache = _make_cache(tmp_path / "cache.sqlite3", [(text, _vector()) for text in texts])

    connections: list[_RecordingConnection] = []
    real_open = open_cache_read_only

    def factory(path):
        recorded = _RecordingConnection(real_open(path))
        connections.append(recorded)
        return recorded

    monkeypatch.setattr("rag.api_embeddings.open_cache_read_only", factory)

    inspect_cache(texts, cache, MODEL, DIM, batch_size=1)
    inspect_cache(texts, cache, MODEL, DIM, batch_size=4)
    inspect_cache(texts, cache, MODEL, DIM, batch_size=500)

    assert [connection.selects for connection in connections] == [4, 1, 1]


# ---------------------------------------------------------------------------
# 7. Duplicate rows in the database
# ---------------------------------------------------------------------------


def test_duplicate_cache_key_is_never_counted_as_a_hit(tmp_path):
    cache = _make_cache(
        tmp_path / "cache.sqlite3",
        [("重复", _vector(1.0)), ("重复", _vector(2.0))],
        primary_key=False,
    )

    inspection = inspect_cache(["重复"], cache, MODEL, DIM)

    assert inspection.duplicate_count == 1
    assert inspection.found_keys == 0
    assert inspection.missing_count == 0
    assert inspection.ok is False
    assert inspection.error_counts["duplicate_key"] == 1
    # The key exists, so it is not "missing"; it is simply unusable.
    assert count_cache_misses(["重复"], cache, MODEL, DIM) == 0
    with pytest.raises(CacheDuplicateKeyError):
        _embedder(cache).embed_query("重复")


# ---------------------------------------------------------------------------
# 8-9. Zero network, zero creation
# ---------------------------------------------------------------------------


def test_cache_miss_fails_without_any_network_call(tmp_path, monkeypatch):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("已知", _vector())])

    def forbidden(*args, **kwargs):
        raise AssertionError("cache-only mode must never call the embedding API")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)

    embedder = _embedder(cache)
    with pytest.raises(CacheMissError) as excinfo:
        embedder.embed_documents(["已知", "已知", "缺失"])

    assert len(excinfo.value.missing) == 1
    assert embedder.api_calls == 0
    assert embedder.cache_writes == 0
    # Hits are counted per requested text, so the duplicate counts twice.
    assert embedder.cache_hits == 2


def test_cache_only_never_creates_file_or_directory(tmp_path):
    missing_dir = tmp_path / "cache" / "nested"
    target = missing_dir / "embeddings.sqlite3"

    with pytest.raises(CacheNotFoundError):
        _embedder(target)

    assert not target.exists()
    assert not missing_dir.exists()


def test_cache_only_does_not_create_tables(tmp_path):
    cache = tmp_path / "cache.sqlite3"
    with closing(sqlite3.connect(cache)) as db:
        db.execute("CREATE TABLE unrelated (value TEXT)")
        db.commit()

    with pytest.raises(CacheCorruptError):
        _embedder(cache)

    with closing(sqlite3.connect(cache)) as db:
        tables = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    assert tables == ["unrelated"]


# ---------------------------------------------------------------------------
# 10-11. File fingerprint, sidecars, read-only guards
# ---------------------------------------------------------------------------


def test_cache_only_leaves_bytes_and_mtime_unchanged(tmp_path):
    texts = [f"病例-{index}" for index in range(5)]
    cache = _make_cache(tmp_path / "cache.sqlite3", [(text, _vector()) for text in texts])
    before_bytes, before_mtime = _fingerprint(cache)

    embedder = _embedder(cache)
    for text in texts:
        assert len(embedder.embed_documents([text])[0]) == DIM
    # A miss must fail without repairing or rewriting anything.
    with pytest.raises(CacheMissError):
        embedder.embed_documents(["未缓存"])
    inspect_cache(texts + ["未缓存"], cache, MODEL, DIM)

    after_bytes, after_mtime = _fingerprint(cache)
    assert after_bytes == before_bytes
    assert after_mtime == before_mtime
    assert _sidecars(cache) == []


def test_read_only_connection_refuses_writes(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("a", _vector())])
    before = _fingerprint(cache)

    with closing(open_cache_read_only(cache)) as connection:
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute("INSERT INTO embeddings VALUES ('k','m',8,'[]')")
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute("DELETE FROM embeddings")

    assert _fingerprint(cache) == before
    assert _sidecars(cache) == []


def test_cache_only_guards_write_and_request_paths(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("a", _vector())])
    embedder = _embedder(cache)

    with pytest.raises(CacheReadOnlyViolation):
        embedder._write({"k": _vector()})
    with pytest.raises(CacheReadOnlyViolation):
        embedder._request(["a"])


# ---------------------------------------------------------------------------
# 12-16. WAL detection and header validation
# ---------------------------------------------------------------------------


def _make_closed_wal_cache(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE embeddings (cache_key TEXT PRIMARY KEY, model TEXT NOT NULL, "
            "dimensions INTEGER NOT NULL, vector_json TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO embeddings VALUES (?,?,?,?)",
            (cache_key_for("wal-文本", MODEL, DIM), MODEL, DIM, json.dumps(_vector())),
        )
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    # Simulate a cleanly closed WAL database: the mode flag stays in the header
    # while the sidecars are gone.
    for suffix in ("-wal", "-shm"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()
    return path


def test_wal_header_is_rejected_before_sqlite_connects(tmp_path, monkeypatch):
    cache = _make_closed_wal_cache(tmp_path / "wal.sqlite3")
    header = cache.read_bytes()[:100]
    assert header[18] == 2 or header[19] == 2, "fixture must be a real WAL database"
    assert _sidecars(cache) == []

    connect_calls: list[object] = []
    real_connect = sqlite3.connect

    def spy(*args, **kwargs):
        connect_calls.append(args[0] if args else kwargs.get("database"))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr("rag.api_embeddings.sqlite3.connect", spy)

    with pytest.raises(CacheUnsupportedJournalError):
        open_cache_read_only(cache)
    with pytest.raises(CacheUnsupportedJournalError):
        inspect_cache(["wal-文本"], cache, MODEL, DIM)
    with pytest.raises(CacheUnsupportedJournalError):
        _embedder(cache)

    # The header check happens before SQLite is ever asked to open the file.
    assert connect_calls == []
    # SQLite was never allowed to touch the file, so no sidecar came back.
    assert _sidecars(cache) == []


@pytest.mark.parametrize("suffix", ["-wal", "-shm"])
def test_wal_sidecar_is_rejected(tmp_path, suffix):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("a", _vector())])
    sidecar = cache.with_name(cache.name + suffix)
    sidecar.write_bytes(b"")

    with pytest.raises(CacheUnsupportedJournalError):
        open_cache_read_only(cache)
    assert sidecar.exists()


def test_hot_rollback_journal_is_rejected(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("a", _vector())])
    journal = cache.with_name(cache.name + "-journal")
    journal.write_bytes(b"")

    with pytest.raises(CacheReadOnlyViolation):
        open_cache_read_only(cache)


@pytest.mark.parametrize("payload", [b"", b"not a sqlite database" * 10])
def test_non_sqlite_file_is_rejected(tmp_path, payload):
    cache = tmp_path / "fake.sqlite3"
    cache.write_bytes(payload)

    with pytest.raises(CacheCorruptError):
        open_cache_read_only(cache)


def test_unsupported_journal_version_is_rejected(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("a", _vector())])
    raw = bytearray(cache.read_bytes())
    raw[18] = 3  # neither legacy (1) nor WAL (2)
    cache.write_bytes(bytes(raw))

    with pytest.raises(CacheUnsupportedJournalError):
        open_cache_read_only(cache)


# ---------------------------------------------------------------------------
# 17-19. Vector validation
# ---------------------------------------------------------------------------


def test_invalid_vectors_are_classified_without_repair(tmp_path):
    cache = _make_cache(
        tmp_path / "cache.sqlite3",
        [
            ("坏JSON", "not-json-at-all"),
            ("错维度", _vector(dim=DIM)[:-1]),
            ("NaN", json.dumps([float("nan")] + [0.0] * (DIM - 1))),
            ("全零", [0.0] * DIM),
            ("非数字", ["x"] + [0.0] * (DIM - 1)),
        ],
    )
    before = _fingerprint(cache)

    inspection = inspect_cache(
        ["坏JSON", "错维度", "NaN", "全零", "非数字"], cache, MODEL, DIM
    )

    assert inspection.invalid_count == 5
    assert inspection.found_keys == 0
    assert inspection.ok is False
    assert inspection.error_counts == {
        "invalid_json": 1,
        "dimension_mismatch": 1,
        "non_finite": 1,
        "zero_norm": 1,
        "non_numeric": 1,
    }
    assert _fingerprint(cache) == before
    assert _sidecars(cache) == []


def test_embedder_refuses_a_corrupt_cached_vector(tmp_path, monkeypatch):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("坏JSON", "{oops")])

    def forbidden(*args, **kwargs):
        raise AssertionError("cache-only mode must never call the embedding API")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    embedder = _embedder(cache)

    with pytest.raises(CacheCorruptError):
        embedder.embed_query("坏JSON")
    assert embedder.api_calls == 0
    assert embedder.cache_writes == 0


def test_validate_vector_reports_each_failure_mode():
    assert validate_vector(_vector(), DIM) is None
    assert validate_vector("nope", DIM) == "not_a_list"
    assert validate_vector([1.0], DIM) == "dimension_mismatch"
    assert validate_vector([True] + [0.0] * (DIM - 1), DIM) == "non_numeric"
    assert validate_vector([float("nan")] + [0.0] * (DIM - 1), DIM) == "non_finite"
    assert validate_vector([float("inf")] + [0.0] * (DIM - 1), DIM) == "non_finite"
    assert validate_vector([0.0] * DIM, DIM) == "zero_norm"


# ---------------------------------------------------------------------------
# 20-24. Preflight integration
# ---------------------------------------------------------------------------


def _preflight_fixture(root: Path, queries, cache_path: Path, *, dim: int = DIM):
    index_dir = root / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").write_text(
        json.dumps({"chunk_count": 2, "embedding_dimension": dim}), encoding="utf-8"
    )
    (index_dir / "chunks.jsonl").write_text("{}\n", encoding="utf-8")
    (index_dir / "index.faiss").write_bytes(b"placeholder")
    dataset = root / "cases.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps(
                {
                    "case_id": f"c{index}",
                    "query": query,
                    "expected_doc_id": "d1",
                    "evidence_terms": ["t"],
                }
            )
            for index, query in enumerate(queries)
        )
        + "\n",
        encoding="utf-8",
    )
    return index_dir, dataset


def _run_preflight(root: Path, index_dir: Path, dataset: Path, cache: Path, **overrides):
    from evaluation.preflight import run_preflight

    kwargs = dict(
        project_root=root,
        index_path=str(index_dir),
        dataset_path=str(dataset),
        reranker_model_path=None,
        device="cpu",
        embedding_api_key_env="SEMANTIC_CHUNK_API_KEY",
        dependency_probe=lambda name: True,
        cuda_probe=lambda: False,
        env={},
        python_version=(3, 11, 0),
        cache_only=True,
        embedding_cache_path=str(cache),
        embedding_model=MODEL,
        embedding_dimension=DIM,
        cache_check_texts=["问题一", "问题二"],
        cache_scope="benchmark_queries",
    )
    kwargs.update(overrides)
    return run_preflight(**kwargs)


def _codes(report) -> set[str]:
    return {item["code"] for item in report["items"]}


def test_preflight_blocks_on_cache_miss_in_cache_only(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("问题一", _vector())])
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一", "问题二"], cache)

    report = _run_preflight(tmp_path, index_dir, dataset, cache)

    assert report["vector_ready"] is False
    assert "CACHE_MISS" in _codes(report)
    coverage = report["embedding_cache"]["coverage"]
    assert coverage["unique_keys"] == 2
    assert coverage["missing_count"] == 1
    assert "missing_keys" in coverage


def test_preflight_passes_with_full_coverage_and_no_api_key(tmp_path):
    cache = _make_cache(
        tmp_path / "cache.sqlite3",
        [("问题一", _vector()), ("问题二", _vector(2.0))],
    )
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一", "问题二"], cache)

    report = _run_preflight(tmp_path, index_dir, dataset, cache)

    assert report["vector_ready"] is True
    assert "CACHE_COVERAGE_OK" in _codes(report)
    assert "EMBEDDING_CREDENTIAL_UNUSED_IN_CACHE_ONLY" in _codes(report)
    assert "MISSING_EMBEDDING_CREDENTIAL" not in _codes(report)
    assert report["cache_only"] is True


def test_preflight_still_requires_credential_outside_cache_only(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("问题一", _vector())])
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一"], cache)

    report = _run_preflight(
        tmp_path,
        index_dir,
        dataset,
        cache,
        cache_only=False,
        embedding_api_key_env="SEMANTIC_CHUNK_API_KEY",
        env={},
    )

    assert "MISSING_EMBEDDING_CREDENTIAL" in _codes(report)
    assert report["vector_ready"] is False


def test_preflight_reports_identity_mismatch_with_chunking_config(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("问题一", _vector())])
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一"], cache)
    config = tmp_path / "config" / "semantic_chunking.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "base_url": "https://api.invalid/v1",
                "model": MODEL,
                "embedding_dimensions": DIM,
            }
        ),
        encoding="utf-8",
    )

    report = _run_preflight(
        tmp_path,
        index_dir,
        dataset,
        cache,
        chunking_config_path=str(config),
        embedding_dimension=DIM * 2,
    )

    assert "EMBEDDING_IDENTITY_MISMATCH" in _codes(report)
    assert report["vector_ready"] is False
    assert report["embedding"]["dimension"] == DIM * 2


def test_preflight_uses_chunking_config_when_cli_omits_identity(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("问题一", _vector())])
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一"], cache)
    config = tmp_path / "semantic_chunking.json"
    config.write_text(
        json.dumps({"base_url": "https://api.invalid/v1", "model": MODEL, "embedding_dimensions": DIM}),
        encoding="utf-8",
    )

    report = _run_preflight(
        tmp_path,
        index_dir,
        dataset,
        cache,
        chunking_config_path=str(config),
        embedding_model=None,
        embedding_dimension=None,
        cache_check_texts=["问题一"],
    )

    assert report["embedding"]["source"] == "chunking_config"
    assert report["embedding"]["dimension"] == DIM
    assert report["vector_ready"] is True


def test_preflight_blocks_on_invalid_vector_and_wal_cache(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("问题一", "{broken")])
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一", "问题二"], cache)

    report = _run_preflight(tmp_path, index_dir, dataset, cache)

    assert "CACHE_INVALID_VECTOR" in _codes(report)
    assert report["vector_ready"] is False

    wal = _make_closed_wal_cache(tmp_path / "wal.sqlite3")
    wal_report = _run_preflight(tmp_path, index_dir, dataset, wal)
    assert "CACHE_WAL_NOT_ALLOWED" in _codes(wal_report)
    assert wal_report["vector_ready"] is False


def test_preflight_reports_invalid_cache_input(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("问题一", _vector())])
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一"], cache)

    report = _run_preflight(
        tmp_path, index_dir, dataset, cache, cache_check_texts=["问题一", "  "]
    )

    assert "INVALID_CACHE_INPUT" in _codes(report)
    assert report["vector_ready"] is False


# ---------------------------------------------------------------------------
# F1/F2/F5/F6 regression tests (final review fixes)
# ---------------------------------------------------------------------------


def test_f1_corrupt_cache_reports_clean_error_not_traceback(tmp_path):
    # A file that is not a SQLite database must surface a fixed code, not an
    # uncaught sqlite3.OperationalError traceback.
    bad = tmp_path / "bad.sqlite3"
    bad.write_bytes(b"not a sqlite database at all, only garbage bytes")
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一"], bad)

    report = _run_preflight(tmp_path, index_dir, dataset, bad)

    assert report["vector_ready"] is False
    assert "CACHE_UNREADABLE" in _codes(report)


def test_f2_hot_journal_reports_read_only_violation(tmp_path):
    # A hot rollback journal is a CacheReadOnlyViolation; preflight must map it
    # to a fixed code instead of leaking the exception.
    cache = _make_cache(tmp_path / "cache.sqlite3", [("问题一", _vector())])
    (cache.parent / (cache.name + "-journal")).write_bytes(b"hot journal")
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一"], cache)

    report = _run_preflight(tmp_path, index_dir, dataset, cache)

    assert report["vector_ready"] is False
    assert "CACHE_READ_ONLY_VIOLATION" in _codes(report)


def test_f5_index_manifest_dimension_mismatch_blocks(tmp_path):
    # The manifest dimension must be compared against the CLI/config identity.
    cache = _make_cache(tmp_path / "cache.sqlite3", [("问题一", _vector())])
    # manifest declares DIM, CLI declares a different dimension.
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一"], cache, dim=DIM)
    report = _run_preflight(
        tmp_path, index_dir, dataset, cache, embedding_dimension=DIM * 2
    )

    assert "INDEX_DIMENSION_MISMATCH" in _codes(report)
    assert report["vector_ready"] is False


def test_f6_sidecar_check_uses_resolved_symlink_path(tmp_path):
    # A symlinked cache must have its sidecars checked next to the *real* file,
    # not next to the link, otherwise a -wal sidecar could slip through.
    import os

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    cache = _make_cache(real_dir / "cache.sqlite3", [("问题一", _vector())])
    # Open a WAL connection to force a -wal/-shm sidecar next to the real file.
    db = sqlite3.connect(cache)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "INSERT INTO embeddings VALUES (?,?,?,?)",
        (cache_key_for("问题二", MODEL, DIM), MODEL, DIM, json.dumps(_vector(), separators=(",", ":"))),
    )
    db.commit()

    link_dir = tmp_path / "link"
    link_dir.mkdir()
    link = link_dir / "cache_link.sqlite3"
    try:
        os.symlink(cache, link)
    except OSError:
        pytest.skip("symlinks not available on this platform")

    try:
        from rag.api_embeddings import CacheUnsupportedJournalError, open_cache_read_only

        with pytest.raises(CacheUnsupportedJournalError):
            open_cache_read_only(link)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 25-26. Default (read/write) mode must not regress
# ---------------------------------------------------------------------------


class _Response:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return self._payload


def test_default_mode_writes_then_reuses_the_cache(tmp_path, monkeypatch):
    cache = tmp_path / "new" / "cache.sqlite3"
    calls: list[int] = []
    monkeypatch.setenv("TEST_CACHE_ONLY_KEY", "secret-for-test")

    def fake_urlopen(request, timeout):
        calls.append(1)
        return _Response({"data": [{"index": 0, "embedding": _vector()}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    first = _embedder(cache, cache_only=False)
    assert first.embed_query("新文本") == [1.0] + [0.0] * (DIM - 1)
    assert first.api_calls == 1
    assert first.cache_writes == 1

    second = _embedder(cache, cache_only=False)
    assert second.embed_query("新文本") == [1.0] + [0.0] * (DIM - 1)
    assert second.api_calls == 0
    assert second.cache_hits == 1
    assert len(calls) == 1


def test_cache_only_hits_are_reported_without_writes(tmp_path):
    cache = _make_cache(tmp_path / "cache.sqlite3", [("甲", _vector()), ("乙", _vector(2.0))])
    embedder = _embedder(cache)

    vectors = embedder.embed_documents(["甲", "甲", "乙"])

    assert len(vectors) == 3
    assert embedder.api_calls == 0
    assert embedder.cache_writes == 0
    assert embedder.cache_hits == 3


# ---------------------------------------------------------------------------
# 27-30. Index builder and A/B CLI consistency
# ---------------------------------------------------------------------------


class _RecordingStore:
    backend_name = "recording-store"

    def __init__(self) -> None:
        self.chunks = []
        self.vectors = []
        self.manifest = None

    @property
    def count(self):
        return len(self.chunks)

    @property
    def dimension(self):
        return len(self.vectors[0]) if self.vectors else None

    def add(self, chunks, embeddings):
        self.chunks.extend(chunks)
        self.vectors.extend(embeddings)

    def set_manifest(self, manifest):
        self.manifest = manifest

    def save(self, index_dir):
        Path(index_dir, "store.saved").write_text("ok", encoding="utf-8")


def _write_chunks(path: Path, texts) -> Path:
    rows = [
        {
            "chunk_id": f"chunk-{index}",
            "doc_id": "doc-1",
            "text": text,
            "title": "Test guideline",
            "section_path": ["Section"],
            "chunk_index": index,
            "char_start": 0,
            "char_end": len(text),
            "metadata": {},
        }
        for index, text in enumerate(texts)
    ]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return path


def test_index_builder_cache_only_fails_before_writing_anything(tmp_path, capsys):
    from rag.build_precomputed_index import main

    chunks = _write_chunks(tmp_path / "chunks.jsonl", ["甲文本", "乙文本"])
    cache = _make_cache(tmp_path / "cache.sqlite3", [("甲文本", _vector())])
    before = _fingerprint(cache)
    output = tmp_path / "index"

    code = main(
        [
            "--chunks", str(chunks),
            "--index-dir", str(output),
            "--cache", str(cache),
            "--base-url", "https://api.invalid/v1",
            "--model", MODEL,
            "--dimensions", str(DIM),
            "--cache-only",
        ],
        store_cls=_RecordingStore,
    )

    assert code == 1
    assert not output.exists()
    payload = _trailing_json(capsys.readouterr().out)
    assert payload["status"] == "CACHE_INCOMPLETE"
    assert payload["cache_precheck"]["missing_count"] == 1
    assert _fingerprint(cache) == before
    assert _sidecars(cache) == []


def test_index_builder_cache_only_builds_without_network_or_cache_write(tmp_path, capsys, monkeypatch):
    from rag.build_precomputed_index import main

    chunks = _write_chunks(tmp_path / "chunks.jsonl", ["甲文本", "乙文本"])
    cache = _make_cache(
        tmp_path / "cache.sqlite3", [("甲文本", _vector()), ("乙文本", _vector(2.0))]
    )
    before = _fingerprint(cache)
    store = _RecordingStore()
    output = tmp_path / "index"

    def forbidden(*args, **kwargs):
        raise AssertionError("cache-only build must never call the embedding API")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)

    code = main(
        [
            "--chunks", str(chunks),
            "--index-dir", str(output),
            "--cache", str(cache),
            "--base-url", "https://api.invalid/v1",
            "--model", MODEL,
            "--dimensions", str(DIM),
            "--cache-only",
        ],
        store_cls=lambda: store,
    )

    assert code == 0
    assert store.count == 2
    payload = _trailing_json(capsys.readouterr().out)
    assert payload["cache_only"] is True
    assert payload["cache_precheck"]["found_keys"] == 2
    assert payload["api_calls"] in (0, None)
    assert payload["cache_writes"] in (0, None)
    assert _fingerprint(cache) == before
    assert _sidecars(cache) == []


def test_index_builder_dimension_drives_the_cache_key(tmp_path, capsys):
    """A dimension mismatch must miss: proof that --dimensions really feeds the key."""

    from rag.build_precomputed_index import main

    chunks = _write_chunks(tmp_path / "chunks.jsonl", ["甲文本"])
    cache = _make_cache(tmp_path / "cache.sqlite3", [("甲文本", _vector())])
    output = tmp_path / "index"

    code = main(
        [
            "--chunks", str(chunks),
            "--index-dir", str(output),
            "--cache", str(cache),
            "--base-url", "https://api.invalid/v1",
            "--model", MODEL,
            "--dimensions", str(DIM * 2),
            "--cache-only",
        ],
        store_cls=_RecordingStore,
    )

    assert code == 1
    assert not output.exists()
    payload = _trailing_json(capsys.readouterr().out)
    assert payload["status"] == "CACHE_INCOMPLETE"
    assert payload["cache_precheck"]["missing_count"] == 1


def test_ab_cli_preflight_only_reports_cache_only_identity(tmp_path, capsys):
    from evaluation.reranker_ab import main as ab_main

    cache = _make_cache(
        tmp_path / "cache" / "cache.sqlite3",
        [("问题一", _vector(dim=1024)), ("问题二", _vector(2.0, dim=1024))],
        dim=1024,
    )
    index_dir, dataset = _preflight_fixture(tmp_path, ["问题一", "问题二"], cache, dim=1024)
    config = tmp_path / "config" / "semantic_chunking.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "base_url": "https://api.invalid/v1",
                "model": MODEL,
                "embedding_dimensions": 1024,
            }
        ),
        encoding="utf-8",
    )

    code = ab_main(
        [
            "--project-root", str(tmp_path),
            "--index-dir", "index",
            "--dataset", "cases.jsonl",
            "--embedding-cache", "cache/cache.sqlite3",
            "--embedding-dimension", "1024",
            "--chunking-config", "config/semantic_chunking.json",
            "--cache-only",
            "--preflight-only",
        ]
    )

    assert code == 0
    output = capsys.readouterr().out
    report = json.loads(output[output.rindex("\n{"):].strip())
    assert report["cache_only"] is True
    assert report["embedding"]["model"] == MODEL
    assert report["embedding"]["dimension"] == 1024
    assert report["embedding"]["source"] == "cli"
    assert "CACHE_COVERAGE_OK" in {item["code"] for item in report["items"]}
    assert "EMBEDDING_IDENTITY_MISMATCH" not in {item["code"] for item in report["items"]}


def test_ab_cli_identity_helper_flags_disagreement():
    from evaluation.reranker_ab import _resolve_embedding_identity

    consistent, detail = _resolve_embedding_identity(
        embedder_model=MODEL,
        embedder_dimension=1024,
        cli_model=MODEL,
        cli_dimension=1024,
    )
    assert consistent is True
    assert detail["embedder_dimension"] == 1024

    consistent, detail = _resolve_embedding_identity(
        embedder_model=MODEL,
        embedder_dimension=768,
        cli_model=MODEL,
        cli_dimension=1024,
    )
    assert consistent is False
    assert detail["embedder_dimension"] == 768
