"""OpenAI-compatible retrieval embeddings with a persistent safe cache.

The cache stores one row per ``sha256(model, dimension, text)`` key. The source
text is never persisted, only its hash and the vector.

Two operating modes exist:

* **read/write** (default) — the historical behaviour: return cached vectors,
  request the missing ones from the embedding API, persist the result.
* **cache-only** (``cache_only=True``) — a strict read-only mode used to prove
  that an evaluation run reproduces offline. It never creates the cache file or
  its directory, never creates tables, never writes, never contacts the network,
  and fails immediately on a cache miss.

Why WAL is rejected
-------------------
SQLite can enforce ``mode=ro`` for the *connection*, but a database whose file
header still declares WAL (byte 18 or 19 equal to ``2``) is not proven
read-only by that flag alone: SQLite may need to create ``-shm``/``-wal``
sidecars or recover a log before it can serve a consistent snapshot. Cache-only
therefore validates the raw SQLite file header *before* any connection exists,
refuses a WAL database even when no sidecar is on disk, refuses any existing
``-wal``/``-shm`` sidecar, and only then opens ``mode=ro`` and re-checks
``PRAGMA journal_mode``.

Concurrency contract
--------------------
While a cache-only run is active, **no other process may write to the cache
file**. SQLite only guarantees consistency per statement; a concurrent writer
could switch the journal mode or replace rows between validation and read.
Every cache-only failure mode above is therefore fail-closed instead of
best-effort.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
import urllib.request
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# Fixed constants
# ---------------------------------------------------------------------------

SQLITE_MAGIC = b"SQLite format 3\x00"
SQLITE_HEADER_SIZE = 100
JOURNAL_LEGACY = 1
JOURNAL_WAL = 2
MAX_BATCH_SIZE = 500
DEFAULT_BATCH_SIZE = 500
CACHE_TABLE = "embeddings"
CACHE_COLUMNS = ("cache_key", "model", "dimensions", "vector_json")
SIDECAR_SUFFIXES = ("-wal", "-shm")

VECTOR_OK = "ok"
ERROR_INVALID_JSON = "invalid_json"
ERROR_NOT_A_LIST = "not_a_list"
ERROR_DIMENSION_MISMATCH = "dimension_mismatch"
ERROR_NON_NUMERIC = "non_numeric"
ERROR_NON_FINITE = "non_finite"
ERROR_ZERO_NORM = "zero_norm"
ERROR_DUPLICATE_KEY = "duplicate_key"

VECTOR_ERROR_CODES = (
    ERROR_INVALID_JSON,
    ERROR_NOT_A_LIST,
    ERROR_DIMENSION_MISMATCH,
    ERROR_NON_NUMERIC,
    ERROR_NON_FINITE,
    ERROR_ZERO_NORM,
    ERROR_DUPLICATE_KEY,
)


# ---------------------------------------------------------------------------
# Exceptions — one fixed class per failure mode, no free-form text
# ---------------------------------------------------------------------------


class EmbeddingCacheError(RuntimeError):
    """Base class for every cache-only failure."""


class CacheNotFoundError(EmbeddingCacheError):
    """The cache file (or its directory) does not exist."""


class CacheCorruptError(EmbeddingCacheError):
    """The cache file is not a usable embedding cache."""


class CacheUnsupportedJournalError(EmbeddingCacheError):
    """The cache uses WAL or another journal format cache-only cannot prove safe."""


class CacheReadOnlyViolation(EmbeddingCacheError):
    """Cache-only mode was about to write, delete or recover a journal."""


class CacheDuplicateKeyError(EmbeddingCacheError):
    """One cache key is stored more than once; no row may be chosen arbitrarily."""


class CacheParameterError(EmbeddingCacheError, ValueError):
    """A caller-supplied cache parameter is out of bounds."""


class CacheMissError(EmbeddingCacheError):
    """One or more required vectors are absent from the cache."""

    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = tuple(missing)
        super().__init__(
            f"embedding cache miss for {len(self.missing)} unique cache key(s)"
        )


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Return the cached form of a text; the cache key is computed from it."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("embedding text must be non-empty")
    return text.strip()


def cache_key_for(text: str, model: str, dimension: int) -> str:
    """Byte-identical to the historical key formula; changing it would orphan the cache."""

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be non-empty")
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise ValueError("dimension must be an integer")
    payload = json.dumps(
        [model.strip(), dimension, clean_text(text)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_vector(value: Any, dimension: int) -> str | None:
    """Validate a stored vector without mutating it.

    Returns ``None`` when the vector is usable, otherwise one fixed error code.
    Checks, in order: list-ness, dimension, numeric type, finiteness, non-zero
    norm. The vector is **not** normalised here; normalisation belongs to the
    read path so stored bytes are never altered.
    """

    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        return ERROR_DIMENSION_MISMATCH
    if not isinstance(value, list):
        return ERROR_NOT_A_LIST
    if len(value) != dimension:
        return ERROR_DIMENSION_MISMATCH
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return ERROR_NON_NUMERIC
    if any(not math.isfinite(float(item)) for item in value):
        return ERROR_NON_FINITE
    if math.sqrt(sum(float(item) ** 2 for item in value)) == 0.0:
        return ERROR_ZERO_NORM
    return None


def read_only_uri(path: str | Path) -> str:
    """Build a percent-encoded ``mode=ro`` URI that survives non-ASCII paths."""

    return f"{Path(path).resolve().as_uri()}?mode=ro"


def _validate_batch_size(batch_size: Any) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise CacheParameterError(
            f"batch_size must be an integer in [1, {MAX_BATCH_SIZE}]"
        )
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise CacheParameterError(
            f"batch_size must be an integer in [1, {MAX_BATCH_SIZE}]"
        )
    return batch_size


def _batches(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _canonical_cache_path(path: str | Path) -> Path:
    """Return the fully-resolved cache path used by every security check.

    Sidecar and header checks must inspect the *resolved* file location, not the
    caller-supplied spelling.  A symlinked cache (or a path containing ``..`` or
    a symlinked directory) would otherwise let a ``-wal``/``-shm`` sidecar sit
    next to the real file while the check looks next to the link, defeating the
    fail-closed contract.
    """

    return Path(path).resolve()


def _assert_no_sidecars(path: Path) -> None:
    for suffix in SIDECAR_SUFFIXES:
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists():
            raise CacheUnsupportedJournalError(
                f"embedding cache has a {suffix} sidecar; cache-only mode refuses it"
            )
    hot_journal = path.with_name(path.name + "-journal")
    if hot_journal.exists():
        raise CacheReadOnlyViolation(
            "embedding cache has a hot rollback journal; another process may be writing"
        )


def assert_legacy_journal_header(path: str | Path) -> tuple[int, int]:
    """Read the SQLite header before any connection exists.

    Returns ``(write_version, read_version)``. Both must be ``1`` (legacy
    rollback journal). This is the only check that can reject an already closed
    WAL database: after a clean shutdown the header still carries ``2`` while
    the ``-wal`` sidecar has been removed.
    """

    target = _canonical_cache_path(path)
    if not target.is_file():
        raise CacheNotFoundError("embedding cache file does not exist")
    try:
        with target.open("rb") as handle:
            header = handle.read(SQLITE_HEADER_SIZE)
    except OSError as exc:
        raise CacheNotFoundError("embedding cache file is not readable") from exc
    if len(header) < SQLITE_HEADER_SIZE or not header.startswith(SQLITE_MAGIC):
        raise CacheCorruptError("embedding cache is not a SQLite 3 database")
    write_version, read_version = header[18], header[19]
    for version in (write_version, read_version):
        if version == JOURNAL_WAL:
            raise CacheUnsupportedJournalError(
                "embedding cache is a WAL database; cache-only mode refuses it"
            )
        if version != JOURNAL_LEGACY:
            raise CacheUnsupportedJournalError(
                f"embedding cache uses unsupported journal format {version}"
            )
    return write_version, read_version


def open_cache_read_only(path: str | Path) -> sqlite3.Connection:
    """Open an existing cache strictly read-only, or fail closed.

    Order matters: sidecars and the raw header are checked before SQLite is
    allowed to touch the file, so a WAL database is rejected without SQLite ever
    getting the chance to create ``-shm``/``-wal``. The returned connection is
    closed on every failure path; callers own it on success.
    """

    target = _canonical_cache_path(path)
    if not target.is_file():
        raise CacheNotFoundError("embedding cache file does not exist")
    _assert_no_sidecars(target)
    assert_legacy_journal_header(target)
    try:
        connection = sqlite3.connect(
            read_only_uri(target),
            uri=True,
            timeout=0.0,
            isolation_level=None,
        )
    except sqlite3.Error as exc:
        raise CacheCorruptError("embedding cache cannot be opened read-only") from exc
    try:
        row = connection.execute("PRAGMA journal_mode").fetchone()
        mode = str(row[0]).strip().lower() if isinstance(row, tuple) and row else ""
        if mode == "wal":
            raise CacheUnsupportedJournalError(
                "embedding cache reports WAL journal mode; cache-only mode refuses it"
            )
        if mode != "delete":
            raise CacheUnsupportedJournalError(
                f"embedding cache journal mode {mode or 'unknown'} is not supported"
            )
        # Second layer: even a mistaken write statement cannot mutate the file.
        connection.execute("PRAGMA query_only = ON")
    except BaseException:
        connection.close()
        raise
    return connection


def verify_cache_ready(path: str | Path) -> dict[str, Any]:
    """Prove the cache is readable and holds the expected table. Never writes."""

    target = _canonical_cache_path(path)
    try:
        with closing(open_cache_read_only(target)) as connection:
            table = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
                (CACHE_TABLE,),
            ).fetchone()
            if table is None:
                raise CacheCorruptError("embedding cache table is missing")
            columns = [
                str(row[1])
                for row in connection.execute(f"PRAGMA table_info({CACHE_TABLE})").fetchall()
            ]
            if "cache_key" not in columns or "vector_json" not in columns:
                raise CacheCorruptError("embedding cache schema is incompatible")
            journal = connection.execute("PRAGMA journal_mode").fetchone()
    except sqlite3.Error as exc:
        raise CacheCorruptError("embedding cache cannot be queried read-only") from exc
    return {
        "path": str(target),
        "journal_mode": str(journal[0]).lower() if journal else None,
        "table_present": True,
        "columns": columns,
        "size_bytes": target.stat().st_size,
    }


def _decode_payload(payload: Any, dimension: int) -> tuple[Any, str | None]:
    try:
        value = json.loads(payload)
    except (TypeError, ValueError):
        return None, ERROR_INVALID_JSON
    code = validate_vector(value, dimension)
    if code is not None:
        return None, code
    return value, None


# ---------------------------------------------------------------------------
# Read-only inspection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheInspection:
    """Read-only facts about cache coverage for one batch of texts.

    ``found`` counts keys stored exactly once with a usable vector. A duplicated
    key is never counted as a hit and never resolved to an arbitrary row.
    """

    scope: str
    requested_texts: int
    unique_keys: int
    found_keys: int
    missing_keys: tuple[str, ...] = ()
    invalid_keys: tuple[str, ...] = ()
    duplicate_keys: tuple[str, ...] = ()
    error_counts: dict[str, int] = field(default_factory=dict)

    @property
    def missing_count(self) -> int:
        return len(self.missing_keys)

    @property
    def invalid_count(self) -> int:
        return len(self.invalid_keys)

    @property
    def duplicate_count(self) -> int:
        return len(self.duplicate_keys)

    @property
    def ok(self) -> bool:
        return not (self.missing_keys or self.invalid_keys or self.duplicate_keys)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "requested_texts": self.requested_texts,
            "unique_keys": self.unique_keys,
            "found_keys": self.found_keys,
            "missing_count": self.missing_count,
            "invalid_count": self.invalid_count,
            "duplicate_count": self.duplicate_count,
            "error_counts": dict(self.error_counts),
            "missing_keys": list(self.missing_keys),
            "invalid_keys": list(self.invalid_keys),
            "duplicate_keys": list(self.duplicate_keys),
        }


def _scan_cache(
    texts: Iterable[str],
    *,
    cache_path: str | Path,
    model: str,
    dimension: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    scope: str = "cache",
) -> tuple[dict[str, Any], CacheInspection]:
    """Read the requested vectors in batches under strict read-only rules.

    Empty input returns an empty inspection **without opening the database**.
    """

    size = _validate_batch_size(batch_size)
    requested = list(texts) if not isinstance(texts, (str, bytes)) else [texts]
    if not requested:
        return {}, CacheInspection(scope=scope, requested_texts=0, unique_keys=0, found_keys=0)
    cleaned = [clean_text(text) for text in requested]
    keys = list(dict.fromkeys(cache_key_for(text, model, dimension) for text in cleaned))
    return _scan_cache_keys(
        keys,
        cache_path=cache_path,
        dimension=dimension,
        batch_size=size,
        requested_texts=len(requested),
        scope=scope,
    )


def _scan_cache_keys(
    keys: Sequence[str],
    *,
    cache_path: str | Path,
    dimension: int,
    batch_size: int,
    requested_texts: int,
    scope: str,
) -> tuple[dict[str, Any], CacheInspection]:
    """Batched primary-key read; the single place that queries the cache read-only."""

    unique = list(dict.fromkeys(keys))
    if not unique:
        return {}, CacheInspection(scope=scope, requested_texts=requested_texts, unique_keys=0, found_keys=0)

    rows: list[tuple[Any, Any]] = []
    with closing(open_cache_read_only(cache_path)) as connection:
        for batch in _batches(unique, batch_size):
            placeholders = ",".join("?" for _ in batch)
            try:
                rows.extend(
                    connection.execute(
                        f"SELECT cache_key, vector_json FROM {CACHE_TABLE} "
                        f"WHERE cache_key IN ({placeholders})",
                        tuple(batch),
                    ).fetchall()
                )
            except sqlite3.Error as exc:
                raise CacheCorruptError("embedding cache query failed") from exc

    grouped: dict[str, list[Any]] = {}
    for key, payload in rows:
        grouped.setdefault(key, []).append(payload)

    found: dict[str, Any] = {}
    missing: list[str] = []
    invalid: list[str] = []
    duplicates: list[str] = []
    errors: dict[str, int] = {}
    for key in unique:
        payloads = grouped.get(key)
        if not payloads:
            missing.append(key)
            continue
        if len(payloads) > 1:
            duplicates.append(key)
            errors[ERROR_DUPLICATE_KEY] = errors.get(ERROR_DUPLICATE_KEY, 0) + 1
            continue
        value, code = _decode_payload(payloads[0], dimension)
        if code is not None:
            invalid.append(key)
            errors[code] = errors.get(code, 0) + 1
            continue
        found[key] = value

    inspection = CacheInspection(
        scope=scope,
        requested_texts=requested_texts,
        unique_keys=len(unique),
        found_keys=len(found),
        missing_keys=tuple(missing),
        invalid_keys=tuple(invalid),
        duplicate_keys=tuple(duplicates),
        error_counts=errors,
    )
    return found, inspection


def inspect_cache(
    texts: Iterable[str],
    cache_path: str | Path,
    model: str,
    dimension: int,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    scope: str = "cache",
) -> CacheInspection:
    """Full read-only classification of cache coverage: missing / invalid / duplicate."""

    _, inspection = _scan_cache(
        texts,
        cache_path=cache_path,
        model=model,
        dimension=dimension,
        batch_size=batch_size,
        scope=scope,
    )
    return inspection


def count_cache_misses(
    texts: Iterable[str],
    cache_path: str | Path,
    model: str,
    dimension: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Number of unique cache keys absent from the cache. Never opens on empty input."""

    return inspect_cache(
        texts, cache_path, model, dimension, batch_size=batch_size
    ).missing_count


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------


class OpenAICompatibleEmbedder:
    evidence_label = "REAL API EMBEDDING"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str,
        dimensions: int,
        batch_size: int = 10,
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        cache_path: str | Path,
        cache_only: bool = False,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip().startswith(("http://", "https://")):
            raise ValueError("base_url must be HTTP(S)")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be non-empty")
        if not isinstance(api_key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
            raise ValueError("invalid api_key_env")
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or not 1 <= dimensions <= 4096:
            raise ValueError("dimensions must be in [1, 4096]")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 10:
            raise ValueError("batch_size must be in [1, 10]")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or not 0 <= max_retries <= 5:
            raise ValueError("max_retries must be in [0, 5]")
        if not isinstance(cache_only, bool):
            raise ValueError("cache_only must be boolean")
        self.base_url, self._model_name, self.api_key_env = base_url.strip().rstrip("/"), model.strip(), api_key_env
        self._dimension, self.batch_size = dimensions, batch_size
        self.timeout_seconds, self.max_retries, self.cache_path = float(timeout_seconds), max_retries, Path(cache_path)
        self.cache_only = cache_only
        self.api_calls = self.cache_hits = self.cache_writes = 0
        if cache_only:
            # Fail fast: no mkdir, no CREATE TABLE, no side effects.
            verify_cache_ready(self.cache_path)
        else:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.cache_path)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS embeddings (cache_key TEXT PRIMARY KEY, "
                    "model TEXT NOT NULL, dimensions INTEGER NOT NULL, vector_json TEXT NOT NULL)"
                )
                db.commit()

    @property
    def endpoint(self):
        return f"{self.base_url}/embeddings"

    @property
    def model_name(self):
        return self._model_name

    @property
    def dimension(self):
        return self._dimension

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list")
        clean = [self._clean(x) for x in texts]
        if not clean:
            return []
        keys = [self._key(x) for x in clean]
        if self.cache_only:
            return self._embed_documents_from_cache_only(keys)
        vectors = self._read(list(dict.fromkeys(keys)))
        self.cache_hits += sum(k in vectors for k in keys)
        missing, seen = [], set()
        for k, text in zip(keys, clean):
            if k not in vectors and k not in seen:
                missing.append((k, text))
                seen.add(k)
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start+self.batch_size]
            fresh = self._request([x[1] for x in batch])
            saved = {k: v for (k, _), v in zip(batch, fresh)}
            self._write(saved)
            vectors.update(saved)
            self.cache_writes += len(saved)
        return [list(vectors[k]) for k in keys]

    def _embed_documents_from_cache_only(self, keys: list[str]) -> list[list[float]]:
        """Cache-only read: one strict read connection, no DELETE, no API, no write."""

        vectors = self._read(list(dict.fromkeys(keys)))
        self.cache_hits += sum(k in vectors for k in keys)
        absent = [key for key in dict.fromkeys(keys) if key not in vectors]
        if absent:
            raise CacheMissError(absent)
        return [list(vectors[k]) for k in keys]

    @staticmethod
    def _clean(text):
        return clean_text(text)

    def _key(self, text):
        return cache_key_for(text, self.model_name, self.dimension)

    def _read(self, keys):
        if self.cache_only:
            return self._read_cache_only(keys)
        out = {}
        with closing(sqlite3.connect(self.cache_path)) as db:
            for k in keys:
                row = db.execute("SELECT vector_json FROM embeddings WHERE cache_key=?", (k,)).fetchone()
                if row:
                    try:
                        out[k] = self._vector(json.loads(row[0]))
                    except Exception:
                        db.execute("DELETE FROM embeddings WHERE cache_key=?", (k,))
        return out

    def _read_cache_only(self, keys):
        """Read by cache key without repair: a damaged row is a hard failure."""

        if not keys:
            return {}
        found, inspection = _scan_cache_keys(
            keys,
            cache_path=self.cache_path,
            dimension=self.dimension,
            batch_size=DEFAULT_BATCH_SIZE,
            requested_texts=len(keys),
            scope="embedder",
        )
        if inspection.duplicate_keys:
            raise CacheDuplicateKeyError(
                f"{len(inspection.duplicate_keys)} cache key(s) are stored more than once"
            )
        if inspection.invalid_keys:
            raise CacheCorruptError(
                f"{len(inspection.invalid_keys)} cached vector(s) are unusable"
            )
        return {key: self._vector(value) for key, value in found.items()}

    def _write(self, values):
        if self.cache_only:
            raise CacheReadOnlyViolation("cache-only mode forbids writing the embedding cache")
        with closing(sqlite3.connect(self.cache_path)) as db:
            db.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?)",
                [
                    (k, self.model_name, self.dimension, json.dumps(v, separators=(",", ":")))
                    for k, v in values.items()
                ],
            )
            db.commit()

    def _request(self, texts):
        if self.cache_only:
            raise CacheReadOnlyViolation("cache-only mode forbids network embedding requests")
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(f"missing API key environment variable: {self.api_key_env}")
        body = json.dumps(
            {"model": self.model_name, "input": texts, "dimensions": self.dimension, "encoding_format": "float"},
            ensure_ascii=False,
        ).encode()
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        error = None
        for attempt in range(self.max_retries + 1):
            self.api_calls += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as response:
                    value = json.loads(response.read().decode())
                return self._parse(value, len(texts))
            except Exception as exc:
                if isinstance(exc, RuntimeError):
                    raise
                error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 4))
        raise RuntimeError("embedding request failed") from error

    def _parse(self, value: Any, expected: int):
        data = value.get("data") if isinstance(value, dict) else None
        if not isinstance(data, list) or len(data) != expected:
            raise RuntimeError("embedding response count mismatch")
        ordered = [None] * expected
        for item in data:
            i = item.get("index") if isinstance(item, dict) else None
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < expected or ordered[i] is not None:
                raise RuntimeError("embedding response index is invalid")
            ordered[i] = self._vector(item.get("embedding"))
        if any(x is None for x in ordered):
            raise RuntimeError("embedding response index is incomplete")
        return ordered

    def _vector(self, value):
        code = validate_vector(value, self.dimension)
        if code is not None:
            raise RuntimeError(_VECTOR_MESSAGES[code])
        vector = [float(x) for x in value]
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector]


_VECTOR_MESSAGES = {
    ERROR_NOT_A_LIST: "embedding vector must be a list",
    ERROR_DIMENSION_MISMATCH: "embedding vector dimension mismatch",
    ERROR_NON_NUMERIC: "embedding vector must be numeric",
    ERROR_NON_FINITE: "embedding vector must be finite",
    ERROR_ZERO_NORM: "embedding vector has zero norm",
}
