"""API-assisted semantic chunking with deterministic, provenance-safe output.

The model never writes document text.  It only selects one of the legal
partitions generated locally; final chunks are slices of ``SourceDocument.text``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Protocol

from .chunkers import SectionAwareChunker
from .schemas import DocumentChunk, SourceDocument


class SemanticChunkingError(RuntimeError):
    """A safe, stable semantic chunking failure."""


@dataclass(frozen=True)
class SemanticChunkingConfig:
    base_url: str
    model: str
    selector_type: str = "chat"
    embedding_dimensions: int = 1024
    embedding_batch_size: int = 10
    embedding_length_weight: float = 0.15
    api_key_env: str = "SEMANTIC_CHUNK_API_KEY"
    require_api_key: bool = True
    timeout_seconds: float = 60.0
    max_retries: int = 1
    temperature: float = 0.0
    max_output_tokens: int = 32
    use_json_response_format: bool = True
    min_chunk_chars: int = 400
    target_chunk_chars: int = 800
    max_chunk_chars: int = 1200
    coarse_block_chars: int = 3200
    max_candidates: int = 12
    fallback_to_baseline: bool = True
    baseline_max_chars: int = 600
    baseline_overlap_chars: int = 80
    baseline_min_chunk_chars: int = 80

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an HTTP(S) URL")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be non-empty")
        if self.selector_type not in {"chat", "embedding"}:
            raise ValueError("selector_type must be chat or embedding")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env):
            raise ValueError("api_key_env must be an environment-variable name")
        for name in ("require_api_key", "use_json_response_format", "fallback_to_baseline"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean")
        for name in (
            "max_retries", "max_output_tokens", "min_chunk_chars", "target_chunk_chars",
            "max_chunk_chars", "coarse_block_chars", "max_candidates", "baseline_max_chars",
            "baseline_overlap_chars", "baseline_min_chunk_chars", "embedding_dimensions",
            "embedding_batch_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if not 1 <= self.embedding_dimensions <= 4096:
            raise ValueError("embedding_dimensions must be between 1 and 4096")
        if not 1 <= self.embedding_batch_size <= 10:
            raise ValueError("embedding_batch_size must be between 1 and 10")
        if isinstance(self.embedding_length_weight, bool) or not isinstance(
            self.embedding_length_weight, (int, float)
        ):
            raise TypeError("embedding_length_weight must be numeric")
        if not 0 <= self.embedding_length_weight <= 1:
            raise ValueError("embedding_length_weight must be in [0, 1]")
        if self.max_retries < 0 or self.max_retries > 3:
            raise ValueError("max_retries must be between 0 and 3")
        if self.timeout_seconds <= 0 or self.timeout_seconds > 300:
            raise ValueError("timeout_seconds must be in (0, 300]")
        if self.temperature < 0 or self.temperature > 1:
            raise ValueError("temperature must be in [0, 1]")
        if not 1 <= self.max_output_tokens <= 256:
            raise ValueError("max_output_tokens must be in [1, 256]")
        if not 1 <= self.max_candidates <= 30:
            raise ValueError("max_candidates must be in [1, 30]")
        if not 1 <= self.min_chunk_chars <= self.target_chunk_chars <= self.max_chunk_chars:
            raise ValueError("chunk sizes must satisfy min <= target <= max")
        if self.coarse_block_chars < self.max_chunk_chars or self.coarse_block_chars > 12000:
            raise ValueError("coarse_block_chars must be between max_chunk_chars and 12000")
        SectionAwareChunker(
            self.baseline_max_chars,
            self.baseline_overlap_chars,
            self.baseline_min_chunk_chars,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "SemanticChunkingConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("semantic chunking config must be an object")
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"unknown semantic chunking config fields: {', '.join(unknown)}")
        if "api_key" in raw or "authorization" in raw:
            raise ValueError("secrets must be supplied through api_key_env")
        return cls(**raw)


@dataclass(frozen=True)
class SemanticUnit:
    index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class PartitionCandidate:
    option_id: int
    groups: tuple[tuple[int, int], ...]  # zero-based [start, end) unit ranges
    char_counts: tuple[int, ...]


@dataclass(frozen=True)
class SelectedSpan:
    start: int
    end: int
    method: str
    fallback_error_code: str = ""


@dataclass(frozen=True)
class SemanticProgress:
    event_type: str
    doc_name: str
    current_block: int
    total_blocks: int
    api_calls: int
    semantic_blocks: int
    fallback_blocks: int
    elapsed_seconds: float


class PartitionSelector(Protocol):
    model_name: str

    def select(
        self,
        document: SourceDocument,
        units: list[SemanticUnit],
        candidates: list[PartitionCandidate],
    ) -> int:
        ...


class OpenAICompatiblePartitionSelector:
    """Select a legal partition through an OpenAI-compatible Chat API."""

    def __init__(self, config: SemanticChunkingConfig) -> None:
        self.config = config
        self.model_name = config.model
        self.total_api_calls = 0

    @property
    def endpoint(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/chat/completions"

    def select(
        self,
        document: SourceDocument,
        units: list[SemanticUnit],
        candidates: list[PartitionCandidate],
    ) -> int:
        prompt = self._prompt(document, units, candidates)
        last_error: BaseException | None = None
        for _ in range(self.config.max_retries + 1):
            try:
                self.total_api_calls += 1
                response = self._request(prompt)
                option_id = self._parse_option_id(response)
                if option_id not in {item.option_id for item in candidates}:
                    raise SemanticChunkingError("API selected an unknown partition")
                return option_id
            except (SemanticChunkingError, OSError, TimeoutError, socket.timeout) as exc:
                last_error = exc
        raise SemanticChunkingError("semantic partition selection failed") from last_error

    def _request(self, prompt: str) -> dict[str, Any]:
        api_key = os.environ.get(self.config.api_key_env, "")
        if self.config.require_api_key and not api_key:
            raise SemanticChunkingError(f"missing API key environment variable: {self.config.api_key_env}")
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You select semantic chunk boundaries. Return only JSON in the exact form "
                        "{\"option_id\":N}. Never rewrite, summarize, diagnose, or add facts."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_output_tokens,
        }
        if self.config.use_json_response_format:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SemanticChunkingError("semantic API request failed") from exc
        if not isinstance(decoded, dict):
            raise SemanticChunkingError("semantic API returned an invalid response")
        return decoded

    @staticmethod
    def _parse_option_id(response: dict[str, Any]) -> int:
        try:
            content = response["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise SemanticChunkingError("semantic API did not return strict JSON") from exc
        if not isinstance(parsed, dict) or set(parsed) != {"option_id"}:
            raise SemanticChunkingError("semantic API JSON must contain only option_id")
        option_id = parsed["option_id"]
        if isinstance(option_id, bool) or not isinstance(option_id, int):
            raise SemanticChunkingError("option_id must be an integer")
        return option_id

    @staticmethod
    def _prompt(
        document: SourceDocument,
        units: list[SemanticUnit],
        candidates: list[PartitionCandidate],
    ) -> str:
        unit_lines = [f"UNIT {item.index + 1}: {item.text}" for item in units]
        option_lines = []
        for item in candidates:
            groups = [[start + 1, end] for start, end in item.groups]
            option_lines.append(
                f"OPTION {item.option_id}: groups={groups}; chars={list(item.char_counts)}"
            )
        return "\n".join([
            f"Document title: {document.title}",
            "Choose the option with the best medical semantic coherence. All options are legal.",
            "Prefer complete concepts and avoid separating a heading from its explanation.",
            *unit_lines,
            *option_lines,
            "Return only: {\"option_id\":N}",
        ])


class OpenAICompatibleEmbeddingPartitionSelector:
    """Select a legal partition using adjacent-unit embedding similarity."""

    def __init__(self, config: SemanticChunkingConfig) -> None:
        self.config = config
        self.model_name = config.model
        self.total_api_calls = 0

    @property
    def endpoint(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/embeddings"

    def select(
        self,
        document: SourceDocument,
        units: list[SemanticUnit],
        candidates: list[PartitionCandidate],
    ) -> int:
        del document
        if not units or not candidates:
            raise SemanticChunkingError("embedding selector requires units and candidates")
        vectors = self._embed_units(units)
        if len(vectors) != len(units):
            raise SemanticChunkingError("embedding count does not match semantic units")
        scored = [
            (self._candidate_score(candidate, vectors), candidate.option_id)
            for candidate in candidates
        ]
        return min(scored, key=lambda item: (item[0], item[1]))[1]

    def _embed_units(self, units: list[SemanticUnit]) -> list[list[float]]:
        vectors: list[list[float]] = []
        size = self.config.embedding_batch_size
        for start in range(0, len(units), size):
            texts = [item.text for item in units[start : start + size]]
            last_error: BaseException | None = None
            for _ in range(self.config.max_retries + 1):
                try:
                    self.total_api_calls += 1
                    batch = self._request_batch(texts)
                    if len(batch) != len(texts):
                        raise SemanticChunkingError("embedding API returned the wrong vector count")
                    vectors.extend(batch)
                    break
                except (SemanticChunkingError, OSError, TimeoutError, socket.timeout) as exc:
                    last_error = exc
            else:
                raise SemanticChunkingError("embedding batch request failed") from last_error
        return vectors

    def _request_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts or len(texts) > self.config.embedding_batch_size:
            raise SemanticChunkingError("embedding batch size is invalid")
        api_key = os.environ.get(self.config.api_key_env, "")
        if self.config.require_api_key and not api_key:
            raise SemanticChunkingError(
                f"missing API key environment variable: {self.config.api_key_env}"
            )
        payload = {
            "model": self.config.model,
            "input": texts,
            "dimensions": self.config.embedding_dimensions,
            "encoding_format": "float",
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SemanticChunkingError("embedding API request failed") from exc
        try:
            data = decoded["data"]
        except (KeyError, TypeError) as exc:
            raise SemanticChunkingError("embedding API returned an invalid response") from exc
        if not isinstance(data, list) or len(data) != len(texts):
            raise SemanticChunkingError("embedding API returned the wrong vector count")
        indexed: dict[int, list[float]] = {}
        for item in data:
            if not isinstance(item, dict):
                raise SemanticChunkingError("embedding API returned an invalid vector item")
            index = item.get("index")
            vector = item.get("embedding")
            if isinstance(index, bool) or not isinstance(index, int):
                raise SemanticChunkingError("embedding API returned an invalid vector index")
            indexed[index] = self._validated_vector(vector)
        if set(indexed) != set(range(len(texts))):
            raise SemanticChunkingError("embedding API returned invalid vector indexes")
        return [indexed[index] for index in range(len(texts))]

    def _validated_vector(self, vector: Any) -> list[float]:
        if not isinstance(vector, list) or len(vector) != self.config.embedding_dimensions:
            raise SemanticChunkingError("embedding vector dimension mismatch")
        result: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SemanticChunkingError("embedding vector contains a non-numeric value")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise SemanticChunkingError("embedding vector contains a non-finite value")
            result.append(numeric)
        if not any(result):
            raise SemanticChunkingError("embedding vector has zero norm")
        return result

    def _candidate_score(
        self,
        candidate: PartitionCandidate,
        vectors: list[list[float]],
    ) -> float:
        cut_similarities: list[float] = []
        for _, end in candidate.groups[:-1]:
            if end <= 0 or end >= len(vectors):
                raise SemanticChunkingError("partition boundary is outside embedding range")
            cut_similarities.append(self._cosine(vectors[end - 1], vectors[end]))
        boundary_score = (
            sum(cut_similarities) / len(cut_similarities)
            if cut_similarities
            else 1.0
        )
        target = self.config.target_chunk_chars
        length_penalty = sum(
            abs(count - target) / target for count in candidate.char_counts
        ) / len(candidate.char_counts)
        return boundary_score + self.config.embedding_length_weight * length_penalty

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        if len(left) != len(right) or not left:
            raise SemanticChunkingError("embedding vectors have incompatible dimensions")
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            raise SemanticChunkingError("embedding vector has zero norm")
        return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


class SemanticAPIChunker:
    """Locally constrain boundaries, ask an API to choose, then slice source text."""

    name = "semantic_api_constrained"

    def __init__(
        self,
        config: SemanticChunkingConfig,
        selector: PartitionSelector | None = None,
        progress_callback: Callable[[SemanticProgress], None] | None = None,
    ) -> None:
        self.config = config
        self.selector = selector or (
            OpenAICompatibleEmbeddingPartitionSelector(config)
            if config.selector_type == "embedding"
            else OpenAICompatiblePartitionSelector(config)
        )
        self.baseline = SectionAwareChunker(
            config.baseline_max_chars,
            config.baseline_overlap_chars,
            config.baseline_min_chunk_chars,
        )
        self.last_report: dict[str, Any] = {}
        self.progress_callback = progress_callback

    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        if not isinstance(document, SourceDocument):
            raise TypeError("document must be a SourceDocument")
        baseline = self.baseline.chunk(document)
        started = time.perf_counter()
        try:
            units = self._units(document.text)
            blocks = self._coarse_blocks(units)
            selected_spans: list[SelectedSpan] = []
            api_calls = 0
            successful_blocks = 0
            fallback_block_count = 0
            fallback_error_counts: dict[str, int] = {}
            total_blocks = len(blocks)
            for block_index, block in enumerate(blocks, 1):
                try:
                    candidates = self._candidates(block)
                    if not candidates:
                        raise SemanticChunkingError("no legal partition candidates")
                    if len(candidates) == 1:
                        chosen = candidates[0]
                    else:
                        selector_count = getattr(self.selector, "total_api_calls", None)
                        slow_timer = self._start_slow_block_timer(
                            document=document,
                            current_block=block_index,
                            total_blocks=total_blocks,
                            api_calls=api_calls,
                            semantic_blocks=successful_blocks,
                            fallback_blocks=fallback_block_count,
                            document_started=started,
                        )
                        try:
                            option_id = self.selector.select(document, block, candidates)
                        finally:
                            if slow_timer is not None:
                                slow_timer.cancel()
                            updated_count = getattr(self.selector, "total_api_calls", None)
                            if isinstance(selector_count, int) and isinstance(updated_count, int):
                                api_calls += max(0, updated_count - selector_count)
                            else:
                                api_calls += 1
                        chosen = next(
                            (item for item in candidates if item.option_id == option_id),
                            None,
                        )
                        if chosen is None:
                            raise SemanticChunkingError("selector returned an unknown partition")
                    selected_spans.extend(
                        SelectedSpan(block[start].start, block[end - 1].end, self.name)
                        for start, end in chosen.groups
                    )
                    successful_blocks += 1
                except Exception as exc:
                    if not self.config.fallback_to_baseline:
                        if isinstance(exc, SemanticChunkingError):
                            raise
                        raise SemanticChunkingError("semantic block chunking failed") from exc
                    error_code = self._error_code(exc)
                    fallback_block_count += 1
                    fallback_error_counts[error_code] = fallback_error_counts.get(error_code, 0) + 1
                    selected_spans.extend(
                        self._fallback_spans(document.text, block, baseline, error_code)
                    )
                self._emit_progress(SemanticProgress(
                    event_type="block_completed",
                    doc_name=document.title,
                    current_block=block_index,
                    total_blocks=total_blocks,
                    api_calls=api_calls,
                    semantic_blocks=successful_blocks,
                    fallback_blocks=fallback_block_count,
                    elapsed_seconds=round(time.perf_counter() - started, 3),
                ))
            chunks = self._materialize(document, selected_spans, baseline)
            if fallback_block_count == 0:
                status = "semantic"
            elif successful_blocks == 0:
                status = "block_fallback"
            else:
                status = "semantic_with_block_fallback"
            self.last_report = {
                "status": status,
                "api_calls": api_calls,
                "unit_count": len(units),
                "chunk_count": len(chunks),
                "model": self.selector.model_name,
                "successful_block_count": successful_blocks,
                "fallback_block_count": fallback_block_count,
                "fallback_error_counts": dict(sorted(fallback_error_counts.items())),
            }
            return chunks
        except Exception as exc:
            if not self.config.fallback_to_baseline:
                if isinstance(exc, SemanticChunkingError):
                    raise
                raise SemanticChunkingError("semantic chunking failed") from exc
            self.last_report = {
                "status": "baseline_fallback",
                "error_code": self._error_code(exc),
                "chunk_count": len(baseline),
            }
            return baseline

    def _start_slow_block_timer(
        self,
        *,
        document: SourceDocument,
        current_block: int,
        total_blocks: int,
        api_calls: int,
        semantic_blocks: int,
        fallback_blocks: int,
        document_started: float,
    ) -> threading.Timer | None:
        if self.progress_callback is None:
            return None
        slow_window = self.config.timeout_seconds * (self.config.max_retries + 1)
        timer = threading.Timer(
            slow_window,
            lambda: self._emit_progress(SemanticProgress(
                event_type="slow_block",
                doc_name=document.title,
                current_block=current_block,
                total_blocks=total_blocks,
                api_calls=api_calls,
                semantic_blocks=semantic_blocks,
                fallback_blocks=fallback_blocks,
                elapsed_seconds=round(time.perf_counter() - document_started, 3),
            )),
        )
        timer.daemon = True
        timer.start()
        return timer

    def _emit_progress(self, event: SemanticProgress) -> None:
        if self.progress_callback is None:
            return
        try:
            self.progress_callback(event)
        except Exception:
            return

    def _units(self, text: str) -> list[SemanticUnit]:
        boundaries = {len(text)}
        for match in re.finditer(r"(?:[。！？!?；;](?:[\"'”’）】》])?|\n{2,}|\n(?=#{1,3}\s))", text):
            boundaries.add(match.end())
        points = sorted(boundaries)
        raw_spans: list[tuple[int, int]] = []
        start = 0
        for end in points:
            if end <= start:
                continue
            if end - start >= 180 or end == len(text):
                raw_spans.append(self._trim(text, start, end))
                start = end
        if start < len(text):
            raw_spans.append(self._trim(text, start, len(text)))
        spans: list[tuple[int, int]] = []
        for start, end in raw_spans:
            while end - start > self.config.max_chunk_chars:
                cut = self._best_local_boundary(text, start, start + self.config.max_chunk_chars)
                spans.append(self._trim(text, start, cut))
                start = cut
            if end > start:
                spans.append(self._trim(text, start, end))
        spans = [(start, end) for start, end in spans if end > start]
        if not spans:
            raise SemanticChunkingError("document contains no semantic units")
        return [SemanticUnit(i, start, end, text[start:end]) for i, (start, end) in enumerate(spans)]

    def _coarse_blocks(self, units: list[SemanticUnit]) -> list[list[SemanticUnit]]:
        blocks: list[list[SemanticUnit]] = []
        current: list[SemanticUnit] = []
        for unit in units:
            if current and unit.end - current[0].start > self.config.coarse_block_chars:
                blocks.append(current)
                current = []
            current.append(unit)
        if current:
            if blocks and current[-1].end - current[0].start < self.config.min_chunk_chars:
                blocks[-1].extend(current)
            else:
                blocks.append(current)
        return blocks

    def _candidates(self, units: list[SemanticUnit]) -> list[PartitionCandidate]:
        if not units:
            return []
        total = units[-1].end - units[0].start
        if total <= self.config.max_chunk_chars:
            return [PartitionCandidate(1, ((0, len(units)),), (total,))]
        paths: dict[int, list[tuple[float, tuple[tuple[int, int], ...], tuple[int, ...]]]] = {0: [(0.0, (), ())]}
        keep = self.config.max_candidates * 6
        for start in range(len(units)):
            for score, groups, counts in paths.get(start, []):
                for end in range(start + 1, len(units) + 1):
                    chars = units[end - 1].end - units[start].start
                    if chars > self.config.max_chunk_chars:
                        break
                    if chars < self.config.min_chunk_chars:
                        continue
                    next_score = score + abs(chars - self.config.target_chunk_chars)
                    paths.setdefault(end, []).append((next_score, groups + ((start, end),), counts + (chars,)))
                    paths[end] = sorted(paths[end], key=lambda item: (item[0], item[1]))[:keep]
        finals = sorted(paths.get(len(units), []), key=lambda item: (item[0], item[1]))
        return [
            PartitionCandidate(index, groups, counts)
            for index, (_, groups, counts) in enumerate(finals[: self.config.max_candidates], 1)
        ]

    def _materialize(
        self,
        document: SourceDocument,
        spans: list[SelectedSpan],
        baseline: list[DocumentChunk],
    ) -> list[DocumentChunk]:
        sections = SectionAwareChunker._sections(document.text)
        source_metadata = {
            **document.metadata,
            "source_type": document.source_type,
            "publisher": document.publisher,
            "source_url": document.source_url,
            "publish_date": document.publish_date,
            "version": document.version,
            "license_note": document.license_note,
        }
        chunks: list[DocumentChunk] = []
        ordered_spans = sorted(spans, key=lambda item: (item.start, item.end, item.method))
        for index, span in enumerate(ordered_spans):
            start, end = self._trim(document.text, span.start, span.end)
            text = document.text[start:end]
            section_path = self._section_path(sections, start)
            source_ids = [
                item.chunk_id for item in baseline
                if item.char_start < end and item.char_end > start
            ]
            payload = json.dumps(
                ["semantic_api_v1", span.method, document.doc_id, index, start, end, text],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            metadata = {
                **source_metadata,
                "chunking_method": span.method,
                "semantic_model": self.selector.model_name,
                "source_span_start": start,
                "source_span_end": end,
                "source_chunk_ids": source_ids,
            }
            if span.fallback_error_code:
                metadata["fallback_error_code"] = span.fallback_error_code
            chunks.append(DocumentChunk(
                chunk_id=hashlib.sha256(payload).hexdigest(),
                doc_id=document.doc_id,
                text=text,
                title=document.title,
                section_path=section_path,
                chunk_index=index,
                char_start=start,
                char_end=end,
                metadata=metadata,
            ))
        if not chunks:
            raise SemanticChunkingError("semantic chunker produced no chunks")
        return chunks

    def _fallback_spans(
        self,
        text: str,
        block: list[SemanticUnit],
        baseline: list[DocumentChunk],
        error_code: str,
    ) -> list[SelectedSpan]:
        block_start = block[0].start
        block_end = block[-1].end
        spans: list[SelectedSpan] = []
        seen: set[tuple[int, int]] = set()
        for chunk in baseline:
            start = max(block_start, chunk.char_start)
            end = min(block_end, chunk.char_end)
            start, end = self._trim(text, start, end)
            if end <= start or (start, end) in seen:
                continue
            seen.add((start, end))
            spans.append(SelectedSpan(
                start,
                end,
                "section_aware_block_fallback",
                error_code,
            ))
        if not spans:
            spans.append(SelectedSpan(
                block_start,
                block_end,
                "section_aware_block_fallback",
                error_code,
            ))
        return spans
    @staticmethod
    def _best_local_boundary(text: str, start: int, target: int) -> int:
        minimum = start + max(1, (target - start) // 2)
        best = -1
        for delimiter in ("\n\n", "。", "！", "？", "；", ";", "\n"):
            position = text.rfind(delimiter, minimum, target + 1)
            if position >= 0:
                best = max(best, position + len(delimiter))
        return best if best > start else target

    @staticmethod
    def _trim(text: str, start: int, end: int) -> tuple[int, int]:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end

    @staticmethod
    def _section_path(sections: list[tuple[list[str], int, int]], position: int) -> list[str]:
        for path, start, end in sections:
            if start <= position < end:
                return list(path)
        return []

    @staticmethod
    def _error_code(exc: BaseException) -> str:
        if isinstance(exc, SemanticChunkingError):
            return "SEMANTIC_SELECTION_FAILED"
        return "SEMANTIC_INTERNAL_ERROR"

