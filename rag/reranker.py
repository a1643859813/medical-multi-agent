"""Optional local-only reranking adapters."""
from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from typing import Any, Protocol

from .schemas import SearchHit

# Dedicated, content-free diagnostics logger. Only fixed labels and scalar
# counters are emitted here — never the user query, evidence text, model path,
# or any credential.
_logger = logging.getLogger("medical_agent.reranker")


class RerankerError(RuntimeError):
    """Base class for reranker failures carrying a fixed, non-leaking code."""

    fallback_code = "RERANKER_INFERENCE_FAILED"


class RerankerModelLoadError(RerankerError):
    """Model directory or weights could not be loaded."""

    fallback_code = "RERANKER_MODEL_LOAD_FAILED"


class RerankerDependencyError(RerankerModelLoadError):
    """A required optional dependency is missing; nothing is auto-downloaded."""

    fallback_code = "RERANKER_DEPENDENCY_MISSING"


class RerankerInferenceError(RerankerError):
    """The model loaded but scoring failed."""

    fallback_code = "RERANKER_INFERENCE_FAILED"


class RerankerCudaOomError(RerankerInferenceError):
    """Explicit CUDA OOM signal so evaluation can distinguish it from other errors."""

    fallback_code = "RERANKER_CUDA_OOM"


class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...

class NoOpReranker:
    model_name = "none"
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not isinstance(query, str) or not query.strip(): raise ValueError("query must be non-empty")
        return [SearchHit(hit.chunk, hit.score, i + 1) for i, hit in enumerate(hits[:top_k])]

class LocalCrossEncoderReranker:
    """CrossEncoder adapter; only accepts an existing local model directory.

    ``torch_threads`` configures ``torch.set_num_threads`` at first use, and only
    when explicitly provided. This is a *process-wide* setting: it affects every
    torch consumer in the process, not just this reranker. It is therefore off by
    default (``None``) and is never applied at import time. In the standard
    application the embedding stage is served by an external OpenAI-compatible
    API (no local torch), so the only in-process torch consumer is this model.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int | None = None,
        torch_threads: int | None = None,
    ):
        from pathlib import Path
        if not isinstance(model_path, str) or not Path(model_path).is_dir():
            raise RerankerModelLoadError("local reranker model path does not exist; automatic download is disabled")
        if isinstance(device, bool) or not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if max_length is not None and (
            isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0
        ):
            raise ValueError("max_length must be a positive integer or None")
        if torch_threads is not None and (
            isinstance(torch_threads, bool) or not isinstance(torch_threads, int) or torch_threads <= 0
        ):
            raise ValueError("torch_threads must be a positive integer or None")
        self.model_path = model_path
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.torch_threads = torch_threads
        self._model = None
        self._load_failure_logged = False
        # Guards lazy loading so concurrent requests cannot load twice.
        self._load_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self.model_path

    def _log_load_failure_once(self) -> None:
        if not self._load_failure_logged:
            self._load_failure_logged = True
            _logger.warning(
                "local reranker unavailable; retrieval will fall back to vector-only ordering"
            )

    def _ensure(self):
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                self._log_load_failure_once()
                raise RerankerDependencyError(
                    "sentence-transformers is required for local reranking"
                ) from exc
            if self.torch_threads is not None:
                try:
                    import torch

                    torch.set_num_threads(self.torch_threads)
                except Exception:
                    # Thread configuration is best-effort: it must never prevent
                    # the model from loading.
                    _logger.warning(
                        "reranker thread configuration failed; continuing with defaults"
                    )
            model_kwargs: dict[str, Any] = {"device": self.device}
            if self.max_length is not None:
                model_kwargs["max_length"] = self.max_length
            model_kwargs["local_files_only"] = True
            try:
                self._model = CrossEncoder(self.model_path, **model_kwargs)
            except TypeError:
                # Older sentence-transformers without local_files_only.
                model_kwargs.pop("local_files_only", None)
                try:
                    self._model = CrossEncoder(self.model_path, **model_kwargs)
                except RuntimeError as exc:
                    self._log_load_failure_once()
                    raise RerankerModelLoadError(
                        "local reranker model could not be loaded"
                    ) from exc
            except RuntimeError as exc:
                self._log_load_failure_once()
                raise RerankerModelLoadError(
                    "local reranker model could not be loaded"
                ) from exc
            self._load_failure_logged = False
            return self._model

    @staticmethod
    def _effective_max_length(model: Any) -> int | None:
        limit = getattr(model, "max_seq_length", None)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            return None
        return limit

    @staticmethod
    def _token_length(model: Any, query: str, text: str) -> int | None:
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return None
        try:
            encoded = tokenizer(
                query,
                text,
                add_special_tokens=True,
                truncation=False,
            )
            ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
            return len(ids)
        except Exception:
            # Detection is best-effort; never let token counting break scoring.
            return None

    def _count_truncated_pairs(self, model: Any, pairs: list[tuple[str, str]]) -> int:
        limit = self.max_length if self.max_length is not None else self._effective_max_length(model)
        if limit is None:
            return 0
        truncated = 0
        for query, text in pairs:
            length = self._token_length(model, query, text)
            if length is not None and length > limit:
                truncated += 1
        return truncated

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        model = self._ensure()
        pairs = [(query, hit.chunk.text) for hit in hits]
        truncated = self._count_truncated_pairs(model, pairs)
        if truncated:
            limit = self.max_length if self.max_length is not None else self._effective_max_length(model)
            _logger.warning(
                "reranker input truncated to max_length=%s (pairs=%d, truncated_pairs=%d)",
                limit,
                len(pairs),
                truncated,
            )
        try:
            scores = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        except Exception as exc:  # noqa: BLE001 - re-raised as a classified error
            raise _as_inference_error(exc) from exc
        ranked = sorted(zip(hits, scores), key=lambda pair: (-float(pair[1]), pair[0].chunk.chunk_id))[:top_k]
        return [SearchHit(hit.chunk, float(score), i + 1) for i, (hit, score) in enumerate(ranked)]


def _as_inference_error(exc: BaseException) -> RerankerError:
    """Classify a scoring failure without copying its message anywhere."""
    if "OutOfMemory" in type(exc).__name__:
        return RerankerCudaOomError("reranker inference ran out of device memory")
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return RerankerDependencyError("a reranker dependency became unavailable during inference")
    if isinstance(exc, RerankerError):
        return exc
    return RerankerInferenceError("reranker inference failed")
