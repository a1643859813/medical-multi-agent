"""Stage 4: parameterized reranker adapter — construction, threads, truncation.

These tests exercise ``LocalCrossEncoderReranker`` directly with fake models and
modules; no real weights, torch, or API are involved.
"""

from __future__ import annotations

import logging
import sys
import types
from collections import UserDict

import pytest

from rag.reranker import LocalCrossEncoderReranker
from rag.schemas import DocumentChunk, SearchHit


def _hit(text: str, chunk_id: str = "c0", doc_id: str = "d0") -> SearchHit:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        title="标题",
        section_path=["章节"],
        chunk_index=0,
        char_start=0,
        char_end=len(text),
    )
    return SearchHit(chunk=chunk, score=1.0, rank=1)


class _FakeTokenizer:
    def __init__(self, lengths: list[int]) -> None:
        self.lengths = lengths
        self.calls = 0

    def __call__(self, query, text, add_special_tokens=True, truncation=False):
        length = self.lengths[min(self.calls, len(self.lengths) - 1)]
        self.calls += 1
        return {"input_ids": list(range(length))}


class _FakeBatchEncodingTokenizer:
    """Mimics a real transformers ``BatchEncoding``.

    A ``BatchEncoding`` is a ``collections.UserDict`` (a ``Mapping``), *not* a
    built-in ``dict``. This fake returns exactly that shape so the Stage-5A
    regression is exercised against the real-world structure.
    """

    def __init__(self, lengths: list[int]) -> None:
        self.lengths = lengths
        self.calls = 0

    def __call__(self, query, text, add_special_tokens=True, truncation=False):
        length = self.lengths[min(self.calls, len(self.lengths) - 1)]
        self.calls += 1
        return UserDict({"input_ids": list(range(length)), "attention_mask": [1] * length})


class _FakeModel:
    def __init__(self, token_lengths: list[int], max_seq_length: int | None = None) -> None:
        self.tokenizer = _FakeTokenizer(token_lengths)
        self.max_seq_length = max_seq_length
        self.predict_kwargs: dict = {}

    def predict(self, pairs, batch_size=None, show_progress_bar=False):
        self.predict_kwargs = {
            "batch_size": batch_size,
            "show_progress_bar": show_progress_bar,
        }
        return [1.0 - i * 0.01 for i in range(len(pairs))]


# --------------------------------------------------------------------------
# Construction validation
# --------------------------------------------------------------------------


def test_constructor_accepts_valid_params(tmp_path):
    reranker = LocalCrossEncoderReranker(
        str(tmp_path),
        device="cpu",
        batch_size=4,
        max_length=1024,
        torch_threads=16,
    )
    assert reranker.device == "cpu"
    assert reranker.batch_size == 4
    assert reranker.max_length == 1024
    assert reranker.torch_threads == 16


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": 1.5},
        {"batch_size": True},
        {"max_length": 0},
        {"max_length": -1},
        {"max_length": 1.5},
        {"torch_threads": 0},
        {"torch_threads": -1},
        {"torch_threads": True},
        {"device": ""},
        {"device": 5},
        {"device": True},
    ],
)
def test_constructor_rejects_invalid_params(tmp_path, kwargs):
    with pytest.raises(ValueError):
        LocalCrossEncoderReranker(str(tmp_path), **kwargs)


# --------------------------------------------------------------------------
# Threads and max_length wiring (no real model load)
# --------------------------------------------------------------------------


def test_ensure_sets_threads_and_max_length_only_when_configured(tmp_path, monkeypatch):
    calls = {"torch_threads": [], "crossencoder_kwargs": []}

    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda n: calls["torch_threads"].append(n)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeCrossEncoder:
        def __init__(self, *args, **kwargs):
            calls["crossencoder_kwargs"].append(kwargs)

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    configured = LocalCrossEncoderReranker(
        str(tmp_path), max_length=1024, torch_threads=16
    )
    configured._ensure()
    assert calls["torch_threads"] == [16]
    assert calls["crossencoder_kwargs"][0] == {
        "device": "cpu",
        "max_length": 1024,
        "local_files_only": True,
    }

    calls["torch_threads"].clear()
    unset = LocalCrossEncoderReranker(str(tmp_path))
    unset._ensure()
    assert calls["torch_threads"] == []
    assert calls["crossencoder_kwargs"][1] == {
        "device": "cpu",
        "local_files_only": True,
    }


# --------------------------------------------------------------------------
# Truncation detection and content-free logging
# --------------------------------------------------------------------------


def test_rerank_logs_truncation_warning_without_content(tmp_path, caplog):
    model = _FakeModel(token_lengths=[6, 6], max_seq_length=4)
    reranker = LocalCrossEncoderReranker(str(tmp_path), max_length=4)
    reranker._model = model
    hits = [_hit("证据正文SECRET"), _hit("另一证据TOKEN")]

    with caplog.at_level(logging.WARNING, logger="medical_agent.reranker"):
        result = reranker.rerank("用户查询SECRET", hits, top_k=2)

    assert len(result) == 2
    warnings = [rec.message for rec in caplog.records if "truncated" in rec.message]
    assert warnings
    joined = "\n".join(rec.message for rec in caplog.records)
    assert "用户查询SECRET" not in joined
    assert "证据正文SECRET" not in joined
    assert "另一证据TOKEN" not in joined


def test_rerank_no_warning_when_within_max_length(tmp_path, caplog):
    model = _FakeModel(token_lengths=[3, 3])
    reranker = LocalCrossEncoderReranker(str(tmp_path), max_length=8)
    reranker._model = model
    hits = [_hit("a"), _hit("b")]

    with caplog.at_level(logging.WARNING, logger="medical_agent.reranker"):
        reranker.rerank("q", hits, top_k=2)

    assert not any("truncated" in rec.message for rec in caplog.records)


def test_truncation_uses_model_max_seq_length_when_max_length_unset(tmp_path, caplog):
    model = _FakeModel(token_lengths=[10], max_seq_length=8)
    reranker = LocalCrossEncoderReranker(str(tmp_path))
    reranker._model = model

    with caplog.at_level(logging.WARNING, logger="medical_agent.reranker"):
        reranker.rerank("q", [_hit("x")], top_k=1)

    assert any("truncated" in rec.message for rec in caplog.records)


def test_no_false_positive_when_effective_max_length_unknown(tmp_path, caplog):
    model = _FakeModel(token_lengths=[1000], max_seq_length=None)
    reranker = LocalCrossEncoderReranker(str(tmp_path))
    reranker._model = model

    with caplog.at_level(logging.WARNING, logger="medical_agent.reranker"):
        reranker.rerank("q", [_hit("x")], top_k=1)

    assert not any("truncated" in rec.message for rec in caplog.records)


# --------------------------------------------------------------------------
# Stage 5A regression: real transformers BatchEncoding is a UserDict (Mapping),
# not a built-in dict. The adapter must count tokens and emit the truncation
# warning against that structure too.
# --------------------------------------------------------------------------


def test_token_length_counts_batch_encoding_mapping(tmp_path):
    model = _FakeModel(token_lengths=[604])
    model.tokenizer = _FakeBatchEncodingTokenizer([604])
    assert LocalCrossEncoderReranker._token_length(model, "q", "x") == 604


def test_truncation_warns_on_batch_encoding_without_content(tmp_path, caplog):
    model = _FakeModel(token_lengths=[604])
    model.tokenizer = _FakeBatchEncodingTokenizer([604])
    reranker = LocalCrossEncoderReranker(str(tmp_path), max_length=128)
    reranker._model = model
    hits = [_hit("证据正文SECRET"), _hit("另一证据TOKEN")]

    with caplog.at_level(logging.WARNING, logger="medical_agent.reranker"):
        result = reranker.rerank("用户查询SECRET", hits, top_k=2)

    assert len(result) == 2
    warnings = [rec.message for rec in caplog.records if "truncated" in rec.message]
    assert warnings
    joined = "\n".join(rec.message for rec in caplog.records)
    assert "用户查询SECRET" not in joined
    assert "证据正文SECRET" not in joined
    assert "另一证据TOKEN" not in joined