"""Stage 7: verifiable reranker execution status, fair A/B, preflight, outputs.

These tests use a real ``Retriever`` on top of fake embedder/store/reranker so
the production code path (candidate pool -> rerank -> status) is exercised
without loading any real model or contacting any API.
"""

from __future__ import annotations

import csv
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from evaluation.chunking_benchmark import ChunkingBenchmarkCase
from evaluation.preflight import run_preflight
from evaluation.reranker_ab import (
    build_manifest,
    main as reranker_ab_main,
    run_ab_experiment,
    write_experiment_outputs,
)
from rag.retriever import (
    FALLBACK_CUDA_OOM,
    FALLBACK_DEPENDENCY_MISSING,
    FALLBACK_INFERENCE_FAILED,
    FALLBACK_INVALID_RESULT,
    FALLBACK_MODEL_LOAD_FAILED,
    KNOWN_FALLBACK_CODES,
    RetrievalResult,
    Retriever,
)
from rag.reranker import RerankerModelLoadError
from rag.schemas import DocumentChunk, SearchHit


class _Embedder:
    model_name = "text-embedding-v4"
    dimension = 4

    def __init__(self) -> None:
        self.calls = 0

    def embed_query(self, query: str) -> list[float]:
        self.calls += 1
        return [1.0, 0.0, 0.0, 0.0]


class _VectorStore:
    def __init__(self, count: int = 25) -> None:
        self.count = count
        self.dimension = 4
        self.hits = [_make_hit(index) for index in range(count)]
        self.search_sizes: list[int] = []

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        self.search_sizes.append(top_k)
        return self.hits[:top_k]


def _make_hit(index: int) -> SearchHit:
    text = f"证据{index} 正文"
    chunk = DocumentChunk(
        chunk_id=f"chunk-{index:02d}",
        doc_id=f"doc-{index}",
        text=text,
        title=f"官方指南 {index}",
        section_path=["治疗", f"第{index}节"],
        chunk_index=index,
        char_start=0,
        char_end=len(text),
        metadata={
            "publisher": "官方机构",
            "source_url": f"https://example.invalid/source-{index}",
            "source_type": "official",
        },
    )
    return SearchHit(chunk=chunk, score=1.0 - index / 100.0, rank=index + 1)


class _ReverseReranker:
    model_name = "fake-local-cross-encoder"

    def __init__(self) -> None:
        self.received_ids: list[str] = []

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        self.received_ids = [hit.chunk.chunk_id for hit in hits]
        chosen = list(reversed(hits))[:top_k]
        return [
            SearchHit(hit.chunk, score=0.99 - rank / 100.0, rank=rank + 1)
            for rank, hit in enumerate(chosen)
        ]


class _FailingReranker:
    model_name = "fake-failing"

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        self.calls += 1
        raise self.error


class CudaOutOfMemoryError(RuntimeError):
    """Stands in for torch.cuda.OutOfMemoryError without importing torch."""


class _CaseReranker:
    """Fails for queries containing 'boom', reverses otherwise.

    Used to prove concurrent requests keep independent execution status.
    """

    model_name = "fake-case-aware"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if "boom" in query:
            raise RuntimeError("injected inference failure")
        chosen = list(reversed(hits))[:top_k]
        return [SearchHit(hit.chunk, hit.score, rank + 1) for rank, hit in enumerate(chosen)]


def _retriever(reranker=None, store: _VectorStore | None = None) -> Retriever:
    return Retriever(
        _Embedder(),
        store or _VectorStore(),
        reranker=reranker,
        reranker_candidate_k=20,
    )


def _cases() -> list[ChunkingBenchmarkCase]:
    return [
        ChunkingBenchmarkCase("case-1", "q1", "doc-2", ("证据2",)),
        ChunkingBenchmarkCase("case-2", "q2", "doc-7", ("证据7",)),
    ]


# --------------------------------------------------------------------------
# 1. Default vector-only behaviour is unchanged
# --------------------------------------------------------------------------


def test_vector_only_retriever_reports_no_reranker_and_no_fallback():
    retriever = _retriever()

    result = retriever.retrieve_with_status("query", top_k=5)

    assert isinstance(result, RetrievalResult)
    assert result.reranker_applied is False
    assert result.fallback_code is None
    assert [hit.chunk.chunk_id for hit in result.chunks] == [
        f"chunk-{index:02d}" for index in range(5)
    ]
    assert [hit.rank for hit in result.chunks] == [1, 2, 3, 4, 5]


def test_legacy_retrieve_still_returns_a_plain_hit_list():
    retriever = _retriever()

    hits = retriever.retrieve("query", top_k=5)

    assert isinstance(hits, list)
    assert all(isinstance(hit, SearchHit) for hit in hits)
    assert len(hits) == 5


# --------------------------------------------------------------------------
# 2-6. Execution status accuracy
# --------------------------------------------------------------------------


def test_successful_rerank_marks_applied_true():
    reranker = _ReverseReranker()
    retriever = _retriever(reranker)

    result = retriever.retrieve_with_status("query", top_k=5)

    assert result.reranker_applied is True
    assert result.fallback_code is None
    assert len(reranker.received_ids) == 20
    # Pool is the first 20 vector candidates; reversed rerank surfaces 19..15.
    assert [hit.chunk.chunk_id for hit in result.chunks] == [
        f"chunk-{index:02d}" for index in (19, 18, 17, 16, 15)
    ]


def test_model_load_failure_records_fixed_code_and_returns_vector_top_k():
    retriever = _retriever(_FailingReranker(RerankerModelLoadError("fake load failure")))

    result = retriever.retrieve_with_status("query", top_k=5)

    assert result.reranker_applied is False
    assert result.fallback_code == FALLBACK_MODEL_LOAD_FAILED
    assert [hit.chunk.chunk_id for hit in result.chunks] == [
        f"chunk-{index:02d}" for index in range(5)
    ]


def test_inference_failure_records_fixed_code_without_exception_text():
    secret = "sensitive-path-/home/lab/weights"
    retriever = _retriever(_FailingReranker(RuntimeError(secret)))

    result = retriever.retrieve_with_status("query", top_k=5)

    assert result.reranker_applied is False
    assert result.fallback_code == FALLBACK_INFERENCE_FAILED
    serialized = json.dumps(result, default=lambda o: o.__dict__)
    assert secret not in serialized


def test_cuda_oom_is_classified_separately():
    retriever = _retriever(_FailingReranker(CudaOutOfMemoryError("CUDA out of memory")))

    result = retriever.retrieve_with_status("query", top_k=5)

    assert result.reranker_applied is False
    assert result.fallback_code == FALLBACK_CUDA_OOM


def test_missing_dependency_is_classified():
    retriever = _retriever(_FailingReranker(ModuleNotFoundError("sentence_transformers")))

    result = retriever.retrieve_with_status("query", top_k=5)

    assert result.fallback_code == FALLBACK_DEPENDENCY_MISSING
    assert result.reranker_applied is False


def test_invalid_reranker_output_is_treated_as_fallback():
    class _BadShapeReranker:
        model_name = "fake-bad-shape"

        def rerank(self, query, hits, top_k):
            return ["not-a-hit"]

    retriever = _retriever(_BadShapeReranker())

    result = retriever.retrieve_with_status("query", top_k=5)

    assert result.reranker_applied is False
    assert result.fallback_code == FALLBACK_INVALID_RESULT


def test_all_emitted_codes_are_declared():
    for code in (
        FALLBACK_MODEL_LOAD_FAILED,
        FALLBACK_INFERENCE_FAILED,
        FALLBACK_CUDA_OOM,
        FALLBACK_DEPENDENCY_MISSING,
        FALLBACK_INVALID_RESULT,
    ):
        assert code in KNOWN_FALLBACK_CODES
    assert None not in KNOWN_FALLBACK_CODES


# --------------------------------------------------------------------------
# 7. Concurrent requests keep independent status
# --------------------------------------------------------------------------


def test_concurrent_requests_do_not_share_reranker_status():
    retriever = _retriever(_CaseReranker())
    queries = ["ok"] * 8 + ["boom"] * 8
    results: list[tuple[str, RetrievalResult]] = []
    lock = threading.Lock()

    def worker(query: str) -> None:
        result = retriever.retrieve_with_status(query, top_k=5)
        with lock:
            results.append((query, result))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, queries))

    assert len(results) == 16
    for query, result in results:
        if query == "boom":
            assert result.reranker_applied is False
            assert result.fallback_code == FALLBACK_INFERENCE_FAILED
        else:
            assert result.reranker_applied is True
            assert result.fallback_code is None


# --------------------------------------------------------------------------
# 8-9. Fair A/B and provenance preservation
# --------------------------------------------------------------------------


def test_ab_uses_one_shared_vector_pool_of_twenty_for_both_groups():
    store = _VectorStore()
    reranker = _ReverseReranker()
    result = run_ab_experiment(
        _retriever(reranker, store), _cases(), candidate_pool_size=20, final_top_k=5
    )

    assert reranker.received_ids == [f"chunk-{index:02d}" for index in range(20)]
    for case in result["cases"]:
        assert len(case["vector_pool_ids"]) == 20
        assert len(case["vector_top5"]) == 5
        assert len(case["reranker_top5"]) == 5
        assert case["vector_top5"] == case["vector_pool_ids"][:5]


def test_ab_both_groups_use_identical_queries_and_gold():
    result = run_ab_experiment(_retriever(_ReverseReranker()), _cases())

    assert [case["query_id"] for case in result["cases"]] == ["case-1", "case-2"]
    for case in result["cases"]:
        assert case["gold_doc_id"] == case["vector_gold_doc_id"] == case["reranker_gold_doc_id"]
        assert case["gold_evidence_terms"] == case["vector_gold_evidence_terms"]
        assert case["gold_evidence_terms"] == case["reranker_gold_evidence_terms"]


def test_provenance_is_preserved_across_reranking():
    store = _VectorStore()
    source = {hit.chunk.chunk_id: hit.chunk.to_dict() for hit in store.hits}
    retriever = _retriever(_ReverseReranker(), store)

    result = retriever.retrieve_with_status("query", top_k=5)

    assert result.reranker_applied is True
    for hit in result.chunks:
        assert hit.chunk.to_dict() == source[hit.chunk.chunk_id]


def test_reranking_keeps_existing_source_fields_untouched():
    result = run_ab_experiment(_retriever(_ReverseReranker()), _cases())

    for case in result["cases"]:
        assert case["provenance_preserved"] is True


def test_rank_movement_counts_rank2_3_promotions_separately():
    """A Vector rank-4 evidence lifted to rank 2 is a rank2-3 promotion."""

    class _PromoteReranker:
        model_name = "fake-promote"

        def __init__(self, order: list[str]) -> None:
            self.order = order

        def rerank(self, query, hits, top_k):
            by_id = {hit.chunk.chunk_id: hit for hit in hits}
            chosen = [by_id[chunk_id] for chunk_id in self.order if chunk_id in by_id]
            seen = {hit.chunk.chunk_id for hit in chosen}
            chosen += [hit for hit in hits if hit.chunk.chunk_id not in seen]
            return [
                SearchHit(hit.chunk, 1.0 - rank / 100.0, rank + 1)
                for rank, hit in enumerate(chosen[:top_k])
            ]

    cases = [ChunkingBenchmarkCase("case-3", "q3", "doc-3", ("证据3",))]
    result = run_ab_experiment(
        _retriever(_PromoteReranker(["chunk-19", "chunk-03"])), cases
    )

    # Vector keeps chunk-03 at rank 4; the reranker lifts it to rank 2.
    assert result["cases"][0]["vector_evidence_rank"] == 4
    assert result["cases"][0]["reranker_evidence_rank"] == 2
    movement = result["rank_movement"]
    assert movement["eligible_count"] == 1
    assert movement["promoted_to_rank2_3_count"] == 1
    assert movement["promoted_to_rank1_count"] == 0
    assert movement["improved_other_count"] == 0
    assert movement["unchanged_count"] == 0


# --------------------------------------------------------------------------
# 10-11. Preflight
# --------------------------------------------------------------------------


def _preflight(tmp_path: Path, **overrides):
    index_dir = overrides.pop("index_dir", tmp_path / "index")
    dataset = overrides.pop("dataset", tmp_path / "cases.jsonl")
    if not index_dir.exists():
        index_dir.mkdir(parents=True)
        (index_dir / "manifest.json").write_text(
            json.dumps({"chunk_count": 2605, "embedding_dimension": 1024}), encoding="utf-8"
        )
        (index_dir / "chunks.jsonl").write_text("{}\n", encoding="utf-8")
        (index_dir / "index.faiss").write_bytes(b"placeholder")
    if not dataset.exists():
        dataset.write_text(
            json.dumps(
                {
                    "case_id": "c1",
                    "query": "q",
                    "expected_doc_id": "d1",
                    "evidence_terms": ["t"],
                }
            )
            + "\n",
            encoding="utf-8",
        )
    kwargs = dict(
        project_root=tmp_path,
        index_path=str(index_dir),
        dataset_path=str(dataset),
        reranker_model_path=None,
        device="cpu",
        embedding_api_key_env="TEST_EMBEDDING_KEY",
        dependency_probe=lambda name: True,
        cuda_probe=lambda: False,
        env={"TEST_EMBEDDING_KEY": "present"},
    )
    kwargs.update(overrides)
    return run_preflight(**kwargs)


def test_preflight_reports_missing_runtime_dependency_as_blocking(tmp_path):
    report = _preflight(tmp_path, dependency_probe=lambda name: name != "faiss")

    assert report["vector_ready"] is False
    codes = {item["code"] for item in report["items"] if item["status"] != "OK"}
    assert "MISSING_DEPENDENCY" in codes
    assert any(item["subject"] == "faiss" for item in report["items"])


def test_preflight_reports_missing_reranker_model_without_downloading(tmp_path):
    report = _preflight(tmp_path, reranker_model_path=str(tmp_path / "no-such-model"))

    assert report["vector_ready"] is True
    assert report["reranker_ready"] is False
    codes = {item["code"] for item in report["items"]}
    assert "MISSING_RERANKER_MODEL" in codes


def test_preflight_marks_ready_when_all_assets_present(tmp_path):
    model_dir = tmp_path / "bge-reranker-v2-m3"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    report = _preflight(tmp_path, reranker_model_path=str(model_dir))

    assert report["vector_ready"] is True
    assert report["reranker_ready"] is True


def test_preflight_requires_missing_index_and_dataset(tmp_path):
    report = _preflight(
        tmp_path,
        index_path=str(tmp_path / "absent-index"),
        dataset_path=str(tmp_path / "absent-cases.jsonl"),
    )

    codes = {item["code"] for item in report["items"]}
    assert "MISSING_INDEX_DIR" in codes
    assert "MISSING_DATASET" in codes
    assert report["vector_ready"] is False


# --------------------------------------------------------------------------
# 13-14. Degraded marking and standardised outputs
# --------------------------------------------------------------------------


def test_fallback_marks_experiment_degraded_and_records_case(tmp_path):
    result = run_ab_experiment(
        _retriever(_FailingReranker(RuntimeError("injected failure"))), _cases()
    )

    assert result["degraded"] is True
    assert result["fallback_count"] == len(result["cases"])
    for case in result["cases"]:
        assert case["reranker_applied"] is False
        assert case["fallback_code"] == FALLBACK_INFERENCE_FAILED

    written = write_experiment_outputs(result, tmp_path / "reranker_ab")
    manifest = json.loads(Path(written["manifest"]).read_text(encoding="utf-8"))
    assert manifest["degraded"] is True
    assert manifest["fallback_count"] == len(_cases())
    assert manifest["failed_case_ids"] == ["case-1", "case-2"]


def test_writes_standard_four_files_with_required_fields(tmp_path):
    result = run_ab_experiment(_retriever(_ReverseReranker()), _cases())
    output = tmp_path / "reranker_ab"

    written = write_experiment_outputs(result, output)

    assert Path(written["vector_cases"]).name == "vector_cases.jsonl"
    assert Path(written["reranker_cases"]).name == "reranker_cases.jsonl"
    assert Path(written["comparison"]).name == "comparison.csv"
    assert Path(written["manifest"]).name == "manifest.json"
    for path in written.values():
        assert Path(path).is_file()

    vector_rows = [
        json.loads(line)
        for line in Path(written["vector_cases"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(vector_rows) == len(_cases())
    for row in vector_rows:
        for field in (
            "query_id",
            "gold_doc_id",
            "gold_evidence_terms",
            "vector_pool_ids",
            "top5",
            "evidence_rank",
            "hit_at_1",
            "hit_at_3",
            "hit_at_5",
            "reciprocal_rank",
            "latency_ms",
        ):
            assert field in row

    reranker_rows = [
        json.loads(line)
        for line in Path(written["reranker_cases"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in reranker_rows:
        for field in ("reranker_applied", "fallback_code", "top5", "evidence_rank"):
            assert field in row

    with Path(written["comparison"]).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert {"row_type", "query_id", "vector_evidence_rank", "reranker_evidence_rank"} <= set(
        rows[0]
    )
    assert any(row["row_type"] == "summary" for row in rows)


def test_manifest_records_required_metadata(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps(
                {
                    "case_id": f"c{index}",
                    "query": f"q{index}",
                    "expected_doc_id": "doc-2",
                    "evidence_terms": ["证据2"],
                }
            )
            for index in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    result = run_ab_experiment(_retriever(_ReverseReranker()), _cases())

    manifest = build_manifest(
        result,
        dataset_path=dataset,
        index_path=tmp_path / "index",
        reranker_model_path="/models/bge-reranker-v2-m3",
        reranker_model_name="fake-local-cross-encoder",
        embedding_model="text-embedding-v4",
        config={"candidate_pool_size": 20, "final_top_k": 5},
    )

    assert manifest["dataset"]["sha256"]
    assert manifest["dataset"]["case_count"] == 2
    assert manifest["index"]["path"].endswith("index")
    assert manifest["reranker"]["model_path"] == "/models/bge-reranker-v2-m3"
    assert manifest["config"]["candidate_pool_size"] == 20
    assert manifest["case_count"] == 2
    assert "degraded" in manifest
    assert "metric_definitions" in manifest
    assert manifest["generated_at"]


# --------------------------------------------------------------------------
# 15-20. Empty candidate pool semantics and metric denominators (Stage 7 P2)
# --------------------------------------------------------------------------


class _QueryAwareEmbedder(_Embedder):
    """Remembers the last query so a fake store can answer per query."""

    def __init__(self) -> None:
        super().__init__()
        self.last_query = ""

    def embed_query(self, query: str) -> list[float]:
        self.last_query = query
        return super().embed_query(query)


class _PoolByQueryStore(_VectorStore):
    """Returns an empty candidate pool for queries containing ``marker``."""

    def __init__(self, embedder: _QueryAwareEmbedder, marker: str = "empty") -> None:
        super().__init__()
        self.embedder = embedder
        self.marker = marker

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        self.search_sizes.append(top_k)
        if self.marker in self.embedder.last_query:
            return []
        return self.hits[:top_k]


def _mixed_retriever(reranker=None) -> Retriever:
    embedder = _QueryAwareEmbedder()
    store = _PoolByQueryStore(embedder)
    return Retriever(embedder, store, reranker=reranker, reranker_candidate_k=20)


def _mixed_cases() -> list[ChunkingBenchmarkCase]:
    return [
        ChunkingBenchmarkCase("case-ok", "q-ok", "doc-2", ("证据2",)),
        ChunkingBenchmarkCase("case-empty", "q-empty", "doc-2", ("证据2",)),
    ]


def test_empty_candidate_pool_is_not_a_fallback():
    result = run_ab_experiment(_mixed_retriever(_ReverseReranker()), _mixed_cases())

    by_id = {case["query_id"]: case for case in result["cases"]}
    empty = by_id["case-empty"]
    assert empty["vector_pool_ids"] == []
    assert empty["reranker_applied"] is False
    assert empty["fallback_code"] is None
    assert result["empty_pool_count"] == 1
    assert result["fallback_count"] == 0
    assert result["degraded"] is False


def test_valid_pool_rerank_success_reports_full_coverage_and_rate():
    result = run_ab_experiment(
        _mixed_retriever(_ReverseReranker()), _mixed_cases()[:1]
    )

    assert result["empty_pool_count"] == 0
    assert result["reranker_success_count"] == 1
    assert result["reranker_coverage"] == 1.0
    assert result["reranker_success_rate"] == 1.0
    assert result["degraded"] is False


def test_valid_pool_inference_failure_marks_degraded_and_zero_rate():
    result = run_ab_experiment(
        _mixed_retriever(_FailingReranker(RuntimeError("injected"))), _mixed_cases()
    )

    assert result["fallback_count"] == 1
    assert result["failed_case_ids"] == ["case-ok"]
    assert result["empty_pool_count"] == 1
    assert result["degraded"] is True
    assert result["reranker_success_rate"] == 0.0  # 0 / 1 valid pool
    assert result["reranker_coverage"] == 0.0  # 0 / 2 queries


def test_success_rate_denominator_excludes_empty_pools():
    result = run_ab_experiment(_mixed_retriever(_ReverseReranker()), _mixed_cases())

    # 2 queries, 1 valid pool, 1 success: rate is 1/1, coverage is 1/2.
    assert result["case_count"] == 2
    assert result["reranker_success_count"] == 1
    assert result["reranker_success_rate"] == 1.0
    assert result["reranker_coverage"] == 0.5


def test_success_rate_is_null_when_no_valid_pool_exists():
    cases = [ChunkingBenchmarkCase("case-empty", "q-empty", "doc-2", ("证据2",))]
    result = run_ab_experiment(_mixed_retriever(_ReverseReranker()), cases)

    assert result["empty_pool_count"] == 1
    assert result["reranker_success_count"] == 0
    assert result["reranker_success_rate"] is None
    assert result["reranker_coverage"] == 0.0
    assert result["degraded"] is False


def test_coverage_and_success_rate_use_different_denominators():
    cases = [
        ChunkingBenchmarkCase("case-ok", "q-ok", "doc-2", ("证据2",)),
        ChunkingBenchmarkCase("case-boom", "q-boom", "doc-2", ("证据2",)),
        ChunkingBenchmarkCase("case-empty", "q-empty", "doc-2", ("证据2",)),
    ]
    result = run_ab_experiment(_mixed_retriever(_CaseReranker()), cases)

    assert result["case_count"] == 3
    assert result["empty_pool_count"] == 1
    assert result["fallback_count"] == 1
    assert result["reranker_success_count"] == 1
    assert result["reranker_coverage"] == round(1 / 3, 6)
    assert result["reranker_success_rate"] == 0.5  # 1 / 2 valid pools
    assert result["degraded"] is True


def test_degraded_follows_actual_fallback_only(tmp_path):
    result = run_ab_experiment(_mixed_retriever(_ReverseReranker()), _mixed_cases())
    written = write_experiment_outputs(result, tmp_path / "reranker_ab")
    manifest = json.loads(Path(written["manifest"]).read_text(encoding="utf-8"))

    assert manifest["empty_pool_count"] == 1
    assert manifest["reranker_coverage"] == 0.5
    assert manifest["reranker_success_rate"] == 1.0
    assert manifest["failed_case_ids"] == []
    assert manifest["degraded"] is False


# --------------------------------------------------------------------------
# 21. CLI no longer exposes a no-op test-double switch (Stage 7 P3)
# --------------------------------------------------------------------------


def test_cli_help_does_not_expose_allow_test_double(capsys):
    with pytest.raises(SystemExit) as excinfo:
        reranker_ab_main(["--help"])

    assert excinfo.value.code == 0
    assert "--allow-test-double" not in capsys.readouterr().out


def test_cli_rejects_the_removed_allow_test_double_flag():
    with pytest.raises(SystemExit) as excinfo:
        reranker_ab_main(["--allow-test-double"])

    assert excinfo.value.code == 2


# --------------------------------------------------------------------------
# Stage 4: candidate_k keeps Path A / Path B pool semantics intact
# --------------------------------------------------------------------------


def test_candidate_k_10_with_path_a_topk3_uses_pool_10():
    reranker = _ReverseReranker()
    retriever = Retriever(
        _Embedder(), _VectorStore(), reranker=reranker, reranker_candidate_k=10
    )

    result = retriever.retrieve_with_status("query", top_k=3)

    assert result.reranker_applied is True
    assert len(reranker.received_ids) == 10
    assert len(result.chunks) == 3


def test_candidate_k_10_with_path_b_topk15_preserves_pool_15():
    reranker = _ReverseReranker()
    retriever = Retriever(
        _Embedder(), _VectorStore(), reranker=reranker, reranker_candidate_k=10
    )

    result = retriever.retrieve_with_status("query", top_k=15)

    assert result.reranker_applied is True
    assert len(reranker.received_ids) == 15
    assert len(result.chunks) == 15


def test_candidate_k_20_keeps_pool_20_for_both_paths():
    reranker_a = _ReverseReranker()
    retriever_a = Retriever(
        _Embedder(), _VectorStore(), reranker=reranker_a, reranker_candidate_k=20
    )
    assert len(retriever_a.retrieve_with_status("query", top_k=3).chunks) == 3
    assert len(reranker_a.received_ids) == 20

    reranker_b = _ReverseReranker()
    retriever_b = Retriever(
        _Embedder(), _VectorStore(), reranker=reranker_b, reranker_candidate_k=20
    )
    assert len(retriever_b.retrieve_with_status("query", top_k=15).chunks) == 15
    assert len(reranker_b.received_ids) == 20
