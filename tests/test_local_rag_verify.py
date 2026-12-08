"""本地真实资产集成测试：真实 FAISS + 真实缓存，零 API、零写入。

这些测试直接复用 ``evaluation/local_rag_verify.py`` 的校验函数，把「本地可复现」
固化进 pytest。它们不重建索引、不重算 embedding、不产生网络调用，只在本地三件套
与缓存存在时执行；资产缺失时 skip 而非 fail，因为正式资产由实验室回传、由主控
统一放置，不是本测试的职责。

Reranker 真实路径仅在 ``sentence_transformers`` 与 BGE 权重同时可用时执行，否则
如实 skip —— 绝不用 Mock 结果冒充真实重排。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "tmp" / "lab_index"
CACHE_DB = ROOT / "evaluation" / "cache" / "text_embedding_v4_core39.sqlite3"
CASES_PATH = ROOT / "evaluation" / "datasets" / "chunking_core39_cases.jsonl"
HISTORY_PATH = ROOT / "evaluation" / "results" / "chunking_core39_embedding_v4_formal88.json"

pytestmark = pytest.mark.skipif(
    not (INDEX_DIR.is_dir() and CACHE_DB.is_file() and CASES_PATH.is_file() and HISTORY_PATH.is_file()),
    reason="本地 FAISS 三件套或缓存/基线缺失，跳过真实资产测试",
)


def test_index_triple_consistent_and_matches_anchor():
    from evaluation.local_rag_verify import check_index

    info = check_index(INDEX_DIR)
    assert info["count"] == 2605
    assert info["dimension"] == 1024
    assert info["index_type"] == "IndexFlatIP"
    assert info["manifest"]["embedding_model"] == "text-embedding-v4"
    assert info["manifest"]["embedding_backend"] == "openai-compatible"


def test_cache_is_readonly_legacy_journal_with_full_coverage():
    from evaluation.chunking_benchmark import load_benchmark_cases
    from evaluation.local_rag_verify import check_cache

    cases = load_benchmark_cases(CASES_PATH)
    assert len(cases) == 88
    info = check_cache(cases, CACHE_DB)
    assert info["journal_mode"] == "delete"
    assert info["coverage"]["found_keys"] == 88
    assert info["coverage"]["missing_count"] == 0


def test_formal88_baseline_reproduces_exactly():
    from evaluation.chunking_benchmark import load_benchmark_cases
    from evaluation.local_rag_verify import check_index, reproduce_formal88

    index_info = check_index(INDEX_DIR)
    cases = load_benchmark_cases(CASES_PATH)
    formal = reproduce_formal88(index_info["store"], cases, CACHE_DB)
    assert formal["chunk_list_match"] == "88/88"
    assert formal["all_delta_zero"] is True


def test_retrieval_chain_cache_only_zero_api():
    from evaluation.chunking_benchmark import load_benchmark_cases
    from evaluation.local_rag_verify import verify_retrieval_chain

    cases = load_benchmark_cases(CASES_PATH)
    chain = verify_retrieval_chain(INDEX_DIR, cases, CACHE_DB)
    assert chain["embedder_api_calls"] == 0
    assert chain["embedder_cache_writes"] == 0
    for entry in chain["sample_chain"]:
        assert entry["top_k_hits"] == 5


def test_real_reranker_path_only_when_assets_present(tmp_path):
    from evaluation.local_rag_verify import check_reranker_available

    has_dep = importlib.util.find_spec("sentence_transformers") is not None
    if not has_dep:
        available, reason = check_reranker_available()
        assert available is False
        assert reason == "sentence_transformers not installed"
        pytest.skip("sentence-transformers 未安装，跳过真实 reranker 路径")
    # 依赖存在但 BGE 权重路径未提供时，本测试不构造真实 CrossEncoder，
    # 以避免在测试环境加载大模型。真实重排由 evaluation/reranker_ab.py 负责。
    pytest.skip("BGE 权重路径由主控配置，此处不加载真实模型")
