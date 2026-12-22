"""Unit tests for P0 Hybrid RAG: medical tokenizer, BM25Store, RRF Retriever, and Dev/Test eval."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.hybrid_retrieval_eval import (
    DEFAULT_DEV_PATH,
    DEFAULT_TEST_PATH,
    run_offline_evaluation,
)
from rag.bm25_store import BM25Store
from rag.medical_tokenizer import tokenize_medical
from rag.retriever import Retriever
from rag.schemas import DocumentChunk, SearchHit
from rag.vector_store import InMemoryVectorStore


def _make_chunk(cid: str, doc_id: str, title: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        doc_id=doc_id,
        title=title,
        text=text,
        section_path=["正文"],
        chunk_index=0,
        char_start=0,
        char_end=max(1, len(text)),
        metadata={"source_type": "clinical_guideline"},
    )


class _StubEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def embed_query(self, text: str) -> list[float]:
        return self._vectors[text]


class MedicalTokenizerTests(unittest.TestCase):
    def test_preserves_acronyms_drugs_and_numeric_units(self) -> None:
        tokens = tokenize_medical(
            "极高危人群LDL-C目标<1.8mmol/L，血压140/90 mmHg，HBV DNA阳性用奥司他韦或二甲双胍。"
        )
        self.assertIn("ldl-c", tokens)
        self.assertIn("1.8mmol/l", tokens)
        self.assertIn("140/90mmhg", tokens)
        self.assertIn("hbv_dna", tokens)
        self.assertIn("奥司他韦", tokens)
        self.assertIn("二甲双胍", tokens)

    def test_preserves_high_value_single_cjk_medical_chars(self) -> None:
        tokens = tokenize_medical("慢性肾脏病为什么要限制钠？")
        self.assertIn("钠", tokens)
        self.assertIn("慢性肾脏病", tokens)


class BM25StoreTests(unittest.TestCase):
    def test_search_ranks_exact_medical_acronym_first_and_persists(self) -> None:
        chunks = [
            _make_chunk("c1", "d1", "肝损伤指南", "药物性肝损伤是指药物诱发的肝脏损伤。"),
            _make_chunk("c2", "d1", "肝损伤指南", "DILI因果关系评估推荐使用RUCAM量表评分。"),
            _make_chunk("c3", "d2", "血脂指南", "LDL-C是血脂管理的首要干预靶点。"),
        ]
        store = BM25Store.from_chunks(chunks)
        hits = store.search("DILI RUCAM量表评估", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.chunk_id, "c2")

        # Persistence round-trip
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bm25.json"
            store.save(p)
            loaded = BM25Store.load(p)
            self.assertEqual(loaded.count, 3)
            hits2 = loaded.search("LDL-C", top_k=2)
            self.assertEqual(hits2[0].chunk.chunk_id, "c3")

    def test_duplicate_chunk_id_rejected(self) -> None:
        c = _make_chunk("dup", "d1", "t", "高血压诊断标准")
        store = BM25Store()
        store.add([c])
        with self.assertRaises(ValueError):
            store.add([c])


class HybridRetrieverRRFTests(unittest.TestCase):
    def test_rrf_k60_fusion_dedup_and_provenance(self) -> None:
        c1 = _make_chunk("c1", "d1", "糖尿病足指南", "糖尿病足概述与发病机制说明。")
        c2 = _make_chunk("c2", "d1", "糖尿病足指南", "糖尿病足Wagner分级法分为0到5级。")
        c3 = _make_chunk("c3", "d2", "高血压指南", "高血压诊室诊断标准为140/90mmHg。")

        vstore = InMemoryVectorStore()
        # Dense ranks c1 (#1) > c2 (#2) > c3 (#3)
        vstore.add([c1, c2, c3], [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
        embedder = _StubEmbedder({"Wagner分级": [0.99, 0.14]})
        bm25 = BM25Store.from_chunks([c1, c2, c3])

        retriever = Retriever(
            embedder,
            vstore,
            bm25_store=bm25,
            retrieval_mode="hybrid",
            rrf_k=60,
            candidate_pool_k=10,
        )

        dense_res = retriever.retrieve_with_status("Wagner分级", top_k=3, retrieval_mode="dense")
        self.assertEqual(dense_res.chunks[0].chunk.chunk_id, "c1")
        self.assertEqual(dense_res.retrieval_mode, "dense")
        self.assertEqual(dense_res.provenance["c1"]["source"], "dense")

        bm25_res = retriever.retrieve_with_status("Wagner分级", top_k=3, retrieval_mode="bm25")
        self.assertEqual(bm25_res.chunks[0].chunk.chunk_id, "c2")
        self.assertEqual(bm25_res.provenance["c2"]["source"], "bm25")

        hybrid_res = retriever.retrieve_with_status("Wagner分级", top_k=3, retrieval_mode="hybrid")
        self.assertEqual(hybrid_res.retrieval_mode, "hybrid")
        # c2 is rank #1 in BM25 and rank #2 in Dense -> highest RRF score!
        self.assertEqual(hybrid_res.chunks[0].chunk.chunk_id, "c2")
        self.assertAlmostEqual(
            hybrid_res.chunks[0].score,
            1.0 / (60 + 2) + 1.0 / (60 + 1),
            places=6,
        )
        self.assertEqual(hybrid_res.provenance["c2"]["source"], "both")
        self.assertEqual(hybrid_res.provenance["c2"]["dense_rank"], 2)
        self.assertEqual(hybrid_res.provenance["c2"]["bm25_rank"], 1)

        # max_chunks_per_document filter still works cleanly
        capped = retriever.retrieve_with_status(
            "Wagner分级", top_k=3, max_chunks_per_document=1, retrieval_mode="hybrid"
        )
        doc_ids = [h.chunk.doc_id for h in capped.chunks]
        self.assertEqual(len(doc_ids), len(set(doc_ids)))

    def test_invalid_retrieval_mode_raises(self) -> None:
        vstore = InMemoryVectorStore()
        with self.assertRaises(ValueError):
            Retriever(_StubEmbedder({}), vstore, retrieval_mode="invalid")


class HybridEvalDatasetAndRunnerTests(unittest.TestCase):
    def test_dev_and_test_splits_are_strictly_disjoint(self) -> None:
        dev = [json.loads(l) for l in DEFAULT_DEV_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        test = [json.loads(l) for l in DEFAULT_TEST_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        dev_ids = {r["case_id"] for r in dev}
        test_ids = {r["case_id"] for r in test}
        dev_queries = {r["query"] for r in dev}
        test_queries = {r["query"] for r in test}
        self.assertEqual(dev_ids & test_ids, set())
        self.assertEqual(dev_queries & test_queries, set())
        self.assertGreaterEqual(len(dev), 20)
        self.assertGreaterEqual(len(test), 30)

    def test_offline_evaluation_reports_separated_retrieval_and_gate_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_offline_evaluation(split="test", rrf_k=60, output_dir=Path(tmp))
            self.assertEqual(report["eval_mode"], "offline_self_contained")
            for key in ("A_dense_only", "B_bm25_only", "C_hybrid_rrf"):
                grp = report["groups"][key]
                self.assertEqual(grp["status"], "completed")
                self.assertIn("retrieval_metrics", grp)
                self.assertIn("answer_refusal_gate_metrics", grp)
                self.assertIsNotNone(grp["retrieval_metrics"]["chunk_hit_at_1"])
                self.assertIsNotNone(grp["retrieval_metrics"]["mrr_at_3"])
                self.assertIsNotNone(grp["retrieval_metrics"]["recall_at_5"])
                self.assertIsNotNone(grp["retrieval_metrics"]["full_evidence_coverage"])
                self.assertIsNotNone(grp["answer_refusal_gate_metrics"]["unanswerable_refusal_rate"])
                self.assertIsNotNone(grp["answer_refusal_gate_metrics"]["answerable_false_refusal_rate"])
            self.assertEqual(report["groups"]["D_hybrid_reranker"]["status"], "skipped")

    def test_colloquial_and_paraphrase_datasets_are_valid(self) -> None:
        from project_paths import PROJECT_ROOT

        core39_col = PROJECT_ROOT / "evaluation" / "datasets" / "core39_colloquial_eval.jsonl"
        rows = [json.loads(l) for l in core39_col.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rows), 30)
        self.assertEqual(sum(1 for r in rows if r["answerable"]), 24)
        self.assertEqual(sum(1 for r in rows if not r["answerable"]), 6)

        with tempfile.TemporaryDirectory() as tmp:
            para = run_offline_evaluation(split="paraphrase", rrf_k=60, output_dir=Path(tmp))
            self.assertEqual(para["groups"]["C_hybrid_rrf"]["denominators"]["total_cases"], 16)

    def test_gate_v2_prevents_bm25_scale_drift_and_unseen_set_is_disjoint(self) -> None:
        from evaluation.hybrid_retrieval_eval import _should_refuse_v1, _should_refuse_v2
        from project_paths import PROJECT_ROOT

        # Simulate a 2605-chunk corpus where an unanswerable query gets an inflated
        # BM25 score (28.0 > 10.0) and 2 stray token overlaps, while Dense cosine is low (0.35).
        chunk = _make_chunk(
            "c_noise",
            "d_noise",
            "指南",
            "参数与标准在临床管理中需结合风险评估确定。",
        )
        hit = SearchHit(chunk, 0.032, 1)
        prov = {"c_noise": {"source": "both", "dense_score": 0.35, "bm25_score": 28.0}}
        unans_q = "达芬奇手术机器人前列腺根治术机械臂扭矩标定参数和标准是多少？"

        # Legacy V1 fails to refuse because bm25_score >= 10.0 and overlap >= 2!
        self.assertFalse(_should_refuse_v1(unans_q, [hit], "hybrid", prov))
        # Scale-invariant V2 refuses because Dense cosine 0.35 < 0.52 (and BM25 coverage < 0.12)!
        self.assertTrue(_should_refuse_v2(unans_q, [hit], "hybrid", prov))
        self.assertTrue(_should_refuse_v2(unans_q, [hit], "bm25", prov))

        # High-confidence colloquial Dense hit (0.65 cosine, 0 lexical overlap) is NOT falsely refused in V2.
        col_chunk = _make_chunk("c_wagner", "d_df", "糖尿病足指南", "糖尿病足Wagner分级法分为0到5级。")
        col_hit = SearchHit(col_chunk, 0.65, 1)
        col_prov = {"c_wagner": {"source": "dense", "dense_score": 0.65, "bm25_score": None}}
        self.assertFalse(_should_refuse_v2("老糖友脚烂发黑怎么分轻重？", [col_hit], "dense", col_prov))

        # Unseen core39 refusal test set has zero query overlap with existing core39 sets.
        unseen = [
            json.loads(l)
            for l in (PROJECT_ROOT / "evaluation/datasets/core39_refusal_unseen_test.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l.strip()
        ]
        col30 = [
            json.loads(l)
            for l in (PROJECT_ROOT / "evaluation/datasets/core39_colloquial_eval.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l.strip()
        ]
        formal88 = [
            json.loads(l)
            for l in (PROJECT_ROOT / "evaluation/datasets/chunking_core39_cases.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l.strip()
        ]
        self.assertEqual(len(unseen), 24)
        self.assertEqual(sum(1 for r in unseen if r["answerable"]), 16)
        self.assertEqual(sum(1 for r in unseen if not r["answerable"]), 8)
        unseen_q = {r["query"] for r in unseen}
        self.assertEqual(unseen_q & {r["query"] for r in col30}, set())
        self.assertEqual(unseen_q & {r["query"] for r in formal88}, set())

        # Side-by-side gate_version="both" preserves retrieval metrics and reports V1 + V2.
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_offline_evaluation(split="test", rrf_k=60, gate_version="both", output_dir=Path(tmp))
            self.assertIn("answer_refusal_gate_v2_metrics", rep["groups"]["C_hybrid_rrf"])


if __name__ == "__main__":
    unittest.main()
