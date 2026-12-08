import unittest
from rag.embeddings import DeterministicHashEmbedder, SentenceTransformerEmbedder
from rag.reranker import NoOpReranker, LocalCrossEncoderReranker
from rag.schemas import DocumentChunk, SearchHit
from evaluation.retrieval_metrics import RetrievalCaseResult, compute_retrieval_metrics

class StageGRetrievalTests(unittest.TestCase):
    def test_missing_local_embedding_path_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "automatic download is disabled"):
            SentenceTransformerEmbedder("missing-local-bge").embed_query("高血压")
    def test_missing_local_reranker_path_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "automatic download is disabled"):
            LocalCrossEncoderReranker("missing-local-reranker")
    def test_noop_reranker_preserves_provenance(self):
        chunk=DocumentChunk("c1","d1","文本","标题",[],0,0,2,{"source_type":"guideline"})
        hits=NoOpReranker().rerank("查询",[SearchHit(chunk,.9,1)],1)
        self.assertEqual(hits[0].chunk.chunk_id,"c1")
        self.assertEqual(hits[0].chunk.doc_id,"d1")
    def test_recall_mrr_and_hit_rates(self):
        result=RetrievalCaseResult("x","knowledge",["d2","d1","d3"],["d1"])
        metrics=compute_retrieval_metrics([result])
        self.assertEqual(metrics["recall_at_1"],0.0)
        self.assertEqual(metrics["recall_at_3"],1.0)
        self.assertAlmostEqual(metrics["mrr"],.5)
        self.assertEqual(metrics["hit_rate_at_3"],1.0)
    def test_no_result_metrics_keep_none_semantics(self):
        metrics=compute_retrieval_metrics([])
        self.assertIsNone(metrics["recall_at_1"])
        self.assertIsNone(metrics["mrr"])
        self.assertIsNone(metrics["retrieval_latency"])
