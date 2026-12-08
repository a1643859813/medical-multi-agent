import unittest

from evaluation.chunking_benchmark import ChunkingBenchmarkCase, run_ab_benchmark
from rag.schemas import DocumentChunk


class CustomEmbedder:
    model_name = "custom-test-embedder"
    dimension = 2

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class ChunkingBenchmarkLabelTests(unittest.TestCase):
    def test_unknown_embedder_cannot_be_mislabeled_as_real(self):
        text = "证据内容。"
        item = DocumentChunk(
            "c1", "d1", text, "标题", [], 0, 0, len(text), {}
        )
        case = ChunkingBenchmarkCase("case", "问题", "d1", ("证据",))

        report = run_ab_benchmark(
            baseline_chunks=[item],
            hybrid_chunks=[item],
            cases=[case],
            embedder=CustomEmbedder(),
        )

        self.assertEqual(report["evidence_label"], "CUSTOM TEST")
        self.assertFalse(report["medical_quality_claim"])


if __name__ == "__main__":
    unittest.main()
