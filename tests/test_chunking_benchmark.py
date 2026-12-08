import json
import tempfile
import unittest
from pathlib import Path

from rag.schemas import DocumentChunk


class KeywordEmbedder:
    model_name = "deterministic-hash-v1"
    dimension = 2

    @staticmethod
    def _vector(text: str) -> list[float]:
        return [1.0, 0.0] if "血压目标" in text else [0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def chunk(
    chunk_id: str,
    doc_id: str,
    text: str,
    start: int,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        title=doc_id,
        section_path=["测试"],
        chunk_index=0,
        char_start=start,
        char_end=start + len(text),
        metadata={"source_url": "https://example.test/source"},
    )


class ChunkingBenchmarkTests(unittest.TestCase):
    def test_case_loader_rejects_unknown_fields_duplicates_and_empty_evidence(self):
        from evaluation.chunking_benchmark import load_benchmark_cases

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cases.jsonl"
            path.write_text(
                '{"case_id":"a","query":"问题","expected_doc_id":"d1",'
                '"evidence_terms":["证据"],"invented":true}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown field"):
                load_benchmark_cases(path)

            path.write_text(
                '{"case_id":"a","query":"问题","expected_doc_id":"d1","evidence_terms":["证据"]}\n'
                '{"case_id":"a","query":"另一个问题","expected_doc_id":"d1","evidence_terms":["证据"]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate case_id"):
                load_benchmark_cases(path)

            path.write_text(
                '{"case_id":"a","query":"问题","expected_doc_id":"d1","evidence_terms":[]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "evidence_terms"):
                load_benchmark_cases(path)

    def test_evidence_hit_requires_all_terms_in_one_expected_document_chunk(self):
        from evaluation.chunking_benchmark import ChunkingBenchmarkCase, evaluate_chunk_set

        case = ChunkingBenchmarkCase(
            case_id="case-1",
            query="血压目标是什么",
            expected_doc_id="target",
            evidence_terms=("低盐", "运动"),
        )
        baseline = [
            chunk("b1", "target", "血压目标包括低盐。", 0),
            chunk("b2", "target", "运动建议。", 20),
            chunk("b3", "other", "无关内容。", 0),
        ]
        metrics = evaluate_chunk_set(
            name="baseline",
            chunks=baseline,
            cases=[case],
            embedder=KeywordEmbedder(),
            top_k=3,
        )

        self.assertEqual(metrics["document_hit_at_1"], 1.0)
        self.assertEqual(metrics["evidence_hit_at_1"], 0.0)
        self.assertEqual(metrics["evidence_hit_at_3"], 0.0)
        self.assertEqual(metrics["evidence_mrr"], 0.0)

    def test_ab_report_exposes_hybrid_evidence_gain_and_deterministic_label(self):
        from evaluation.chunking_benchmark import ChunkingBenchmarkCase, run_ab_benchmark

        case = ChunkingBenchmarkCase(
            case_id="case-1",
            query="血压目标是什么",
            expected_doc_id="target",
            evidence_terms=("低盐", "运动"),
        )
        baseline = [
            chunk("b1", "target", "血压目标包括低盐。", 0),
            chunk("b2", "target", "运动建议。", 20),
        ]
        hybrid = [
            chunk("h1", "target", "血压目标包括低盐与运动建议。", 0),
        ]

        report = run_ab_benchmark(
            baseline_chunks=baseline,
            hybrid_chunks=hybrid,
            cases=[case],
            embedder=KeywordEmbedder(),
            top_k=3,
        )

        self.assertEqual(report["evidence_label"], "DETERMINISTIC TEST")
        self.assertEqual(report["systems"]["baseline"]["evidence_hit_at_1"], 0.0)
        self.assertEqual(report["systems"]["hybrid"]["evidence_hit_at_1"], 1.0)
        self.assertEqual(report["comparison"]["evidence_hit_at_1_delta"], 1.0)
        self.assertNotIn("medical_accuracy", report)

    def test_chunk_directory_loader_accepts_per_document_files_and_rejects_duplicates(self):
        from evaluation.chunking_benchmark import load_chunk_set

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            value = chunk("same", "d1", "血压目标。", 0).to_dict()
            (root / "a.chunks.jsonl").write_text(
                json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            loaded = load_chunk_set(root)
            self.assertEqual([item.chunk_id for item in loaded], ["same"])

            (root / "b.chunks.jsonl").write_text(
                json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate chunk_id"):
                load_chunk_set(root)


if __name__ == "__main__":
    unittest.main()
