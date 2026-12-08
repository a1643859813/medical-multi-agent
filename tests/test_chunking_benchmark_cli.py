import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.schemas import DocumentChunk


def write_chunk_set(root: Path, name: str, text: str) -> None:
    target = root / name
    target.mkdir()
    chunk = DocumentChunk(
        chunk_id=f"{name}-chunk",
        doc_id="doc-target",
        text=text,
        title="测试文档",
        section_path=["测试"],
        chunk_index=0,
        char_start=0,
        char_end=len(text),
        metadata={},
    )
    (target / "doc-target.chunks.jsonl").write_text(
        json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n", encoding="utf-8"
    )


class ChunkingBenchmarkCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        write_chunk_set(self.root, "baseline", "血压目标包括低盐和运动。")
        write_chunk_set(self.root, "hybrid", "血压目标包括低盐和运动。")
        (self.root / "cases.jsonl").write_text(
            '{"case_id":"c1","query":"血压目标",'
            '"expected_doc_id":"doc-target","evidence_terms":["低盐","运动"]}\n',
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_hash_cli_is_offline_and_labels_output_as_deterministic_test(self):
        from evaluation.run_chunking_benchmark import main

        with patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            result = main([
                "--baseline", "baseline",
                "--hybrid", "hybrid",
                "--cases", "cases.jsonl",
                "--output", "reports/result.json",
                "--backend", "hash",
            ], project_root=self.root)

        self.assertEqual(result, 0)
        report = json.loads(
            (self.root / "reports" / "result.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["evidence_label"], "DETERMINISTIC TEST")
        self.assertEqual(report["embedding_model"], "deterministic-hash-v1")
        self.assertFalse(report["medical_quality_claim"])
        self.assertFalse(list(self.root.rglob("*.tmp")))

    def test_sentence_transformer_backend_requires_existing_local_directory(self):
        from evaluation.run_chunking_benchmark import main

        args = [
            "--baseline", "baseline",
            "--hybrid", "hybrid",
            "--cases", "cases.jsonl",
            "--output", "reports/result.json",
            "--backend", "sentence-transformer",
        ]
        with self.assertRaisesRegex(ValueError, "model-path is required"):
            main(args, project_root=self.root)

        with self.assertRaisesRegex(ValueError, "local model directory"):
            main(args + ["--model-path", "missing-bge"], project_root=self.root)

    def test_output_must_remain_inside_project_root(self):
        from evaluation.run_chunking_benchmark import main

        with self.assertRaisesRegex(ValueError, "safe project-relative"):
            main([
                "--baseline", "baseline",
                "--hybrid", "hybrid",
                "--cases", "cases.jsonl",
                "--output", "../outside.json",
                "--backend", "hash",
            ], project_root=self.root)


if __name__ == "__main__":
    unittest.main()
