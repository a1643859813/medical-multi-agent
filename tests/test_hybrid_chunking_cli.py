import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class HybridChunkingCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "raw").mkdir()
        self.texts = {
            "doc_a": "# 第一节\n" + "这是完整的医学工程测试句子。" * 80,
            "doc_b": "# 第二节\n" + "这是另一段仅用于切片测试的文本。" * 70,
        }
        rows = []
        for doc_id, text in self.texts.items():
            file_name = f"{doc_id}.txt"
            (self.root / "raw" / file_name).write_text(text, encoding="utf-8")
            rows.append({
                "doc_id": doc_id,
                "title": doc_id,
                "file_path": file_name,
                "source_type": "synthetic_test",
            })
        self.documents_manifest = self.root / "raw" / "documents.jsonl"
        self.documents_manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        self.selection_manifest = self.root / "selection.jsonl"
        self.selection_manifest.write_text(
            '{"doc_id":"doc_a"}\n{"doc_id":"doc_b"}\n',
            encoding="utf-8",
        )
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({
            "min_chunk_chars": 100,
            "target_chunk_chars": 240,
            "max_chunk_chars": 360,
            "quality_threshold": 0.45,
        }), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def _run(self, *extra):
        from rag.run_hybrid_chunking import main

        return main([
            "--config", "config.json",
            "--documents-manifest", "raw/documents.jsonl",
            "--selection-manifest", "selection.jsonl",
            "--output-dir", "out",
            *extra,
        ], project_root=self.root)

    def test_offline_run_writes_exact_source_chunks_and_text_free_summary(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            self.assertEqual(self._run(), 0)

        output = self.root / "out"
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["documents"], 2)
        self.assertEqual(summary["processed_documents"], 2)
        self.assertEqual(summary["api_calls"], 0)
        self.assertEqual(summary["embedding_calls"], 0)
        self.assertNotIn("text", summary)

        for doc_id, source in self.texts.items():
            rows = [
                json.loads(line)
                for line in (output / "documents" / f"{doc_id}.chunks.jsonl")
                .read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(rows), 0)
            for row in rows:
                self.assertEqual(row["text"], source[row["char_start"]:row["char_end"]])
                self.assertIn("parent_section_id", row["metadata"])
            report = json.loads(
                (output / "documents" / f"{doc_id}.report.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("text", report)

        self.assertFalse(list(output.rglob("*.tmp")))

    def test_resume_skips_valid_outputs_but_rebuilds_a_corrupt_document(self):
        self.assertEqual(self._run(), 0)
        output = self.root / "out"
        a_path = output / "documents" / "doc_a.chunks.jsonl"
        b_path = output / "documents" / "doc_b.chunks.jsonl"
        a_checksum = hashlib.sha256(a_path.read_bytes()).hexdigest()
        b_checksum = hashlib.sha256(b_path.read_bytes()).hexdigest()

        self.assertEqual(self._run("--resume"), 0)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["processed_documents"], 0)
        self.assertEqual(summary["skipped_documents"], 2)
        self.assertEqual(hashlib.sha256(a_path.read_bytes()).hexdigest(), a_checksum)

        b_path.write_text("corrupt\n", encoding="utf-8")
        self.assertEqual(self._run("--resume"), 0)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["processed_documents"], 1)
        self.assertEqual(summary["skipped_documents"], 1)
        self.assertEqual(hashlib.sha256(a_path.read_bytes()).hexdigest(), a_checksum)
        self.assertEqual(hashlib.sha256(b_path.read_bytes()).hexdigest(), b_checksum)

    def test_rejects_unknown_config_and_unsafe_output_path(self):
        from rag.run_hybrid_chunking import main

        bad = json.loads(self.config.read_text(encoding="utf-8"))
        bad["api_key"] = "must-not-be-accepted"
        self.config.write_text(json.dumps(bad), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown config field"):
            self._run()

        bad.pop("api_key")
        self.config.write_text(json.dumps(bad), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "safe project-relative"):
            main([
                "--config", "config.json",
                "--documents-manifest", "raw/documents.jsonl",
                "--selection-manifest", "selection.jsonl",
                "--output-dir", "../outside",
            ], project_root=self.root)

    def test_selection_manifest_rejects_duplicates_and_unknown_documents(self):
        self.selection_manifest.write_text(
            '{"doc_id":"doc_a"}\n{"doc_id":"doc_a"}\n', encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "duplicate doc_id"):
            self._run()

        self.selection_manifest.write_text('{"doc_id":"missing"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown selected document"):
            self._run()


if __name__ == "__main__":
    unittest.main()
