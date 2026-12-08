from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.schemas import DocumentChunk, SourceDocument


class FakeSemanticChunker:
    name = "semantic_api_constrained"
    calls: list[str] = []
    fail_on: set[str] = set()

    def __init__(self, config, progress_callback=None) -> None:
        self.config = config
        self.progress_callback = progress_callback
        self.last_report = {}

    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        type(self).calls.append(document.doc_id)
        if document.doc_id in type(self).fail_on:
            raise RuntimeError("simulated interruption")
        chunk = DocumentChunk(
            chunk_id=hashlib.sha256(document.text.encode("utf-8")).hexdigest(),
            doc_id=document.doc_id,
            text=document.text,
            title=document.title,
            section_path=[],
            chunk_index=0,
            char_start=0,
            char_end=len(document.text),
            metadata={"chunking_method": self.name},
        )
        self.last_report = {
            "status": "semantic",
            "api_calls": 1,
            "unit_count": 1,
            "chunk_count": 1,
            "model": self.config.model,
            "successful_block_count": 1,
            "fallback_block_count": 0,
            "fallback_error_counts": {},
        }
        return [chunk]


class SemanticResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({
            "base_url": "https://api.example/v1",
            "model": "embedding-v1",
            "selector_type": "embedding",
            "require_api_key": False,
            "min_chunk_chars": 10,
            "target_chunk_chars": 20,
            "max_chunk_chars": 40,
            "coarse_block_chars": 80,
            "baseline_max_chars": 40,
            "baseline_overlap_chars": 5,
            "baseline_min_chunk_chars": 5,
        }), encoding="utf-8")
        self.documents_manifest = self.root / "documents.jsonl"
        self.documents_manifest.write_text("{}\n", encoding="utf-8")
        self.selection = self.root / "selection.jsonl"
        self.selection.write_text(
            '{"doc_id":"doc_a"}\n{"doc_id":"doc_b"}\n',
            encoding="utf-8",
        )
        self.documents = [
            SourceDocument("doc_a", "A", "alpha source text"),
            SourceDocument("doc_b", "B", "beta source text"),
        ]
        FakeSemanticChunker.calls = []
        FakeSemanticChunker.fail_on = set()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run(self, *extra: str, documents=None) -> int:
        from rag.run_semantic_chunking import main

        active = self.documents if documents is None else documents
        with patch(
            "rag.run_semantic_chunking.load_documents",
            return_value=active,
        ), patch(
            "rag.run_semantic_chunking.SemanticAPIChunker",
            FakeSemanticChunker,
        ):
            return main([
                "--config", str(self.config),
                "--documents-manifest", str(self.documents_manifest),
                "--selection-manifest", str(self.selection),
                "--output-dir", str(self.root / "out"),
                "--env-file", str(self.root / ".env"),
                *extra,
            ])

    def test_interrupted_run_keeps_completed_document_and_resume_skips_it(self) -> None:
        FakeSemanticChunker.fail_on = {"doc_b"}
        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            self._run()

        output = self.root / "out"
        self.assertTrue((output / "documents" / "doc_a.chunks.jsonl").is_file())
        self.assertTrue((output / "documents" / "doc_a.report.json").is_file())
        self.assertFalse((output / "documents" / "doc_b.chunks.jsonl").exists())
        self.assertIn(
            "doc_a",
            json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))["documents"],
        )

        FakeSemanticChunker.calls = []
        FakeSemanticChunker.fail_on = set()
        self.assertEqual(self._run("--resume"), 0)
        self.assertEqual(FakeSemanticChunker.calls, ["doc_b"])
        summary = json.loads(
            (output / "semantic_summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(summary["processed_documents"], 1)
        self.assertEqual(summary["skipped_documents"], 1)
        self.assertEqual(summary["documents"], 2)

    def test_resume_rebuilds_only_corrupt_document(self) -> None:
        self.assertEqual(self._run(), 0)
        output = self.root / "out"
        a_path = output / "documents" / "doc_a.chunks.jsonl"
        b_path = output / "documents" / "doc_b.chunks.jsonl"
        a_checksum = hashlib.sha256(a_path.read_bytes()).hexdigest()
        b_checksum = hashlib.sha256(b_path.read_bytes()).hexdigest()
        b_path.write_text("corrupt\n", encoding="utf-8")

        FakeSemanticChunker.calls = []
        self.assertEqual(self._run("--resume"), 0)

        self.assertEqual(FakeSemanticChunker.calls, ["doc_b"])
        self.assertEqual(hashlib.sha256(a_path.read_bytes()).hexdigest(), a_checksum)
        self.assertEqual(hashlib.sha256(b_path.read_bytes()).hexdigest(), b_checksum)

    def test_config_or_source_change_is_not_reused(self) -> None:
        self.assertEqual(self._run(), 0)
        config = json.loads(self.config.read_text(encoding="utf-8"))
        config["model"] = "embedding-v2"
        self.config.write_text(json.dumps(config), encoding="utf-8")

        FakeSemanticChunker.calls = []
        self.assertEqual(self._run("--resume"), 0)
        self.assertEqual(FakeSemanticChunker.calls, ["doc_a", "doc_b"])

        changed = [
            SourceDocument("doc_a", "A", "changed alpha source text"),
            self.documents[1],
        ]
        FakeSemanticChunker.calls = []
        self.assertEqual(self._run("--resume", documents=changed), 0)
        self.assertEqual(FakeSemanticChunker.calls, ["doc_a"])

    def test_final_aggregation_is_deterministic_and_has_no_temp_files(self) -> None:
        self.assertEqual(self._run(), 0)
        output = self.root / "out"
        rows = [
            json.loads(line)
            for line in (output / "semantic_chunks.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        reports = [
            json.loads(line)
            for line in (output / "semantic_reports.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([row["doc_id"] for row in rows], ["doc_a", "doc_b"])
        self.assertEqual([row["doc_id"] for row in reports], ["doc_a", "doc_b"])
        self.assertEqual(len({row["chunk_id"] for row in rows}), 2)
        self.assertFalse(list(output.rglob("*.tmp")))
        manifest = (output / "run_manifest.json").read_text(encoding="utf-8")
        self.assertNotIn("source text", manifest)
        self.assertNotIn("api_key", manifest.lower())


if __name__ == "__main__":
    unittest.main()
