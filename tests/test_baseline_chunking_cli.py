from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.schemas import SourceDocument


class BaselineChunkingCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "documents.jsonl").write_text("{}\n", encoding="utf-8")
        (self.root / "selection.jsonl").write_text(
            '{"doc_id":"doc_b"}\n{"doc_id":"doc_a"}\n',
            encoding="utf-8",
        )
        self.documents = [
            SourceDocument("doc_a", "A", "甲。" * 350),
            SourceDocument("doc_b", "B", "乙。" * 350),
        ]

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run(self, output: str = "out") -> int:
        from rag.run_baseline_chunking import main

        with patch(
            "rag.run_baseline_chunking.load_documents",
            return_value=self.documents,
        ):
            return main(
                [
                    "--documents-manifest", "documents.jsonl",
                    "--selection-manifest", "selection.jsonl",
                    "--output-dir", output,
                ],
                project_root=self.root,
            )

    def test_exports_selected_documents_in_manifest_order(self) -> None:
        self.assertEqual(self._run(), 0)
        output = self.root / "out"
        rows = [
            json.loads(line)
            for line in (output / "baseline_chunks.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(list(dict.fromkeys(row["doc_id"] for row in rows)), ["doc_b", "doc_a"])
        self.assertEqual(len({row["chunk_id"] for row in rows}), len(rows))
        self.assertTrue((output / "documents" / "doc_a.chunks.jsonl").is_file())
        self.assertTrue((output / "documents" / "doc_b.chunks.jsonl").is_file())
        self.assertFalse(list(output.rglob("*.tmp")))

    def test_summary_records_fixed_baseline_policy_and_exact_source_slices(self) -> None:
        self.assertEqual(self._run(), 0)
        output = self.root / "out"
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["documents"], 2)
        self.assertEqual(summary["chunker"], "section_aware")
        self.assertEqual(
            summary["chunker_config"],
            {"max_chars": 600, "overlap_chars": 80, "min_chunk_chars": 80},
        )
        self.assertFalse(summary["network_used"])
        source = {item.doc_id: item.text for item in self.documents}
        for path in (output / "documents").glob("*.chunks.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.assertEqual(
                    row["text"],
                    source[row["doc_id"]][row["char_start"]:row["char_end"]],
                )

    def test_rejects_output_escape_and_missing_selection(self) -> None:
        with self.assertRaisesRegex(ValueError, "output_dir"):
            self._run("../escape")
        (self.root / "selection.jsonl").write_text(
            '{"doc_id":"missing"}\n', encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "unknown selected document"):
            self._run()


if __name__ == "__main__":
    unittest.main()
