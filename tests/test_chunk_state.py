from __future__ import annotations

import importlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


class ChunkStateTests(unittest.TestCase):
    def _api(self):
        spec = importlib.util.find_spec("rag.chunk_state")
        self.assertIsNotNone(spec, "rag.chunk_state is missing")
        return importlib.import_module("rag.chunk_state")

    def test_boundary_cache_survives_reopen_without_source_text(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "boundary_cache.jsonl"
            source_text = "这是不允许写入缓存的医学原文"
            key = module.build_boundary_cache_key(
                pipeline_version="hybrid_v1",
                model_name="local-boundary-model",
                config_hash="c" * 64,
                document_checksum="d" * 64,
                window_text=source_text,
                candidate_offsets=[120, 160, 200],
            )
            cache = module.BoundaryDecisionCache(path)
            cache.put(
                key,
                candidate_id=2,
                status="selected",
                model_name="local-boundary-model",
                elapsed_ms=12.5,
            )

            reopened = module.BoundaryDecisionCache(path)
            decision = reopened.get(key)

            self.assertIsNotNone(decision)
            self.assertEqual(decision.candidate_id, 2)
            self.assertEqual(decision.status, "selected")
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn(source_text, raw)
            self.assertNotIn("window_text", raw)
            self.assertNotIn("api_key", raw.lower())

    def test_cache_key_changes_with_window_or_candidates(self) -> None:
        module = self._api()
        common = {
            "pipeline_version": "hybrid_v1",
            "model_name": "local",
            "config_hash": "c" * 64,
            "document_checksum": "d" * 64,
        }

        first = module.build_boundary_cache_key(
            **common, window_text="窗口甲", candidate_offsets=[10, 20]
        )
        second = module.build_boundary_cache_key(
            **common, window_text="窗口乙", candidate_offsets=[10, 20]
        )
        third = module.build_boundary_cache_key(
            **common, window_text="窗口甲", candidate_offsets=[10, 30]
        )

        self.assertEqual(len(first), 64)
        self.assertEqual(len({first, second, third}), 3)

    def test_checkpoint_is_atomic_and_survives_reopen(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run_manifest.json"
            store = module.RunCheckpointStore(path)
            self.assertFalse(store.is_complete("doc-1"))

            store.mark_complete("doc-1", chunk_count=3, output_checksum="a" * 64)
            reopened = module.RunCheckpointStore(path)

            self.assertTrue(reopened.is_complete("doc-1"))
            self.assertEqual(reopened.completed_ids(), {"doc-1"})
            parsed = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["documents"]["doc-1"]["chunk_count"], 3)
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_invalid_cache_and_checkpoint_values_are_rejected(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temp:
            cache = module.BoundaryDecisionCache(Path(temp) / "cache.jsonl")
            with self.assertRaises(ValueError):
                cache.put("not-a-sha256", candidate_id=1, status="selected", model_name="m")
            store = module.RunCheckpointStore(Path(temp) / "manifest.json")
            with self.assertRaises(ValueError):
                store.mark_complete("doc-1", chunk_count=0, output_checksum="a" * 64)


if __name__ == "__main__":
    unittest.main()
