from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.run_semantic_chunking import load_env_file
from rag.semantic_chunker import SemanticChunkingConfig


class SemanticChunkEnvironmentTests(unittest.TestCase):
    def test_env_file_loads_requested_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text("SEMANTIC_CHUNK_API_KEY=test-secret\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                loaded = load_env_file(path, "SEMANTIC_CHUNK_API_KEY")
                self.assertTrue(loaded)
                self.assertEqual(os.environ["SEMANTIC_CHUNK_API_KEY"], "test-secret")

    def test_existing_environment_value_wins(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text("SEMANTIC_CHUNK_API_KEY=file-secret\n", encoding="utf-8")
            with patch.dict(os.environ, {"SEMANTIC_CHUNK_API_KEY": "process-secret"}, clear=True):
                loaded = load_env_file(path, "SEMANTIC_CHUNK_API_KEY")
                self.assertFalse(loaded)
                self.assertEqual(os.environ["SEMANTIC_CHUNK_API_KEY"], "process-secret")

    def test_env_loader_ignores_unrelated_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text("OTHER_SECRET=do-not-load\nSEMANTIC_CHUNK_API_KEY=needed\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                load_env_file(path, "SEMANTIC_CHUNK_API_KEY")
                self.assertNotIn("OTHER_SECRET", os.environ)

    def test_env_loader_rejects_duplicate_requested_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text("SEMANTIC_CHUNK_API_KEY=a\nSEMANTIC_CHUNK_API_KEY=b\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "duplicate"):
                load_env_file(path, "SEMANTIC_CHUNK_API_KEY")

    def test_real_config_is_valid_and_has_no_literal_secret(self) -> None:
        root = Path(__file__).parents[1]
        path = root / "config" / "semantic_chunking.json"
        config = SemanticChunkingConfig.from_json(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(config.api_key_env, "SEMANTIC_CHUNK_API_KEY")
        self.assertEqual(config.selector_type, "embedding")
        self.assertEqual(config.model, "text-embedding-v4")
        self.assertEqual(config.embedding_dimensions, 1024)
        self.assertEqual(config.base_url, "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.assertFalse(any(str(value).startswith("sk-") for value in raw.values()))


if __name__ == "__main__":
    unittest.main()
