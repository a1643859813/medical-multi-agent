from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class _Response:
    def __init__(self, value: dict) -> None:
        self.payload = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return self.payload


class OpenAICompatibleEmbedderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache" / "embeddings.sqlite3"
        self.previous = os.environ.get("TEST_EMBEDDING_KEY")
        os.environ["TEST_EMBEDDING_KEY"] = "secret-for-test"

    def tearDown(self) -> None:
        if self.previous is None:
            os.environ.pop("TEST_EMBEDDING_KEY", None)
        else:
            os.environ["TEST_EMBEDDING_KEY"] = self.previous
        self.temp.cleanup()

    def _embedder(self):
        from rag.api_embeddings import OpenAICompatibleEmbedder

        return OpenAICompatibleEmbedder(
            base_url="https://api.example/v1",
            model="embedding-v1",
            api_key_env="TEST_EMBEDDING_KEY",
            dimensions=3,
            batch_size=2,
            timeout_seconds=5,
            max_retries=0,
            cache_path=self.cache,
        )

    def test_posts_embeddings_payload_and_restores_index_order(self) -> None:
        captured = {}

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            captured["authorization"] = request.headers["Authorization"]
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _Response({
                "data": [
                    {"index": 1, "embedding": [0.0, 3.0, 0.0]},
                    {"index": 0, "embedding": [2.0, 0.0, 0.0]},
                ]
            })

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            vectors = self._embedder().embed_documents(["甲", "乙"])

        self.assertEqual(captured["url"], "https://api.example/v1/embeddings")
        self.assertEqual(captured["timeout"], 5)
        self.assertEqual(captured["authorization"], "Bearer secret-for-test")
        self.assertEqual(captured["body"], {
            "model": "embedding-v1", "input": ["甲", "乙"], "dimensions": 3, "encoding_format": "float"
        })
        self.assertEqual(vectors, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def test_persistent_cache_reuses_vectors_without_api_or_source_text(self) -> None:
        with patch(
            "urllib.request.urlopen",
            return_value=_Response({"data": [{"index": 0, "embedding": [1, 0, 0]}]}),
        ) as first_request:
            first = self._embedder()
            self.assertEqual(first.embed_query("敏感医学原文"), [1.0, 0.0, 0.0])
            self.assertEqual(first_request.call_count, 1)

        with patch("urllib.request.urlopen") as second_request:
            second = self._embedder()
            self.assertEqual(second.embed_query("敏感医学原文"), [1.0, 0.0, 0.0])
            second_request.assert_not_called()
            self.assertEqual(second.cache_hits, 1)
        self.assertNotIn("敏感医学原文".encode("utf-8"), self.cache.read_bytes())
        self.assertNotIn(b"secret-for-test", self.cache.read_bytes())

    def test_batches_requests_and_rejects_wrong_vector_dimension(self) -> None:
        def response_for(request, timeout):
            inputs = json.loads(request.data.decode("utf-8"))["input"]
            return _Response({
                "data": [
                    {"index": index, "embedding": [1.0, 0.0, 0.0]}
                    for index, _ in enumerate(inputs)
                ]
            })

        with patch("urllib.request.urlopen", side_effect=response_for) as request:
            embedder = self._embedder()
            self.assertEqual(len(embedder.embed_documents(["a", "b", "c"])), 3)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(embedder.api_calls, 2)

        bad = self.root / "bad.sqlite3"
        from rag.api_embeddings import OpenAICompatibleEmbedder
        embedder = OpenAICompatibleEmbedder(
            base_url="https://api.example/v1",
            model="embedding-v1",
            api_key_env="TEST_EMBEDDING_KEY",
            dimensions=3,
            batch_size=2,
            timeout_seconds=5,
            max_retries=0,
            cache_path=bad,
        )
        with patch(
            "urllib.request.urlopen",
            return_value=_Response({"data": [{"index": 0, "embedding": [1, 0]}]}),
        ), self.assertRaisesRegex(RuntimeError, "dimension"):
            embedder.embed_query("wrong")


if __name__ == "__main__":
    unittest.main()
