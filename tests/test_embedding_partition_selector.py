from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from rag.schemas import SourceDocument
from rag.semantic_chunker import (
    OpenAICompatibleEmbeddingPartitionSelector,
    PartitionCandidate,
    SemanticAPIChunker,
    SemanticChunkingConfig,
    SemanticUnit,
)


def embedding_config(**overrides) -> SemanticChunkingConfig:
    values = {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "text-embedding-v4",
        "selector_type": "embedding",
        "embedding_dimensions": 1024,
        "embedding_batch_size": 10,
        "embedding_length_weight": 0.15,
        "max_retries": 0,
    }
    values.update(overrides)
    return SemanticChunkingConfig(**values)


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class EmbeddingPartitionSelectorTests(unittest.TestCase):
    def test_embedding_selector_uses_embeddings_endpoint_and_payload(self) -> None:
        selector = OpenAICompatibleEmbeddingPartitionSelector(embedding_config())
        response = {
            "data": [
                {"index": 0, "embedding": [1.0] + [0.0] * 1023},
                {"index": 1, "embedding": [0.0, 1.0] + [0.0] * 1022},
            ]
        }
        with patch.dict(os.environ, {"SEMANTIC_CHUNK_API_KEY": "test-secret"}), patch(
            "urllib.request.urlopen", return_value=FakeResponse(response)
        ) as urlopen:
            vectors = selector._request_batch(["alpha", "beta"])

        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(selector.endpoint, "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings")
        self.assertEqual(body["model"], "text-embedding-v4")
        self.assertEqual(body["input"], ["alpha", "beta"])
        self.assertEqual(body["dimensions"], 1024)
        self.assertNotIn("messages", body)
        self.assertNotIn("temperature", body)
        self.assertEqual(len(vectors), 2)
        self.assertNotIn("test-secret", json.dumps(vectors))

    def test_embedding_selector_prefers_low_similarity_boundary(self) -> None:
        selector = OpenAICompatibleEmbeddingPartitionSelector(embedding_config())
        units = [
            SemanticUnit(0, 0, 300, "a" * 300),
            SemanticUnit(1, 300, 600, "b" * 300),
            SemanticUnit(2, 600, 900, "c" * 300),
            SemanticUnit(3, 900, 1200, "d" * 300),
        ]
        candidates = [
            PartitionCandidate(1, ((0, 2), (2, 4)), (600, 600)),
            PartitionCandidate(2, ((0, 1), (1, 4)), (300, 900)),
        ]
        vectors = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        selector._embed_units = lambda _units: vectors
        document = SourceDocument("doc", "test", "a" * 1200)

        self.assertEqual(selector.select(document, units, candidates), 1)

    def test_embedding_requests_are_batched(self) -> None:
        selector = OpenAICompatibleEmbeddingPartitionSelector(
            embedding_config(embedding_batch_size=2)
        )
        calls: list[list[str]] = []

        def fake_request(texts: list[str]) -> list[list[float]]:
            calls.append(texts)
            return [[1.0, float(index + 1)] for index in range(len(texts))]

        selector._request_batch = fake_request
        units = [SemanticUnit(i, i, i + 1, str(i)) for i in range(5)]
        vectors = selector._embed_units(units)

        self.assertEqual([len(item) for item in calls], [2, 2, 1])
        self.assertEqual(len(vectors), 5)
        self.assertEqual(selector.total_api_calls, 3)

    def test_chunker_constructs_embedding_selector_from_config(self) -> None:
        chunker = SemanticAPIChunker(embedding_config())
        self.assertIsInstance(chunker.selector, OpenAICompatibleEmbeddingPartitionSelector)

    def test_embedding_config_rejects_invalid_dimensions_and_batch_size(self) -> None:
        with self.assertRaises(ValueError):
            embedding_config(embedding_dimensions=0)
        with self.assertRaises(ValueError):
            embedding_config(embedding_batch_size=11)


if __name__ == "__main__":
    unittest.main()
