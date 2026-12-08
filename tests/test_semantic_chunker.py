from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.schemas import SourceDocument
from rag.semantic_chunker import (
    OpenAICompatiblePartitionSelector,
    SemanticAPIChunker,
    SemanticChunkingConfig,
    SemanticChunkingError,
)


class FakeSelector:
    model_name = "fake-selector"

    def __init__(self, option_id: int = 1, error: BaseException | None = None) -> None:
        self.option_id = option_id
        self.error = error
        self.calls = []

    def select(self, document, units, candidates):
        self.calls.append((document, units, candidates))
        if self.error:
            raise self.error
        return self.option_id


def config(**overrides):
    values = {
        "base_url": "https://api.example/v1",
        "model": "test-model",
        "min_chunk_chars": 100,
        "target_chunk_chars": 350,
        "max_chunk_chars": 500,
        "coarse_block_chars": 1200,
        "baseline_max_chars": 200,
        "baseline_overlap_chars": 20,
        "baseline_min_chunk_chars": 40,
    }
    values.update(overrides)
    return SemanticChunkingConfig(**values)


def sample_document() -> SourceDocument:
    paragraphs = [
        f"第{i}部分说明一种医学概念及其适用边界。这里保留原始表述，不添加诊断或治疗建议。"
        f"本段继续解释注意事项和证据限制，内容编号为{i}。"
        for i in range(1, 13)
    ]
    return SourceDocument(
        "doc-semantic", "语义切片测试", "\n\n".join(paragraphs),
        source_type="synthetic_test", publisher="project_test",
        source_url="https://official.example/document",
    )


class SemanticChunkerTests(unittest.TestCase):
    def test_config_example_loads_and_contains_no_secret(self):
        root = Path(__file__).parents[1]
        item = SemanticChunkingConfig.from_json(root / "config/semantic_chunking.example.json")
        self.assertEqual(item.api_key_env, "SEMANTIC_CHUNK_API_KEY")
        raw = json.loads((root / "config/semantic_chunking.example.json").read_text(encoding="utf-8"))
        self.assertNotIn("api_key", raw)

    def test_unknown_config_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text(json.dumps({"base_url": "https://x/v1", "model": "m", "api_key": "secret"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                SemanticChunkingConfig.from_json(path)

    def test_invalid_size_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            config(min_chunk_chars=600, target_chunk_chars=200)

    def test_semantic_output_is_exact_source_slices(self):
        document = sample_document()
        selector = FakeSelector()
        chunker = SemanticAPIChunker(config(), selector)
        chunks = chunker.chunk(document)
        self.assertEqual(chunker.last_report["status"], "semantic")
        self.assertTrue(selector.calls)
        self.assertTrue(all(item.text == document.text[item.char_start:item.char_end] for item in chunks))
        self.assertTrue(all(item.metadata["chunking_method"] == chunker.name for item in chunks))
        self.assertTrue(all(item.metadata["source_url"] == document.source_url for item in chunks))

    def test_candidates_are_legal_and_cover_every_unit_once(self):
        chunker = SemanticAPIChunker(config(), FakeSelector())
        units = chunker._units(sample_document().text)
        for block in chunker._coarse_blocks(units):
            candidates = chunker._candidates(block)
            self.assertTrue(candidates)
            for candidate in candidates:
                covered = [index for start, end in candidate.groups for index in range(start, end)]
                self.assertEqual(covered, list(range(len(block))))
                self.assertTrue(all(chunker.config.min_chunk_chars <= n <= chunker.config.max_chunk_chars for n in candidate.char_counts))

    def test_semantic_ids_do_not_reuse_baseline_ids(self):
        document = sample_document()
        chunker = SemanticAPIChunker(config(), FakeSelector())
        semantic = chunker.chunk(document)
        baseline = chunker.baseline.chunk(document)
        self.assertFalse({item.chunk_id for item in semantic} & {item.chunk_id for item in baseline})
        self.assertTrue(all(item.metadata["source_chunk_ids"] for item in semantic))

    def test_selector_failure_falls_back_per_block(self):
        document = sample_document()
        selector = FakeSelector(error=SemanticChunkingError("bad JSON"))
        chunker = SemanticAPIChunker(config(), selector)
        chunks = chunker.chunk(document)
        self.assertEqual(chunker.last_report["status"], "block_fallback")
        self.assertGreater(chunker.last_report["fallback_block_count"], 0)
        self.assertTrue(all(
            item.metadata["chunking_method"] == "section_aware_block_fallback"
            for item in chunks
        ))

    def test_failure_can_be_made_fatal(self):
        chunker = SemanticAPIChunker(
            config(fallback_to_baseline=False),
            FakeSelector(error=SemanticChunkingError("bad JSON")),
        )
        with self.assertRaises(SemanticChunkingError):
            chunker.chunk(sample_document())

    def test_out_of_range_selection_falls_back(self):
        chunker = SemanticAPIChunker(config(), FakeSelector(option_id=999))
        chunks = chunker.chunk(sample_document())
        self.assertEqual(chunker.last_report["status"], "block_fallback")
        self.assertGreater(chunker.last_report["fallback_block_count"], 0)
        self.assertTrue(chunks)

    def test_strict_option_parser_rejects_prose_and_extra_fields(self):
        parse = OpenAICompatiblePartitionSelector._parse_option_id
        with self.assertRaises(SemanticChunkingError):
            parse({"choices": [{"message": {"content": "方案1"}}]})
        with self.assertRaises(SemanticChunkingError):
            parse({"choices": [{"message": {"content": '{"option_id":1,"reason":"x"}'}}]})
        self.assertEqual(parse({"choices": [{"message": {"content": '{"option_id":1}'}}]}), 1)

    def test_missing_key_fails_before_network(self):
        selector = OpenAICompatiblePartitionSelector(config(max_retries=0))
        chunker = SemanticAPIChunker(config(max_retries=0, fallback_to_baseline=False), selector)
        with patch.dict(os.environ, {}, clear=True), patch("urllib.request.urlopen") as urlopen:
            with self.assertRaises(SemanticChunkingError):
                chunker.chunk(sample_document())
        urlopen.assert_not_called()

    def test_api_key_is_read_from_environment_only(self):
        selector = OpenAICompatiblePartitionSelector(config(max_retries=0))
        response = {"choices": [{"message": {"content": '{"option_id":1}'}}]}

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return json.dumps(response).encode("utf-8")

        with patch.dict(os.environ, {"SEMANTIC_CHUNK_API_KEY": "test-secret"}), patch(
            "urllib.request.urlopen", return_value=FakeResponse()
        ) as urlopen:
            result = SemanticAPIChunker(config(max_retries=0), selector).chunk(sample_document())
        request = urlopen.call_args.args[0]
        self.assertEqual(request.headers["Authorization"], "Bearer test-secret")
        self.assertNotIn("test-secret", json.dumps([item.to_dict() for item in result]))


if __name__ == "__main__":
    unittest.main()
