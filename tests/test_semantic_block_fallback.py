from __future__ import annotations

import unittest

from rag.schemas import SourceDocument
from rag.semantic_chunker import (
    SemanticAPIChunker,
    SemanticChunkingConfig,
    SemanticChunkingError,
)


class FailSecondBlockSelector:
    model_name = "fake-block-selector"

    def __init__(self) -> None:
        self.calls = 0

    def select(self, document, units, candidates):
        self.calls += 1
        if self.calls == 2:
            raise SemanticChunkingError("sensitive provider detail must not escape")
        return candidates[0].option_id


def long_document() -> SourceDocument:
    paragraphs = [
        f"第{i}部分说明医学资料中的一个独立概念及适用边界。"
        f"本段保留原始表述并解释证据限制，不添加诊断或处方，编号为{i}。"
        for i in range(1, 37)
    ]
    return SourceDocument(
        doc_id="doc-block-fallback",
        title="局部回退测试文档",
        text="\n\n".join(paragraphs),
        source_type="synthetic_test",
        publisher="project_test",
        source_url="https://official.example/block-fallback",
    )


def config(**overrides) -> SemanticChunkingConfig:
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


class BlockLocalFallbackTests(unittest.TestCase):
    def test_one_failed_block_preserves_other_semantic_blocks(self) -> None:
        document = long_document()
        selector = FailSecondBlockSelector()
        chunker = SemanticAPIChunker(config(), selector)

        chunks = chunker.chunk(document)

        methods = {item.metadata.get("chunking_method") for item in chunks}
        self.assertEqual(selector.calls, 2)
        self.assertEqual(chunker.last_report["status"], "semantic_with_block_fallback")
        self.assertEqual(chunker.last_report["fallback_block_count"], 1)
        self.assertIn("semantic_api_constrained", methods)
        self.assertIn("section_aware_block_fallback", methods)
        self.assertEqual([item.chunk_index for item in chunks], list(range(len(chunks))))
        self.assertEqual(len({item.chunk_id for item in chunks}), len(chunks))
        self.assertTrue(all(item.text == document.text[item.char_start:item.char_end] for item in chunks))
        self.assertNotIn("sensitive provider detail", str(chunker.last_report))


if __name__ == "__main__":
    unittest.main()
