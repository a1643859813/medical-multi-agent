from __future__ import annotations

import importlib
import importlib.util
import unittest
from unittest.mock import patch

from rag.schemas import DocumentChunk, SourceDocument


class FixedBaseline:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks

    def chunk(self, document: SourceDocument) -> list[DocumentChunk]:
        return list(self.chunks)


def source_chunk(
    document: SourceDocument,
    index: int,
    start: int,
    end: int,
    section_path: list[str],
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"baseline-{index}",
        doc_id=document.doc_id,
        text=document.text[start:end],
        title=document.title,
        section_path=section_path,
        chunk_index=index,
        char_start=start,
        char_end=end,
        metadata={"source_type": document.source_type},
    )


class HybridChunkerRuntimeTests(unittest.TestCase):
    def _api(self):
        spec = importlib.util.find_spec("rag.hybrid_chunker")
        self.assertIsNotNone(spec, "rag.hybrid_chunker is missing")
        module = importlib.import_module("rag.hybrid_chunker")
        return module.HybridChunkingConfig, module.HybridChunker

    def test_short_tail_merges_only_with_adjacent_same_section(self) -> None:
        config_type, chunker_type = self._api()
        text = ("这是完整的医学资料句子。" * 55) + "短尾内容。"
        document = SourceDocument("doc-tail", "短尾合并", text)
        split = len(text) - len("短尾内容。")
        baseline = FixedBaseline([
            source_chunk(document, 0, 0, split, ["同一章节"]),
            source_chunk(document, 1, split, len(text), ["同一章节"]),
        ])

        chunks = chunker_type(
            config_type(min_chunk_chars=100, target_chunk_chars=500, max_chunk_chars=900),
            baseline_chunker=baseline,
        ).chunk(document)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, text)
        self.assertEqual((chunks[0].char_start, chunks[0].char_end), (0, len(text)))

    def test_short_chunk_is_not_merged_across_sections(self) -> None:
        config_type, chunker_type = self._api()
        first_heading = "# 第一章\n"
        first_body = "第一章完整内容。" * 45
        second_heading = "\n# 第二章\n"
        second_body = "第二章短内容。"
        text = first_heading + first_body + second_heading + second_body
        document = SourceDocument("doc-sections", "章节隔离", text)
        first_start = len(first_heading)
        first_end = first_start + len(first_body)
        second_start = first_end + len(second_heading)
        baseline = FixedBaseline([
            source_chunk(document, 0, first_start, first_end, ["第一章"]),
            source_chunk(document, 1, second_start, len(text), ["第二章"]),
        ])

        chunks = chunker_type(
            config_type(min_chunk_chars=100, target_chunk_chars=500, max_chunk_chars=900),
            baseline_chunker=baseline,
        ).chunk(document)

        self.assertEqual(len(chunks), 2)
        self.assertNotEqual(
            chunks[0].metadata["parent_section_id"],
            chunks[1].metadata["parent_section_id"],
        )

    def test_outputs_are_stable_exact_source_children_without_network(self) -> None:
        config_type, chunker_type = self._api()
        document = SourceDocument(
            "doc-real",
            "规则切片",
            "# 第一章\n" + ("第一章介绍完整医学概念和证据边界。" * 80)
            + "\n# 第二章\n" + ("第二章说明健康教育不能代替诊断。" * 70),
            source_type="official_guideline",
            publisher="测试机构",
        )
        chunker = chunker_type(config_type(
            min_chunk_chars=100,
            target_chunk_chars=300,
            max_chunk_chars=500,
        ))

        with patch("urllib.request.urlopen") as urlopen:
            first = chunker.chunk(document)
            first_report = dict(chunker.last_report)
            second = chunker.chunk(document)

        urlopen.assert_not_called()
        self.assertEqual([item.chunk_id for item in first], [item.chunk_id for item in second])
        self.assertTrue(all(
            item.text == document.text[item.char_start:item.char_end]
            for item in first
        ))
        self.assertTrue(all(item.metadata["parent_section_id"] for item in first))
        self.assertTrue(all("parent_char_start" in item.metadata for item in first))
        self.assertTrue(all("parent_char_end" in item.metadata for item in first))
        self.assertEqual(first_report["api_calls"], 0)
        self.assertEqual(first_report["llm_repairs"], 0)
        self.assertNotIn(document.text, repr(first_report))


if __name__ == "__main__":
    unittest.main()
