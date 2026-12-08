from __future__ import annotations

import importlib
import importlib.util
import unittest

from rag.schemas import DocumentChunk, SourceDocument


def make_chunk(
    document: SourceDocument,
    start: int,
    end: int,
    *,
    chunk_id: str = "chunk-test",
    section_path: list[str] | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=document.doc_id,
        text=document.text[start:end],
        title=document.title,
        section_path=section_path or [],
        chunk_index=0,
        char_start=start,
        char_end=end,
        metadata={},
    )


class ChunkQualityTests(unittest.TestCase):
    def _api(self):
        spec = importlib.util.find_spec("rag.chunk_quality")
        self.assertIsNotNone(spec, "rag.chunk_quality is missing")
        module = importlib.import_module("rag.chunk_quality")
        return module.ChunkQualityConfig, module.ChunkQualityScorer

    def test_complete_natural_chunk_is_not_suspicious(self) -> None:
        config_type, scorer_type = self._api()
        body = (
            "高血压管理需要结合规范测量、生活方式和个体风险进行综合判断。"
            "健康教育材料只能用于一般知识说明，不能代替医生诊断。"
        ) * 3
        document = SourceDocument("doc-good", "完整段落", body)
        chunk = make_chunk(document, 0, len(body), section_path=["高血压管理"])

        result = scorer_type(config_type(
            short_chars=100,
            long_chars=600,
            suspicious_threshold=0.45,
        )).score(document, [chunk])[0]

        self.assertFalse(result.suspicious)
        self.assertEqual(result.issue_codes, ())
        self.assertEqual(result.score, 0.0)
        self.assertNotIn(body, repr(result))

    def test_short_incomplete_fragment_has_fixed_issue_codes(self) -> None:
        config_type, scorer_type = self._api()
        text = "本段只保留了一个没有结束的医学句子因为页面切分" + "后续完整内容用于证明前一块确实被截断。"
        document = SourceDocument("doc-fragment", "片段", text)
        cut = text.index("后续")
        chunk = make_chunk(document, 0, cut, section_path=["测试章节"])

        result = scorer_type(config_type(
            short_chars=80,
            long_chars=600,
            suspicious_threshold=0.45,
        )).score(document, [chunk])[0]

        self.assertTrue(result.suspicious)
        self.assertIn("TOO_SHORT", result.issue_codes)
        self.assertIn("INCOMPLETE_END", result.issue_codes)
        self.assertGreaterEqual(result.score, 0.45)
        self.assertNotIn(chunk.text, repr(result))

    def test_whitespace_gap_between_chunks_is_not_a_boundary_discontinuity(self) -> None:
        config_type, scorer_type = self._api()
        first = "第一段内容完整结束。"
        second = "第二段内容同样完整结束。"
        document = SourceDocument("doc-gap", "空白间隔", first + "\n\n" + second)
        chunks = [
            make_chunk(document, 0, len(first), chunk_id="first"),
            make_chunk(
                document,
                len(first) + 2,
                len(document.text),
                chunk_id="second",
            ),
        ]

        results = scorer_type(config_type(
            short_chars=5,
            long_chars=200,
            suspicious_threshold=0.45,
        )).score(document, chunks)

        self.assertNotIn("BOUNDARY_DISCONTINUITY", results[1].issue_codes)

    def test_non_whitespace_gap_is_a_boundary_discontinuity(self) -> None:
        config_type, scorer_type = self._api()
        first = "第一段内容完整结束。"
        omitted = "不应被静默跳过的正文。"
        second = "第二段内容同样完整结束。"
        document = SourceDocument("doc-gap", "正文缺口", first + omitted + second)
        chunks = [
            make_chunk(document, 0, len(first), chunk_id="first"),
            make_chunk(
                document,
                len(first) + len(omitted),
                len(document.text),
                chunk_id="second",
            ),
        ]

        results = scorer_type(config_type(
            short_chars=5,
            long_chars=200,
            suspicious_threshold=0.45,
        )).score(document, chunks)

        self.assertIn("BOUNDARY_DISCONTINUITY", results[1].issue_codes)
    def test_structural_heading_gap_is_not_a_boundary_discontinuity(self) -> None:
        config_type, scorer_type = self._api()
        first = "第一页内容完整结束。"
        heading = "\n\n# 第2页\n"
        second = "第二页内容同样完整结束。"
        document = SourceDocument("doc-pages", "分页结构", first + heading + second)
        chunks = [
            make_chunk(document, 0, len(first), chunk_id="first", section_path=["第1页"]),
            make_chunk(
                document,
                len(first) + len(heading),
                len(document.text),
                chunk_id="second",
                section_path=["第2页"],
            ),
        ]

        results = scorer_type(config_type(
            short_chars=5,
            long_chars=200,
            suspicious_threshold=0.45,
        )).score(document, chunks)

        self.assertNotIn("BOUNDARY_DISCONTINUITY", results[1].issue_codes)

if __name__ == "__main__":
    unittest.main()
