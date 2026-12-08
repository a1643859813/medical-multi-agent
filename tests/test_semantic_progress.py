from __future__ import annotations

import io
import time
import unittest

from rag.schemas import SourceDocument
from rag.semantic_chunker import (
    SemanticAPIChunker,
    SemanticChunkingConfig,
    SemanticChunkingError,
)
import rag.run_semantic_chunking as semantic_cli


class SequencedSelector:
    model_name = "fake-progress-selector"

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call

    def select(self, document, units, candidates):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise SemanticChunkingError("provider details must remain private")
        return candidates[0].option_id


class SlowSelector:
    model_name = "fake-slow-selector"

    def select(self, document, units, candidates):
        time.sleep(0.08)
        return candidates[0].option_id


def config(**overrides) -> SemanticChunkingConfig:
    values = {
        "base_url": "https://api.example/v1",
        "model": "test-model",
        "timeout_seconds": 0.02,
        "max_retries": 0,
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


def document() -> SourceDocument:
    paragraphs = [
        f"第{i}部分说明医学概念、适用范围和证据边界。"
        f"本段保留原始资料，不生成诊断或处方，测试编号为{i}。"
        for i in range(1, 49)
    ]
    return SourceDocument(
        doc_id="doc-progress",
        title="血脂指南测试",
        text="\n\n".join(paragraphs),
        source_type="synthetic_test",
        publisher="project_test",
    )


class SemanticProgressTests(unittest.TestCase):
    def _chunker(self, selector, events):
        try:
            return SemanticAPIChunker(
                config(), selector, progress_callback=events.append
            )
        except TypeError as exc:
            self.fail(f"progress callback support is missing: {exc}")

    def test_each_completed_block_emits_cumulative_progress(self) -> None:
        events = []
        chunker = self._chunker(SequencedSelector(fail_on_call=2), events)

        chunker.chunk(document())

        completed = [item for item in events if item.event_type == "block_completed"]
        self.assertGreaterEqual(len(completed), 2)
        self.assertEqual(
            [item.current_block for item in completed],
            list(range(1, len(completed) + 1)),
        )
        self.assertTrue(all(item.total_blocks == len(completed) for item in completed))
        self.assertEqual(completed[-1].doc_name, "血脂指南测试")
        self.assertEqual(completed[-1].semantic_blocks, len(completed) - 1)
        self.assertEqual(completed[-1].fallback_blocks, 1)
        self.assertEqual(completed[-1].api_calls, len(completed))
        self.assertGreaterEqual(completed[-1].elapsed_seconds, 0.0)
        self.assertNotIn("provider details", repr(completed))

    def test_slow_block_warning_is_emitted_while_selector_is_running(self) -> None:
        events = []
        chunker = self._chunker(SlowSelector(), events)

        chunker.chunk(document())

        warnings = [item for item in events if item.event_type == "slow_block"]
        self.assertTrue(warnings)
        self.assertEqual(warnings[0].current_block, 1)
        self.assertGreaterEqual(warnings[0].elapsed_seconds, 0.02)

    def test_cli_progress_is_throttled_and_done_is_immediate(self) -> None:
        reporter_type = getattr(semantic_cli, "SemanticProgressReporter", None)
        if reporter_type is None:
            self.fail("SemanticProgressReporter is missing")
        event_type = getattr(semantic_cli, "SemanticProgress", None)
        if event_type is None:
            self.fail("SemanticProgress is not exposed by the CLI module")
        stream = io.StringIO()
        reporter = reporter_type(stream=stream, block_interval=20, seconds_interval=10.0)

        base = {
            "event_type": "block_completed",
            "doc_name": "血脂指南",
            "total_blocks": 100,
            "api_calls": 0,
            "semantic_blocks": 0,
            "fallback_blocks": 0,
        }
        reporter(event_type(current_block=1, elapsed_seconds=1.0, **base))
        reporter(event_type(current_block=20, elapsed_seconds=2.0, **base))
        reporter(event_type(current_block=21, elapsed_seconds=12.1, **base))
        reporter(event_type(
            current_block=22,
            elapsed_seconds=12.2,
            event_type="slow_block",
            doc_name="血脂指南",
            total_blocks=100,
            api_calls=21,
            semantic_blocks=20,
            fallback_blocks=0,
        ))
        reporter.done(
            doc_name="血脂指南",
            status="semantic_with_block_fallback",
            chunks=77,
            api_calls=22,
            elapsed_seconds=13.0,
        )

        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertIn("[progress] doc=血脂指南 block=20/100", lines[0])
        self.assertIn("[progress] doc=血脂指南 block=21/100", lines[1])
        self.assertIn("[warning] slow_block doc=血脂指南 block=22/100", lines[2])
        self.assertEqual(
            lines[3],
            "[done] doc=血脂指南 status=semantic_with_block_fallback "
            "chunks=77 api_calls=22 elapsed=13.0s",
        )


if __name__ == "__main__":
    unittest.main()
