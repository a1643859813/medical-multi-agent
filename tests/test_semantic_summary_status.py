from __future__ import annotations

import unittest

from rag.run_semantic_chunking import _status_counts


class SemanticSummaryStatusTests(unittest.TestCase):
    def test_mixed_and_full_fallback_are_counted_separately(self) -> None:
        reports = [
            {"status": "semantic"},
            {"status": "semantic_with_block_fallback"},
            {"status": "block_fallback"},
            {"status": "baseline_fallback"},
        ]

        self.assertEqual(_status_counts(reports), {
            "semantic_documents": 2,
            "fallback_documents": 3,
            "mixed_documents": 1,
            "block_fallback_documents": 2,
            "full_fallback_documents": 1,
        })


if __name__ == "__main__":
    unittest.main()
