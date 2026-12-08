import unittest
from collections import Counter
from pathlib import Path

from evaluation.chunking_benchmark import (
    load_benchmark_cases,
    load_chunk_set,
    normalize_evidence_text,
)


ROOT = Path(__file__).resolve().parents[1]


class ChunkingPilotDatasetTests(unittest.TestCase):
    def test_real_pilot_has_three_traceable_cases_for_each_of_ten_documents(self):
        cases = load_benchmark_cases(
            ROOT / "evaluation" / "datasets" / "chunking_pilot_cases.jsonl"
        )
        chunks = load_chunk_set(
            ROOT / "data" / "rag" / "chunks" / "hybrid" / "m1_pilot_10_v3"
        )

        self.assertEqual(len(cases), 30)
        self.assertEqual(set(Counter(case.expected_doc_id for case in cases).values()), {3})
        self.assertEqual(len({case.expected_doc_id for case in cases}), 10)
        self.assertEqual(len({case.query for case in cases}), 30)

        by_doc = {}
        for chunk in chunks:
            by_doc.setdefault(chunk.doc_id, []).append(normalize_evidence_text(chunk.text))
        for case in cases:
            terms = [normalize_evidence_text(term) for term in case.evidence_terms]
            self.assertTrue(
                any(all(term in text for term in terms) for text in by_doc[case.expected_doc_id]),
                f"untraceable evidence terms for {case.case_id}",
            )


if __name__ == "__main__":
    unittest.main()
