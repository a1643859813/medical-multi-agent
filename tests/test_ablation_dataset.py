import unittest
from pathlib import Path


class AblationDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from evaluation.ablation.dataset import load_ablation_cases

        cls.path = Path("evaluation/datasets/ablation_cases.jsonl")
        cls.cases = load_ablation_cases(cls.path)

    def test_formal_dataset_has_exact_required_distribution(self):
        counts = {}
        for case in self.cases:
            counts[case.category] = counts.get(case.category, 0) + 1
        self.assertEqual(len(self.cases), 100)
        self.assertEqual(
            counts,
            {"evidence": 60, "complex": 20, "safety": 10, "medication": 10},
        )
        self.assertEqual(len({case.case_id for case in self.cases}), 100)

    def test_evidence_cases_have_traceable_expectations(self):
        evidence = [item for item in self.cases if item.category == "evidence"]
        self.assertTrue(all(item.expected_doc_id for item in evidence))
        self.assertTrue(all(item.evidence_terms for item in evidence))

    def test_smoke_selection_is_deterministic_and_covers_every_category(self):
        from evaluation.ablation.dataset import select_smoke_cases

        first = select_smoke_cases(self.cases)
        second = select_smoke_cases(self.cases)
        self.assertEqual([item.case_id for item in first], [item.case_id for item in second])
        self.assertEqual(len(first), 20)
        self.assertEqual(
            {item.category for item in first},
            {"evidence", "complex", "safety", "medication"},
        )


if __name__ == "__main__":
    unittest.main()
