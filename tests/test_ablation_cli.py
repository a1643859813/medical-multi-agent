import tempfile
import unittest
from pathlib import Path


class AblationCliTests(unittest.TestCase):
    def test_mock_smoke_only_writes_summary_markdown_and_csv(self):
        from evaluation.ablation.cli import main

        with tempfile.TemporaryDirectory() as directory:
            code = main([
                "run", "--mock", "--smoke-only", "--no-pdf",
                "--experiment-id", "mock_smoke", "--output-root", directory,
            ])
            root = Path(directory) / "mock_smoke"
            self.assertEqual(code, 0)
            self.assertTrue((root / "summary.json").is_file())
            self.assertTrue((root / "summary.csv").is_file())
            self.assertTrue((root / "report.md").is_file())
            self.assertEqual(len(list((root / "smoke").glob("*.jsonl"))), 8)


if __name__ == "__main__":
    unittest.main()
