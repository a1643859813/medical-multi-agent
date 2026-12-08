import importlib.util
import tempfile
import unittest
from pathlib import Path


class AblationReportTests(unittest.TestCase):
    def setUp(self):
        self.summary = {
            "experiment_id": "test",
            "status": "PASSED",
            "smoke_gate": {"passed": True, "failure_codes": []},
            "configurations": {
                f"cfg_{index}": {"case_count": 20, "completion_rate": 1.0, "mean_latency_seconds": 0.2, "mean_model_calls": 1.0}
                for index in range(8)
            },
            "factor_effects": {"model": [], "rag": [], "multi_agent": []},
            "limitations": ["自动指标不代表临床正确率。"],
        }

    def test_markdown_and_csv_contain_all_configurations(self):
        from evaluation.ablation.report import write_markdown_report, write_summary_csv

        with tempfile.TemporaryDirectory() as directory:
            markdown = Path(directory) / "report.md"
            csv_path = Path(directory) / "summary.csv"
            write_markdown_report(self.summary, markdown)
            write_summary_csv(self.summary, csv_path)
            self.assertIn("消融实验", markdown.read_text(encoding="utf-8"))
            self.assertEqual(len(csv_path.read_text(encoding="utf-8-sig").splitlines()), 9)

    @unittest.skipUnless(importlib.util.find_spec("reportlab") and importlib.util.find_spec("pypdf"), "PDF dependencies unavailable")
    def test_pdf_can_be_reopened_and_contains_pages(self):
        from evaluation.ablation.report import detect_chinese_font, validate_pdf, write_pdf_report

        font = detect_chinese_font()
        if font is None:
            self.skipTest("Chinese font unavailable")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.pdf"
            write_pdf_report(self.summary, path, font)
            info = validate_pdf(path)
            self.assertGreaterEqual(info["page_count"], 1)


if __name__ == "__main__":
    unittest.main()
