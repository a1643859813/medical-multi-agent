import unittest


class AblationMetricTests(unittest.TestCase):
    def test_summary_computes_rates_latency_and_calls(self):
        from evaluation.ablation.metrics import summarize_configuration

        summary = summarize_configuration([
            {"status": "completed", "category": "evidence", "latency_seconds": 1.0, "model_calls": 1, "citation_present": True},
            {"status": "failed", "category": "evidence", "latency_seconds": 3.0, "model_calls": 2, "citation_present": False},
        ])
        self.assertEqual(summary["case_count"], 2)
        self.assertEqual(summary["completion_rate"], 0.5)
        self.assertEqual(summary["mean_latency_seconds"], 2.0)
        self.assertEqual(summary["mean_model_calls"], 1.5)
        self.assertEqual(summary["citation_rate"], 0.5)

    def test_factor_effects_compare_only_matched_pairs(self):
        from evaluation.ablation.metrics import compute_factor_effects

        summaries = {
            "base__rag_off__single": {"completion_rate": 0.5},
            "lora__rag_off__single": {"completion_rate": 0.75},
        }
        effects = compute_factor_effects(summaries)
        self.assertEqual(effects["model"][0]["delta"]["completion_rate"], 0.25)


if __name__ == "__main__":
    unittest.main()
