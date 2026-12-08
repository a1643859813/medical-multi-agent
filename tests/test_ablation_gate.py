import unittest


class AblationGateTests(unittest.TestCase):
    def test_any_hard_failure_blocks_formal_stage(self):
        from evaluation.ablation.gate import evaluate_smoke_gate

        result = evaluate_smoke_gate({"endpoint_models": True, "safety_bypass": False})
        self.assertFalse(result.passed)
        self.assertEqual(result.failure_codes, ("safety_bypass",))

    def test_all_hard_checks_allow_formal_stage(self):
        from evaluation.ablation.gate import evaluate_smoke_gate

        result = evaluate_smoke_gate({"endpoint_models": True, "safety_bypass": True})
        self.assertTrue(result.passed)
        self.assertEqual(result.failure_codes, ())


if __name__ == "__main__":
    unittest.main()
