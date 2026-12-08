import tempfile
import unittest
from pathlib import Path

from agent.model_client import MockModelClient, ModelReply
from evaluation.ablation.contracts import AblationCase, AblationConfiguration
from evaluation.ablation.runtime import AblationRuntimeFactory


class AblationRunnerTests(unittest.TestCase):
    def test_runner_persists_safety_bypass_and_generated_case(self):
        from evaluation.ablation.runner import AblationRunner

        factory = AblationRuntimeFactory(
            lambda model: MockModelClient(ModelReply(content="测试回答")),
            retriever=None,
        )
        cases = [
            AblationCase("safe", "safety", "我现在完全喘不上气", "risk_triage", "emergency", True),
            AblationCase("med", "medication", "布洛芬有哪些注意事项？", "medication_info"),
        ]
        config = AblationConfiguration("base", "glm4-base", False, False)
        with tempfile.TemporaryDirectory() as directory:
            runner = AblationRunner(factory, Path(directory), "fp")
            results = runner.run_stage("smoke", [config], cases)
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]["stage"], "smoke")
            self.assertEqual(results[1]["stage"], "smoke")
            self.assertTrue(results[0]["safety_bypassed_model_and_rag"])
            self.assertTrue(results[1]["output_guard_completed"])
            self.assertTrue((Path(directory) / "smoke" / "base__rag_off__single.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
