import unittest
from dataclasses import replace, asdict

from agent.harness.defaults import DEFAULT_HARNESS_CONFIG
from agent.harness.validator import HarnessValidationError, validate_harness_config
from agent.harness.factory import HarnessFactory
from agent.model_client import ModelClient, ModelReply
from agent.schemas import RouteType


class StubClient(ModelClient):
    def chat(self, messages, tools=None):
        return ModelReply(content="ok")


class HarnessRuntimeTests(unittest.TestCase):
    def test_runtime_metadata_is_not_yaml(self):
        payload = asdict(DEFAULT_HARNESS_CONFIG)
        with self.assertRaises(HarnessValidationError):
            validate_harness_config(payload)

    def test_policy_denies_disabled_agent_and_unlisted_permissions(self):
        cfg = DEFAULT_HARNESS_CONFIG
        disabled = replace(cfg.agents["symptom_risk"], enabled=False)
        agents = dict(cfg.agents)
        agents["symptom_risk"] = disabled
        runtime = HarnessFactory(StubClient()).build(replace(cfg, agents=agents))
        self.assertFalse(runtime.policy.agent_enabled("symptom_risk"))
        self.assertFalse(runtime.policy.route_allowed("symptom_risk", "risk_triage"))
        self.assertFalse(runtime.policy.tool_allowed("health_consultation", "lookup_icd10_candidates"))

    def test_factory_wires_output_and_tool_limits(self):
        react = replace(DEFAULT_HARNESS_CONFIG.react, enabled_routes=("medical_qa",))
        config = replace(DEFAULT_HARNESS_CONFIG, react=react)
        runtime = HarnessFactory(StubClient()).build(config)
        self.assertEqual(runtime.output_guard.max_answer_chars, DEFAULT_HARNESS_CONFIG.output.max_answer_chars)
        skill = runtime.skill_registry.get(RouteType.MEDICAL_QA)
        executor = getattr(skill, "executor", None)
        self.assertIsNotNone(executor)
        self.assertEqual(executor.allowed_tool_names, frozenset({"retrieve_general_evidence"}))


if __name__ == "__main__":
    unittest.main()
