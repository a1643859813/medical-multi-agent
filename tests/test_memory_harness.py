import unittest
from dataclasses import replace
from agent.harness.defaults import DEFAULT_HARNESS_CONFIG
from agent.harness.factory import HarnessFactory
from agent.harness.validator import validate_harness_config, HarnessValidationError
from dataclasses import asdict
from agent.model_client import ModelClient, ModelReply
class C(ModelClient):
 def chat(self,messages,tools=None): return ModelReply(content="ok")
class T(unittest.TestCase):
 def test_default_disabled_and_enabled_runtime(self):
  self.assertIsNone(HarnessFactory(C()).build(DEFAULT_HARNESS_CONFIG).memory_service); cfg=replace(DEFAULT_HARNESS_CONFIG,memory=replace(DEFAULT_HARNESS_CONFIG.memory,enabled=True)); self.assertIsNotNone(HarnessFactory(C()).build(cfg).memory_service)
 def test_opt_in_is_immutable(self):
  payload=asdict(DEFAULT_HARNESS_CONFIG); payload["memory"]["write_requires_explicit_opt_in"]=False
  with self.assertRaises(HarnessValidationError): validate_harness_config(payload)
