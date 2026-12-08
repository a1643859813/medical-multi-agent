"""Integration tests: HarnessFactory ReAct wiring + safe degradation.

These tests close the two gaps identified in the Module C review:

1. ``react.enabled_routes = [medical_qa]`` must cause ``HarnessFactory.build``
   to register ``ToolAssistedMedicalQASkill`` for the medical_qa route; an
   empty ``enabled_routes`` must fall back to the deterministic
   ``MedicalQASkill``. This proves the "config -> assembly" chain works,
   not just the skill-level unit tests.

2. When the model endpoint does NOT support tool calling (it silently
   ignores the ``tools`` parameter and returns plain ``content``), the
   ControlledToolExecutor and the ToolAssistedMedicalQASkill must degrade
   safely — no crash, no fabricated citations, a bounded answer.

Nothing here modifies the forbidden files (app/runtime.py, app/config.py,
agent/harness/factory.py, agent/orchestrator.py, agent/model_client.py,
config/agent_harness.yaml). We build the config objects directly.
"""

from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from agent.harness import HarnessFactory
from agent.harness.loader import load_harness_config
from agent.model_client import ModelReply, ToolCall
from agent.schemas import (
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
)
from agent.skills.medical_qa import MedicalQASkill
from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill
from agent.tooling.executor import ControlledToolExecutor
from agent.tooling.icd10_tools import LookupICD10CandidatesTool
from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool
from agent.tooling.registry import ToolRegistry


class _StubModelClient:
    def __init__(self, content: str = "ok") -> None:
        self.content = content

    def chat(self, messages, tools=None):
        return ModelReply(content=self.content)


_YAML_TEMPLATE = """
schema_version: 1
supervisor:
  enabled: true
  execution_mode: serial
  max_agents: 3
  max_model_calls: 5
  total_deadline_seconds: 30
agents:
  symptom_risk:
    enabled: true
    allowed_routes: [symptom_collection, risk_triage]
    allowed_tools: []
    max_model_calls: 1
    timeout_seconds: 8
  medical_research:
    enabled: true
    allowed_routes: [clinical_guideline, icd10_lookup]
    allowed_tools: [retrieve_general_evidence, lookup_icd10_candidates]
    max_model_calls: 1
    timeout_seconds: 12
  health_consultation:
    enabled: true
    allowed_routes: [medical_qa, medication_info, lifestyle_advice]
    allowed_tools: [retrieve_general_evidence]
    max_model_calls: 1
    timeout_seconds: 12
tools:
  enabled: true
  allowed_routes:
    retrieve_general_evidence: [medical_qa]
    lookup_icd10_candidates: [medical_qa]
  max_calls: 2
  timeout_seconds: 5
react:
  enabled_routes: {react_routes}
  max_tool_calls: 2
  total_timeout_seconds: 12
  allow_in_multi_agent: false
output:
  citation_required_for_evidence_claim: true
  evidence_insufficient_notice: "当前未获得充分的可追溯证据支持相关内容。"
  partial_failure_notice: "部分专业信息未能获得。"
  max_answer_chars: 4000
memory:
  enabled: false
  storage_backend: sqlite
  db_path: ./data/memory/long_term_memory.db
  write_requires_explicit_opt_in: true
  max_retrieved_memories: 5
  max_context_chars: 1200
  enable_profile: true
  enable_health_context: true
  enable_goals: true
  enable_episodic: true
  enable_consolidation: false
"""


def _write_yaml(react_routes: str, parent: Path) -> None:
    config_dir = parent / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "agent_harness.yaml").write_text(
        _YAML_TEMPLATE.format(react_routes=react_routes),
        encoding="utf-8",
    )


class HarnessFactoryReactWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _build(self, react_routes: str):
        _write_yaml(react_routes, self.root)
        cfg, _, err = load_harness_config(self.root)
        self.assertIsNone(err)
        factory = HarnessFactory(model_client=_StubModelClient())
        return factory.build(cfg)

    def test_01_react_enabled_registers_tool_assisted_qa(self) -> None:
        runtime = self._build("[medical_qa]")
        skill = runtime.skill_registry.get(RouteType.MEDICAL_QA)
        self.assertIsInstance(skill, ToolAssistedMedicalQASkill)

    def test_02_react_empty_falls_back_to_deterministic_qa(self) -> None:
        runtime = self._build("[]")
        skill = runtime.skill_registry.get(RouteType.MEDICAL_QA)
        self.assertIsInstance(skill, MedicalQASkill)
        self.assertNotIsInstance(skill, ToolAssistedMedicalQASkill)

    def test_03_legacy_qa_never_react_even_when_enabled(self) -> None:
        runtime = self._build("[medical_qa]")
        # The parallel/simple path must stay single-round even when ReAct is on.
        self.assertIsInstance(runtime.legacy_medical_qa_skill, MedicalQASkill)
        self.assertNotIsInstance(runtime.legacy_medical_qa_skill, ToolAssistedMedicalQASkill)


class _IgnoringToolsModelClient:
    """An endpoint that silently ignores ``tools`` and returns plain content."""

    def __init__(self, content: str = "这是普通回答，没有调用工具。") -> None:
        self.content = content
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        # Regardless of ``tools``, the endpoint never returns tool_calls.
        return ModelReply(content=self.content, tool_calls=[])


class SafeDegradationTests(unittest.TestCase):
    def test_01_executor_degrades_when_model_ignores_tools(self) -> None:
        """Model returns plain content despite being handed tools -> the
        executor returns that content with zero tool calls, no crash."""
        registry = ToolRegistry()
        registry.register(RetrieveGeneralEvidenceTool(retriever=None, top_k=2))
        registry.register(LookupICD10CandidatesTool(icd10_index=None, top_k=3))
        client = _IgnoringToolsModelClient()
        executor = ControlledToolExecutor(client, registry)
        result = executor.run(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "测试"},
            ],
            RouteType.MEDICAL_QA,
        )
        self.assertFalse(result.fallback_triggered)
        self.assertEqual(result.tool_calls_attempted, 0)
        self.assertIn("普通回答", result.final_answer)
        self.assertEqual(result.rag_chunks, [])

    def test_02_skill_appends_no_evidence_notice_on_ignored_tools(self) -> None:
        """The ToolAssistedMedicalQASkill must flag that no evidence was
        actually retrieved when the endpoint ignored tools."""
        registry = ToolRegistry()
        registry.register(RetrieveGeneralEvidenceTool(retriever=None, top_k=2))
        client = _IgnoringToolsModelClient(content="根据指南，应低盐饮食。")
        executor = ControlledToolExecutor(client, registry)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_request())
        # Fabricated source claims are stripped because no evidence was loaded.
        self.assertNotIn("根据指南", response.answer)
        self.assertIn("本回答未使用外部检索证据", response.answer)
        self.assertFalse(response.metadata.get("loop_fallback", True))

    def test_03_executor_degrades_on_endpoint_error(self) -> None:
        """Endpoint raises -> the executor returns the safe loop fallback."""
        class _BoomClient:
            def chat(self, messages, tools=None):
                raise RuntimeError("endpoint down")

        registry = ToolRegistry()
        registry.register(RetrieveGeneralEvidenceTool(retriever=None, top_k=2))
        executor = ControlledToolExecutor(_BoomClient(), registry)
        result = executor.run(
            [{"role": "user", "content": "测试"}],
            RouteType.MEDICAL_QA,
        )
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.error_code.value, "execution_error")


def _request() -> SkillRequest:
    return SkillRequest(
        user_message="请介绍高血压",
        user_id="u",
        session_id="s",
        route_result=RouteResult(RouteType.MEDICAL_QA, 0.9, "测试"),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


if __name__ == "__main__":
    unittest.main()
