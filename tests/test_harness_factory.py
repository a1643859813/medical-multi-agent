"""Tests for the HarnessFactory assembly (Stage E)."""

from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from agent.harness import HarnessFactory
from agent.harness.factory import (
    HarnessFactory as DirectFactory,
    _build_legacy_medical_qa_skill,
    _build_tool_registry,
)
from agent.harness.loader import load_harness_config
from agent.model_client import ModelClient, ModelReply
from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill
from agent.skills.medical_qa import MedicalQASkill
from agent.supervisor.contracts import ExecutionMode, SupervisorBudget
from agent.tooling.contracts import ToolLoopLimits


class _StubModelClient(ModelClient):
    def __init__(self, content: str = "ok") -> None:
        self.content = content

    def chat(self, messages, tools=None):
        return ModelReply(content=self.content)


class HarnessFactoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model_client = _StubModelClient()
        self.factory = HarnessFactory(model_client=self.model_client)

    def test_01_factory_creates_skill_registry(self) -> None:
        cfg, _, _ = load_harness_config(self._write_valid_yaml())
        runtime = self.factory.build(cfg)
        self.assertIsNotNone(runtime.skill_registry)
        self.assertIn("medical_qa", runtime.skill_registry.registered_routes())
        self.assertIn("risk_triage", runtime.skill_registry.registered_routes())

    def test_02_factory_creates_tool_registry(self) -> None:
        cfg, _, _ = load_harness_config(self._write_valid_yaml())
        runtime = self.factory.build(cfg)
        self.assertIsNotNone(runtime.tool_registry)
        # The YAML only whitelists ``retrieve_general_evidence`` and
        # ``lookup_icd10_candidates``.
        self.assertIn("retrieve_general_evidence", runtime.tool_registry.tool_names())
        self.assertIn("lookup_icd10_candidates", runtime.tool_registry.tool_names())

    def test_03_factory_serial_supervisor(self) -> None:
        cfg, _, _ = load_harness_config(self._write_valid_yaml(execution_mode="serial"))
        runtime = self.factory.build(cfg)
        self.assertEqual(runtime.execution_mode, "serial")
        self.assertEqual(runtime.supervisor.execution_mode, ExecutionMode.SERIAL)
        self.assertIsNotNone(runtime.supervisor)

    def test_04_factory_parallel_supervisor(self) -> None:
        cfg, _, _ = load_harness_config(self._write_valid_yaml(execution_mode="parallel"))
        runtime = self.factory.build(cfg)
        self.assertEqual(runtime.execution_mode, "parallel")
        self.assertEqual(runtime.supervisor.execution_mode, ExecutionMode.PARALLEL)
        self.assertIsNotNone(runtime.supervisor)

    def test_05_factory_legacy_qa_skill_is_single_round(self) -> None:
        cfg, _, _ = load_harness_config(self._write_valid_yaml())
        runtime = self.factory.build(cfg)
        self.assertIsInstance(runtime.legacy_medical_qa_skill, MedicalQASkill)
        # The legacy skill must NEVER be the two-round ReAct path.
        self.assertNotIsInstance(runtime.legacy_medical_qa_skill, ToolAssistedMedicalQASkill)

    def test_06_factory_supervisor_budget_mapping(self) -> None:
        cfg, _, _ = load_harness_config(self._write_valid_yaml())
        runtime = self.factory.build(cfg)
        self.assertIsInstance(runtime.supervisor_budget, SupervisorBudget)
        self.assertEqual(runtime.supervisor_budget.max_agents, 3)
        self.assertEqual(runtime.supervisor_budget.max_model_calls, 5)
        self.assertEqual(runtime.supervisor_budget.total_deadline_seconds, 30.0)

    def test_07_factory_tool_loop_limits_mapping(self) -> None:
        cfg, _, _ = load_harness_config(self._write_valid_yaml())
        runtime = self.factory.build(cfg)
        self.assertIsInstance(runtime.tool_loop_limits, ToolLoopLimits)
        self.assertEqual(runtime.tool_loop_limits.max_tool_calls, 2)
        self.assertEqual(runtime.tool_loop_limits.per_tool_timeout_seconds, 5.0)
        self.assertEqual(runtime.tool_loop_limits.total_timeout_seconds, 12.0)

    def test_08_factory_disabled_supervisor_yields_none(self) -> None:
        cfg, _, _ = load_harness_config(
            self._write_valid_yaml(supervisor_enabled=False),
        )
        runtime = self.factory.build(cfg)
        self.assertIsNone(runtime.supervisor)
        self.assertEqual(runtime.execution_mode, "serial")
        # The SkillRegistry is still assembled.
        self.assertIsNotNone(runtime.skill_registry)

    def test_09_config_source_propagates(self) -> None:
        cfg, src, _ = load_harness_config(self._write_valid_yaml())
        runtime = self.factory.build(cfg)
        self.assertEqual(runtime.config_source, src)

    def test_10_legacy_qa_built_fresh_per_factory(self) -> None:
        cfg, _, _ = load_harness_config(self._write_valid_yaml())
        runtime = self.factory.build(cfg)
        # The legacy skill is a fresh object, not a cached module-level
        # singleton, so a future factory call could build a different
        # one with a different model client.
        self.assertIsNotNone(runtime.legacy_medical_qa_skill)
        self.assertIs(runtime.legacy_medical_qa_skill.model_client, self.model_client)

    def _write_valid_yaml(
        self,
        execution_mode: str = "serial",
        supervisor_enabled: bool = True,
    ) -> Path:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        self.addCleanup(tmp.cleanup)
        config_dir = root / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "agent_harness.yaml").write_text(
            textwrap.dedent(f"""
                schema_version: 1
                supervisor:
                  enabled: {str(supervisor_enabled).lower()}
                  execution_mode: {execution_mode}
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
                  max_calls: 2
                  timeout_seconds: 5
                react:
                  enabled_routes: [medical_qa]
                  max_tool_calls: 2
                  total_timeout_seconds: 12
                  allow_in_multi_agent: false
                output:
                  citation_required_for_evidence_claim: true
                  evidence_insufficient_notice: "n"
                  partial_failure_notice: "n"
                  max_answer_chars: 4000
            """),
            encoding="utf-8",
        )
        return root


class HarnessBuilderTests(unittest.TestCase):
    """Unit tests for the private factory helpers."""

    def test_legacy_qa_skill_is_medical_qa_skill(self) -> None:
        client = _StubModelClient()
        skill = _build_legacy_medical_qa_skill(client, retriever=None)
        self.assertIsInstance(skill, MedicalQASkill)
        self.assertIs(skill.model_client, client)

    def test_build_tool_registry_with_empty_react_routes(self) -> None:
        from agent.harness.contracts import (
            HarnessConfig, ReactHarnessConfig, SupervisorHarnessConfig,
            ToolHarnessConfig, OutputHarnessConfig,
        )
        from dataclasses import asdict
        cfg = HarnessConfig(
            schema_version=1,
            supervisor=SupervisorHarnessConfig(
                enabled=True, execution_mode="serial", max_agents=3,
                max_model_calls=5, total_deadline_seconds=30.0,
            ),
            agents={},
            tools=ToolHarnessConfig(enabled=True, max_calls=2, timeout_seconds=5.0),
            react=ReactHarnessConfig(
                enabled_routes=(), max_tool_calls=2,
                total_timeout_seconds=12.0, allow_in_multi_agent=False,
            ),
            output=OutputHarnessConfig(
                citation_required_for_evidence_claim=True,
                evidence_insufficient_notice="n",
                partial_failure_notice="n",
                max_answer_chars=4000,
            ),
        )
        client = _StubModelClient()
        registry = _build_tool_registry(
            cfg.react, cfg.tools, cfg,
            retriever=None, icd10_index=None,
        )
        self.assertEqual(list(registry.tool_names()), [])
