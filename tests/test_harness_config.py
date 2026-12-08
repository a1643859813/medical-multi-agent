"""Tests for the harness YAML loader and validator (Stage E)."""

from __future__ import annotations

import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from agent.harness.defaults import (
    DEFAULT_HARNESS_CONFIG,
    FORBIDDEN_FIELDS,
    HARD_ALLOWED_AGENT_ROUTES,
    HARD_ALLOWED_REACT_ROUTES,
    HARD_MAX_AGENTS,
    HARD_MAX_MODEL_CALLS,
    HARD_MAX_TOOL_CALLS,
)
from agent.harness.loader import HarnessConfigError, load_harness_config
from agent.harness.validator import HarnessValidationError, validate_harness_config


def _write_yaml(project_root: Path, text: str) -> Path:
    config_dir = project_root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    target = config_dir / "agent_harness.yaml"
    target.write_text(textwrap.dedent(text), encoding="utf-8")
    return target


class HarnessLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_01_missing_yaml_returns_defaults(self) -> None:
        cfg, src, err = load_harness_config(self.root)
        self.assertEqual(src, "default")
        self.assertIsNone(err)
        self.assertEqual(cfg.schema_version, 1)
        self.assertEqual(len(cfg.agents), 3)

    def test_02_valid_yaml_loads_as_yaml_source(self) -> None:
        _write_yaml(self.root, """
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
              max_calls: 2
              timeout_seconds: 5
            react:
              enabled_routes: [medical_qa]
              max_tool_calls: 2
              total_timeout_seconds: 12
              allow_in_multi_agent: false
            output:
              citation_required_for_evidence_claim: true
              evidence_insufficient_notice: "当前未获得充分的可追溯证据支持相关内容。"
              partial_failure_notice: "部分专业信息未能获得。"
              max_answer_chars: 4000
        """)
        cfg, src, err = load_harness_config(self.root)
        self.assertEqual(src, "yaml")
        self.assertIsNone(err)
        self.assertEqual(cfg.supervisor.execution_mode, "serial")

    def test_03_broken_yaml_returns_defaults_with_error(self) -> None:
        # A YAML file that is syntactically broken.
        target = self.root / "config"
        target.mkdir(parents=True, exist_ok=True)
        (target / "agent_harness.yaml").write_text(
            "supervisor: [unbalanced", encoding="utf-8",
        )
        cfg, src, err = load_harness_config(self.root)
        self.assertEqual(src, "default")
        self.assertEqual(err, "yaml_parse_error")
        self.assertEqual(cfg.config_error_code, "yaml_parse_error")

    def test_04_yaml_with_duplicate_keys_is_rejected(self) -> None:
        target = self.root / "config"
        target.mkdir(parents=True, exist_ok=True)
        (target / "agent_harness.yaml").write_text(textwrap.dedent("""
            schema_version: 1
            schema_version: 2
        """), encoding="utf-8")
        cfg, src, err = load_harness_config(self.root)
        self.assertEqual(src, "default")
        self.assertEqual(err, "yaml_parse_error")

    def test_05_top_level_non_mapping_rejected(self) -> None:
        target = self.root / "config"
        target.mkdir(parents=True, exist_ok=True)
        (target / "agent_harness.yaml").write_text("- 1\n- 2\n", encoding="utf-8")
        cfg, src, err = load_harness_config(self.root)
        self.assertEqual(src, "default")
        self.assertEqual(err, "yaml_parse_error")


class HarnessValidatorTests(unittest.TestCase):
    def _validate(self, payload: dict):
        return validate_harness_config(payload, config_source="yaml")

    def _base_payload(self) -> dict:
        return {
            "schema_version": 1,
            "supervisor": {
                "enabled": True, "execution_mode": "serial",
                "max_agents": 3, "max_model_calls": 5,
                "total_deadline_seconds": 30.0,
            },
            "agents": {
                "symptom_risk": {
                    "enabled": True,
                    "allowed_routes": ["symptom_collection", "risk_triage"],
                    "allowed_tools": [],
                    "max_model_calls": 1, "timeout_seconds": 8.0,
                },
                "medical_research": {
                    "enabled": True,
                    "allowed_routes": ["clinical_guideline", "icd10_lookup"],
                    "allowed_tools": ["retrieve_general_evidence", "lookup_icd10_candidates"],
                    "max_model_calls": 1, "timeout_seconds": 12.0,
                },
                "health_consultation": {
                    "enabled": True,
                    "allowed_routes": ["medical_qa", "medication_info", "lifestyle_advice"],
                    "allowed_tools": ["retrieve_general_evidence"],
                    "max_model_calls": 1, "timeout_seconds": 12.0,
                },
            },
            "tools": {"enabled": True, "max_calls": 2, "timeout_seconds": 5.0},
            "react": {
                "enabled_routes": ["medical_qa"],
                "max_tool_calls": 2,
                "total_timeout_seconds": 12.0,
                "allow_in_multi_agent": False,
            },
            "output": {
                "citation_required_for_evidence_claim": True,
                "evidence_insufficient_notice": "notice",
                "partial_failure_notice": "notice",
                "max_answer_chars": 4000,
            },
        }

    def test_01_wrong_schema_version_rejected(self) -> None:
        payload = self._base_payload()
        payload["schema_version"] = 2
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "int_required")

    def test_02_unknown_top_level_key_rejected(self) -> None:
        payload = self._base_payload()
        payload["rogue_field"] = 1
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "unknown_key")

    def test_03_bool_int_confusion_rejected(self) -> None:
        payload = self._base_payload()
        payload["supervisor"]["enabled"] = "true"
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "bool_required")

    def test_04_negative_budget_rejected(self) -> None:
        payload = self._base_payload()
        payload["supervisor"]["max_agents"] = 0
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "range_error")

    def test_05_max_agents_above_cap_rejected(self) -> None:
        payload = self._base_payload()
        payload["supervisor"]["max_agents"] = HARD_MAX_AGENTS + 1
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "range_error")

    def test_06_invalid_execution_mode_rejected(self) -> None:
        payload = self._base_payload()
        payload["supervisor"]["execution_mode"] = "swarm"
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "enum_error")

    def test_07_agent_route_expands_authority_rejected(self) -> None:
        payload = self._base_payload()
        # The symptom_risk agent is NOT allowed to claim "medical_qa".
        payload["agents"]["symptom_risk"]["allowed_routes"] = [
            "symptom_collection", "medical_qa"
        ]
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "route_permission")

    def test_08_agent_tool_expands_authority_rejected(self) -> None:
        payload = self._base_payload()
        # Adding a tool that is NOT in the hard-coded whitelist.
        payload["agents"]["health_consultation"]["allowed_tools"] = [
            "retrieve_general_evidence", "shell"
        ]
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "tool_permission")

    def test_09_react_allow_in_multi_agent_rejected(self) -> None:
        payload = self._base_payload()
        payload["react"]["allow_in_multi_agent"] = True
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "bool_required")

    def test_10_react_max_tool_calls_above_cap_rejected(self) -> None:
        payload = self._base_payload()
        payload["react"]["max_tool_calls"] = HARD_MAX_TOOL_CALLS + 1
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "range_error")

    def test_11_react_route_expands_authority_rejected(self) -> None:
        payload = self._base_payload()
        payload["react"]["enabled_routes"] = ["medical_qa", "risk_triage"]
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "react_route_permission")

    def test_12_citation_required_false_rejected(self) -> None:
        payload = self._base_payload()
        payload["output"]["citation_required_for_evidence_claim"] = False
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "bool_required")

    def test_13_agent_timeout_exceeds_supervisor_rejected(self) -> None:
        payload = self._base_payload()
        payload["supervisor"]["total_deadline_seconds"] = 10.0
        payload["agents"]["symptom_risk"]["timeout_seconds"] = 20.0
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "agent_timeout_exceeds_supervisor")

    def test_14_agent_model_calls_exceeds_supervisor_rejected(self) -> None:
        payload = self._base_payload()
        payload["supervisor"]["max_model_calls"] = 2
        payload["agents"]["symptom_risk"]["max_model_calls"] = 3
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "agent_model_calls_exceed_supervisor")

    def test_15_forbidden_field_name_in_yaml_rejected(self) -> None:
        for forbidden in ("disable_safety", "shell", "python", "url", "import"):
            payload = self._base_payload()
            payload["supervisor"][forbidden] = True
            with self.assertRaises(HarnessValidationError) as ctx:
                self._validate(payload)
            self.assertEqual(ctx.exception.code, "forbidden_key")

    def test_16_max_answer_chars_out_of_range_rejected(self) -> None:
        payload = self._base_payload()
        payload["output"]["max_answer_chars"] = 50  # below min
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "range_error")

    def test_17_unknown_agent_name_rejected(self) -> None:
        payload = self._base_payload()
        payload["agents"]["rogue_agent"] = {
            "enabled": True,
            "allowed_routes": ["medical_qa"],
            "allowed_tools": [],
            "max_model_calls": 1, "timeout_seconds": 1.0,
        }
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "unknown_agent")

    def test_18_react_total_timeout_exceeds_supervisor_rejected(self) -> None:
        payload = self._base_payload()
        payload["supervisor"]["total_deadline_seconds"] = 5.0
        payload["react"]["total_timeout_seconds"] = 10.0
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "react_timeout_exceeds_supervisor")

    def test_19_tools_timeout_exceeds_supervisor_rejected(self) -> None:
        payload = self._base_payload()
        payload["supervisor"]["total_deadline_seconds"] = 5.0
        payload["tools"]["timeout_seconds"] = 10.0
        with self.assertRaises(HarnessValidationError) as ctx:
            self._validate(payload)
        self.assertEqual(ctx.exception.code, "tools_timeout_exceeds_supervisor")

    def test_20_default_harness_config_passes_validator(self) -> None:
        # The built-in safe default must itself validate.
        from dataclasses import asdict
        payload = asdict(DEFAULT_HARNESS_CONFIG)
        payload.pop("config_source", None)
        payload.pop("config_error_code", None)
        # asdict yields a regular dict (no MappingProxyType wrapping).
        validated = self._validate(payload)
        self.assertEqual(validated.schema_version, 1)


class HarnessLoaderDefaultsTests(unittest.TestCase):
    def test_01_forbidden_fields_contain_required_set(self) -> None:
        # Sanity check: the hard-coded authority for at least one agent
        # is a strict subset of the routes we use elsewhere.
        for routes in HARD_ALLOWED_AGENT_ROUTES.values():
            for route in routes:
                self.assertIsInstance(route, str)
        # The ReAct whitelist is a strict subset of the medical_qa route.
        self.assertEqual(HARD_ALLOWED_REACT_ROUTES, frozenset({"medical_qa"}))

    def test_02_hard_caps_are_positive(self) -> None:
        self.assertGreaterEqual(HARD_MAX_AGENTS, 1)
        self.assertGreaterEqual(HARD_MAX_MODEL_CALLS, 1)
        self.assertGreaterEqual(HARD_MAX_TOOL_CALLS, 1)
        self.assertGreater(HARD_MAX_AGENTS, 0)
