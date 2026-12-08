"""Tests for the ToolRegistry whitelist and OpenAI schema validation."""

from __future__ import annotations

import unittest
from typing import Any

from agent.tooling.contracts import (
    MedicalTool,
    ToolExecutionContext,
    ToolResult,
    ToolResultStatus,
    ToolErrorCode,
)
from agent.tooling.registry import ToolRegistry
from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool
from agent.tooling.icd10_tools import LookupICD10CandidatesTool
from agent.schemas import RouteType


class _EchoTool:
    """Minimal conformant tool used to exercise the registry."""

    def __init__(self, name: str, allowed_routes=frozenset({"medical_qa"})) -> None:
        self.name = name
        self.allowed_routes = allowed_routes

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": "Echo tool",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"query": {"type": "string", "minLength": 1}},
                    "required": ["query"],
                },
            },
        }

    def run(self, context: ToolExecutionContext, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status=ToolResultStatus.SUCCESS,
            data={"value": arguments.get("query", "")},
            error_code=ToolErrorCode.OK,
        )


class _BogusSchemaTool:
    """Tool that exposes a schema violating the policy."""

    name = "bogus"

    @property
    def allowed_routes(self):
        return frozenset({"medical_qa"})

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "bogus",
                "description": "Bad",
                "parameters": {
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {
                        "url": {"type": "string"},
                        "top_k": {"type": "integer"},
                    },
                    "required": [],
                },
            },
        }

    def run(self, context: ToolExecutionContext, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status=ToolResultStatus.SUCCESS,
            data={},
            error_code=ToolErrorCode.OK,
        )


class ToolRegistryTests(unittest.TestCase):
    def test_01_register_and_get(self) -> None:
        registry = ToolRegistry()
        registry.register(_EchoTool("a"))
        self.assertIsNotNone(registry.get("a"))
        self.assertTrue(registry.has("a"))

    def test_02_duplicate_registration_rejected(self) -> None:
        registry = ToolRegistry()
        registry.register(_EchoTool("dup"))
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(_EchoTool("dup"))

    def test_03_get_unknown_returns_none(self) -> None:
        registry = ToolRegistry()
        self.assertIsNone(registry.get("missing"))

    def test_04_has_returns_bool_for_unknown(self) -> None:
        registry = ToolRegistry()
        self.assertFalse(registry.has("missing"))

    def test_05_whitelist_filters_by_route(self) -> None:
        registry = ToolRegistry()
        registry.register(_EchoTool("qa_only", frozenset({"medical_qa"})))
        registry.register(_EchoTool("triage_only", frozenset({"risk_triage"})))
        qa = registry.whitelist_for_route(RouteType.MEDICAL_QA)
        self.assertEqual([tool.name for tool in qa], ["qa_only"])
        triage = registry.whitelist_for_route(RouteType.RISK_TRIAGE)
        self.assertEqual([tool.name for tool in triage], ["triage_only"])
        self.assertEqual(registry.whitelist_for_route(RouteType.SYMPTOM_COLLECTION), [])

    def test_06_openai_schemas_for_route(self) -> None:
        registry = ToolRegistry()
        registry.register(_EchoTool("a"))
        schemas = registry.openai_schemas_for_route(RouteType.MEDICAL_QA)
        self.assertEqual(len(schemas), 1)
        self.assertEqual(schemas[0]["type"], "function")
        self.assertEqual(schemas[0]["function"]["name"], "a")

    def test_07_schema_additional_properties_must_be_false(self) -> None:
        registry = ToolRegistry()
        with self.assertRaisesRegex(ValueError, "additionalProperties"):
            registry.register(_BogusSchemaTool())

    def test_08_forbidden_property_names_rejected(self) -> None:
        class UrlTool:
            name = "url_tool"
            allowed_routes = frozenset({"medical_qa"})

            def openai_schema(self) -> dict[str, Any]:
                return {
                    "type": "function",
                    "function": {
                        "name": "url_tool",
                        "description": "url",
                        "parameters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"url": {"type": "string"}},
                            "required": ["url"],
                        },
                    },
                }

            def run(self, context, arguments):
                return ToolResult(
                    tool_name=self.name,
                    status=ToolResultStatus.SUCCESS,
                    data={},
                    error_code=ToolErrorCode.OK,
                )

        registry = ToolRegistry()
        with self.assertRaisesRegex(ValueError, "forbidden"):
            registry.register(UrlTool())

    def test_09_forbidden_top_k_rejected(self) -> None:
        class TopKTool:
            name = "tk"
            allowed_routes = frozenset({"medical_qa"})

            def openai_schema(self) -> dict[str, Any]:
                return {
                    "type": "function",
                    "function": {
                        "name": "tk",
                        "description": "top_k",
                        "parameters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"top_k": {"type": "integer"}},
                            "required": ["top_k"],
                        },
                    },
                }

            def run(self, context, arguments):
                return ToolResult(
                    tool_name=self.name,
                    status=ToolResultStatus.SUCCESS,
                    data={},
                    error_code=ToolErrorCode.OK,
                )

        registry = ToolRegistry()
        with self.assertRaisesRegex(ValueError, "forbidden"):
            registry.register(TopKTool())

    def test_10_required_must_be_declared(self) -> None:
        class MissingRequiredTool:
            name = "mr"
            allowed_routes = frozenset({"medical_qa"})

            def openai_schema(self) -> dict[str, Any]:
                return {
                    "type": "function",
                    "function": {
                        "name": "mr",
                        "description": "missing required",
                        "parameters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"query": {"type": "string"}},
                            "required": ["query", "ghost"],
                        },
                    },
                }

            def run(self, context, arguments):
                return ToolResult(
                    tool_name=self.name,
                    status=ToolResultStatus.SUCCESS,
                    data={},
                    error_code=ToolErrorCode.OK,
                )

        registry = ToolRegistry()
        with self.assertRaisesRegex(ValueError, "ghost"):
            registry.register(MissingRequiredTool())

    def test_11_function_name_must_match_tool_name(self) -> None:
        class WrongNameTool:
            name = "real"
            allowed_routes = frozenset({"medical_qa"})

            def openai_schema(self) -> dict[str, Any]:
                return {
                    "type": "function",
                    "function": {
                        "name": "different",
                        "description": "wrong",
                        "parameters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    },
                }

            def run(self, context, arguments):
                return ToolResult(
                    tool_name=self.name,
                    status=ToolResultStatus.SUCCESS,
                    data={},
                    error_code=ToolErrorCode.OK,
                )

        registry = ToolRegistry()
        with self.assertRaisesRegex(ValueError, "must match"):
            registry.register(WrongNameTool())

    def test_12_rag_tool_schema_is_whitelist_clean(self) -> None:
        registry = ToolRegistry()
        registry.register(RetrieveGeneralEvidenceTool(retriever=None, top_k=2))
        schema = registry.openai_schemas_for_route(RouteType.MEDICAL_QA)[0]
        self.assertEqual(
            list(schema["function"]["parameters"]["properties"].keys()), ["query"]
        )

    def test_13_icd_tool_schema_is_whitelist_clean(self) -> None:
        registry = ToolRegistry()
        registry.register(LookupICD10CandidatesTool(icd10_index=None, top_k=3))
        schema = registry.openai_schemas_for_route(RouteType.MEDICAL_QA)[0]
        self.assertEqual(
            list(schema["function"]["parameters"]["properties"].keys()), ["query"]
        )

    def test_14_empty_tool_name_rejected(self) -> None:
        class EmptyNameTool:
            name = ""
            allowed_routes = frozenset({"medical_qa"})

            def openai_schema(self) -> dict[str, Any]:
                return {
                    "type": "function",
                    "function": {
                        "name": "",
                        "description": "x",
                        "parameters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    },
                }

            def run(self, context, arguments):
                return ToolResult(
                    tool_name=self.name,
                    status=ToolResultStatus.SUCCESS,
                    data={},
                    error_code=ToolErrorCode.OK,
                )

        registry = ToolRegistry()
        with self.assertRaisesRegex(ValueError, "non-empty name"):
            registry.register(EmptyNameTool())

    def test_15_get_rejects_non_string_name(self) -> None:
        registry = ToolRegistry()
        with self.assertRaises(TypeError):
            registry.get(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
