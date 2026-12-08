"""Tool whitelist registry with strict validation of OpenAI-style schemas."""

from __future__ import annotations

from typing import Any

from ..schemas import RouteType
from .contracts import MedicalTool


class ToolRegistry:
    """Closed registry; the model only sees whitelisted tools per route.

    Duplicate names are rejected so a faulty ``register`` call cannot silently
    shadow a tool. The registry also validates that every tool exposes a
    valid OpenAI-style schema, because that schema is the only contract the
    model can rely on. A tool whose schema lets the model touch URLs, local
    paths, index directories, ``top_k``, or arbitrary code is rejected at
    registration time, not at execution time.
    """

    _FORBIDDEN_SCHEMA_KEYS: frozenset[str] = frozenset({
        "url",
        "path",
        "directory",
        "index_dir",
        "index_path",
        "top_k",
        "score_threshold",
        "source_type",
        "source_types",
        "code",
        "exec",
        "shell",
    })

    def __init__(self) -> None:
        self._tools: dict[str, MedicalTool] = {}

    def register(self, tool: MedicalTool) -> None:
        if not hasattr(tool, "name") or not isinstance(tool.name, str) or not tool.name.strip():
            raise ValueError("tool must expose a non-empty name")
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name} is already registered")
        routes = getattr(tool, "allowed_routes", None)
        if not isinstance(routes, frozenset) or not routes:
            raise ValueError(f"tool {tool.name} must declare a non-empty allowed_routes set")
        self._validate_schema(tool)
        self._tools[tool.name] = tool

    def get(self, name: str) -> MedicalTool | None:
        if not isinstance(name, str):
            raise TypeError("tool name must be a string")
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        return self.get(name) is not None

    def tool_names(self) -> list[str]:
        return list(self._tools)

    def whitelist_for_route(self, route: RouteType) -> list[MedicalTool]:
        value = route.value if isinstance(route, RouteType) else str(route)
        return [tool for tool in self._tools.values() if value in tool.allowed_routes]

    def openai_schemas_for_route(self, route: RouteType) -> list[dict[str, Any]]:
        return [tool.openai_schema() for tool in self.whitelist_for_route(route)]

    @staticmethod
    def _validate_schema(tool: MedicalTool) -> None:
        schema = tool.openai_schema()
        if not isinstance(schema, dict):
            raise ValueError(f"tool {tool.name} schema must be a dict")
        if schema.get("type") != "function":
            raise ValueError(f"tool {tool.name} schema.type must be 'function'")
        function = schema.get("function")
        if not isinstance(function, dict):
            raise ValueError(f"tool {tool.name} schema.function must be a dict")
        if function.get("name") != tool.name:
            raise ValueError(f"tool {tool.name} schema.function.name must match tool name")
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            raise ValueError(f"tool {tool.name} schema.function.parameters must be a dict")
        if parameters.get("type") != "object":
            raise ValueError(f"tool {tool.name} parameters.type must be 'object'")
        if parameters.get("additionalProperties") is not False:
            raise ValueError(
                f"tool {tool.name} parameters.additionalProperties must be false"
            )
        properties = parameters.get("properties", {})
        if not isinstance(properties, dict) or not properties:
            raise ValueError(f"tool {tool.name} must declare at least one parameter")
        for prop_name, prop_schema in properties.items():
            if not isinstance(prop_schema, dict):
                raise ValueError(
                    f"tool {tool.name} property {prop_name} must be a dict"
                )
            if prop_name in ToolRegistry._FORBIDDEN_SCHEMA_KEYS:
                raise ValueError(
                    f"tool {tool.name} property {prop_name} is forbidden by policy"
                )
            allowed_types = {"string", "number", "integer", "boolean"}
            if prop_schema.get("type") not in allowed_types:
                raise ValueError(
                    f"tool {tool.name} property {prop_name} has a non-scalar type"
                )
            if "enum" in prop_schema and not isinstance(prop_schema["enum"], list):
                raise ValueError(
                    f"tool {tool.name} property {prop_name} enum must be a list"
                )
        required = parameters.get("required", [])
        if not isinstance(required, list) or not required:
            raise ValueError(f"tool {tool.name} must declare a non-empty required list")
        for name in required:
            if name not in properties:
                raise ValueError(
                    f"tool {tool.name} required parameter {name} is not declared"
                )
