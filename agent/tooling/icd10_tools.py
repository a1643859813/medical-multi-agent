"""ICD-10 candidate lookup tool with explicit non-diagnostic disclosure."""

from __future__ import annotations

from typing import Any

from tools.icd10.search import ICD10SearchIndex
from .contracts import (
    MedicalTool,
    ToolExecutionContext,
    ToolErrorCode,
    ToolResult,
    ToolResultStatus,
)


class LookupICD10CandidatesTool:
    """Whitelisted ICD-10 candidate tool for the medical_qa route."""

    name = "lookup_icd10_candidates"
    allowed_routes = frozenset({"medical_qa"})
    idempotent = True
    side_effect = "read_only"

    @staticmethod
    def validate_output(data: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(data, dict):
            return False, "data_not_dict"
        candidates = data.get("candidates")
        if candidates is not None and not isinstance(candidates, list):
            return False, "candidates_not_list"
        if isinstance(candidates, list) and any(not isinstance(c, dict) for c in candidates):
            return False, "candidate_item_not_dict"
        return True, "ok"

    NON_DIAGNOSTIC_NOTICE = (
        "上述候选编码仅供编码查询参考，不构成最终诊断或临床结论。"
    )

    def __init__(
        self,
        icd10_index: ICD10SearchIndex | None,
        top_k: int = 5,
    ) -> None:
        self.icd10_index = icd10_index
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        self.top_k = top_k

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "lookup_icd10_candidates",
                "description": "查询与用户问题相关的ICD-10候选编码，返回候选列表而非最终诊断。",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 100,
                        }
                    },
                    "required": ["query"],
                },
            },
        }

    def run(self, context: ToolExecutionContext, arguments: dict[str, Any]) -> ToolResult:
        if not isinstance(arguments, dict):
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.INVALID_ARGUMENTS,
                error_code=ToolErrorCode.INVALID_ARGUMENTS,
            )
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.INVALID_ARGUMENTS,
                error_code=ToolErrorCode.INVALID_ARGUMENTS,
            )
        if self.icd10_index is None:
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.EMPTY,
                data={"candidates": []},
                error_code=ToolErrorCode.MISSING_DEPENDENCY,
            )
        try:
            results = self.icd10_index.search(query.strip(), top_k=self.top_k)
        except Exception:
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.ERROR,
                error_code=ToolErrorCode.EXECUTION_ERROR,
            )
        if not isinstance(results, list):
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.ERROR,
                error_code=ToolErrorCode.EXECUTION_ERROR,
            )
        candidates: list[dict[str, Any]] = []
        for candidate in results:
            candidates.append(
                {
                    "code": str(candidate.code),
                    "name": str(candidate.name),
                    "category": str(candidate.category),
                    "parent_code": str(candidate.parent_code),
                    "match_type": str(candidate.match_type),
                    "score": float(candidate.score),
                }
            )
        if not candidates:
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.EMPTY,
                data={"candidates": []},
                error_code=ToolErrorCode.OK,
            )
        return ToolResult(
            tool_name=self.name,
            status=ToolResultStatus.SUCCESS,
            data={
                "candidates": candidates,
                "non_diagnostic_notice": self.NON_DIAGNOSTIC_NOTICE,
            },
            error_code=ToolErrorCode.OK,
        )
