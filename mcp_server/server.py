"""Standard MCP (Model Context Protocol) JSON-RPC 2.0 stdio server for Zhima Medical Agent.

Zero external SDK dependency (pure Python stdlib + repository modules).
Exposes 4 safe, read-only, deterministic medical tools to any MCP-compatible
host (Claude Desktop, Cursor, Antigravity, ADK, or custom agent runtimes):
1. ``check_safety_redflags`` — deterministic emergency pre-check with negation/progressive handling.
2. ``lookup_icd10_candidates`` — local Chinese ICD-10 3-char code search (1,586 entries).
3. ``evaluate_multimodal_consistency`` — cross-modal guard (critical values, conflicts, OCR traps).
4. ``compress_medical_history`` — clinical-fact-pinned rolling conversation compression.

Run standalone over stdio:
    python -m mcp_server.server
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.memory.summarizer import ConversationSummarizer
from agent.multimodal import CrossModalConsistencyGuard, VisualExtraction
from agent.safety import MedicalSafetyChecker
from agent.schemas import ChatMessage, MessageRole

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "zhimai-medical-mcp", "version": "1.0.0"}

DEFAULT_ICD10_PATH = PROJECT_ROOT / "data" / "icd10" / "icd10_cn_subset.csv"


def _load_optional_icd10():
    if not DEFAULT_ICD10_PATH.is_file():
        return None
    try:
        from tools.icd10 import load_icd10
        from tools.icd10.search import ICD10SearchIndex

        entries = load_icd10(DEFAULT_ICD10_PATH)
        return ICD10SearchIndex(entries) if entries else None
    except Exception:
        return None


class MedicalMCPServer:
    """In-process & stdio JSON-RPC 2.0 dispatcher implementing MCP tool primitives."""

    def __init__(self, *, icd10_index: Any = None) -> None:
        self._safety = MedicalSafetyChecker()
        self._guard = CrossModalConsistencyGuard()
        self._icd10 = icd10_index if icd10_index is not None else _load_optional_icd10()
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "check_safety_redflags": self._tool_check_safety,
            "lookup_icd10_candidates": self._tool_lookup_icd10,
            "evaluate_multimodal_consistency": self._tool_evaluate_multimodal,
            "compress_medical_history": self._tool_compress_history,
        }

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "check_safety_redflags",
                "description": "Deterministic emergency red-flag check with Chinese negation and progressive-word handling (0% FNR/FPR on adversarial benchmark).",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "message": {"type": "string", "description": "User symptom text in Chinese or English."},
                    },
                    "required": ["message"],
                },
            },
            {
                "name": "lookup_icd10_candidates",
                "description": "Search candidate Chinese ICD-10 3-character classification codes from the local 1,586-entry reference table (informational only, not diagnosis).",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "query": {"type": "string", "description": "Disease name or symptom keyword (e.g. 高血压)."},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "evaluate_multimodal_consistency",
                "description": "Run the deterministic cross-modal medical safety guard on a structured visual extraction and user text (detects critical values, text-image conflicts, allergy/chronic contraindications, and OCR unit traps).",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "user_message": {"type": "string", "description": "User spoken/typed text."},
                        "extraction": {"type": "object", "description": "Structured VisualExtraction JSON object."},
                    },
                    "required": ["user_message", "extraction"],
                },
            },
            {
                "name": "compress_medical_history",
                "description": "Compress a multi-turn medical conversation into a bounded rolling summary while pinning 5 categories of safety-critical clinical facts (allergy, chronic, medication, vitals, population).",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "messages": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "role": {"type": "string", "enum": ["user", "assistant"]},
                                    "content": {"type": "string"},
                                },
                                "required": ["role", "content"],
                            },
                        },
                        "recent_turns": {"type": "integer", "minimum": 1, "maximum": 10, "default": 4},
                        "max_summary_tokens": {"type": "integer", "minimum": 60, "maximum": 600, "default": 240},
                    },
                    "required": ["messages"],
                },
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = self._handlers.get(name)
        if handler is None:
            raise KeyError(f"Unknown tool: {name}")
        return handler(arguments or {})

    def _tool_check_safety(self, args: dict[str, Any]) -> dict[str, Any]:
        message = str(args.get("message", ""))
        result = self._safety.check_pre(message)
        risk = result.risk_level.value if hasattr(result, "risk_level") else "unknown"
        is_em = bool(getattr(result, "is_emergency", False) or getattr(result, "triggered", False) or risk == "emergency")
        return {
            "is_emergency": is_em,
            "risk_level": risk,
            "matched_keywords": list(getattr(result, "matched_keywords", getattr(result, "matched_terms", ()))),
            "reason": getattr(result, "reason", getattr(result, "message", "")),
        }

    def _tool_lookup_icd10(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        limit = max(1, min(10, int(args.get("limit", 5))))
        if not query:
            return {"query": query, "available": self._icd10 is not None, "candidates": []}
        if self._icd10 is None:
            return {"query": query, "available": False, "candidates": []}
        hits = self._icd10.search(query, top_k=limit)
        candidates = []
        for h in hits:
            entry = getattr(h, "entry", h)
            candidates.append(
                {
                    "code": getattr(entry, "code", ""),
                    "name": getattr(entry, "name", getattr(entry, "title", "")),
                    "chapter": getattr(entry, "chapter", ""),
                }
            )
        return {"query": query, "available": True, "candidates": candidates}

    def _tool_evaluate_multimodal(self, args: dict[str, Any]) -> dict[str, Any]:
        user_message = str(args.get("user_message", ""))
        raw_ext = args.get("extraction")
        if not isinstance(raw_ext, dict):
            raise ValueError("extraction must be a JSON object")
        extraction = VisualExtraction.from_dict(raw_ext, json_valid=True)
        assessment = self._guard.evaluate(extraction, user_message)
        return {
            "block_downstream": assessment.block_downstream,
            "risk_override": assessment.risk_override.value if assessment.risk_override else None,
            "has_critical_value": assessment.has_critical_value,
            "has_conflict": assessment.has_conflict,
            "conflicts": [c.to_dict() for c in assessment.conflicts],
            "visit_card_prefill": assessment.visit_card_prefill.to_dict(),
        }

    def _tool_compress_history(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_msgs = args.get("messages") or []
        messages = [
            ChatMessage(
                MessageRole.USER if m.get("role") == "user" else MessageRole.ASSISTANT,
                str(m.get("content", "")),
            )
            for m in raw_msgs
            if isinstance(m, dict)
        ]
        recent_turns = max(1, min(10, int(args.get("recent_turns", 4))))
        max_summary_tokens = max(60, min(600, int(args.get("max_summary_tokens", 240))))
        res = ConversationSummarizer(
            recent_turns=recent_turns,
            max_summary_tokens=max_summary_tokens,
        ).summarize(messages)
        return {
            "summary": res.summary,
            "recent_count": len(res.recent_messages),
            "compressed_turn_count": res.compressed_turn_count,
            "tokens_before": res.tokens_before,
            "tokens_after": res.tokens_after,
            "compression_ratio": res.compression_ratio,
            "pinned_facts": res.pinned_facts,
        }

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request dict and return response dict (or None for notifications)."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                name = str(params.get("name", ""))
                arguments = params.get("arguments") or {}
                tool_output = self.call_tool(name, arguments)
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(tool_output, ensure_ascii=False),
                        }
                    ],
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"Tool execution error: {type(exc).__name__}"},
            }

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for line in stdin:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                req = json.loads(stripped)
            except json.JSONDecodeError:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
                stdout.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()


if __name__ == "__main__":
    MedicalMCPServer().serve_stdio()
