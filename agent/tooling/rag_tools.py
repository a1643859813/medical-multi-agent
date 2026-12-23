"""General RAG tool that returns only clipped evidence blocks.

The model is not allowed to control any retriever parameter. The tool accepts
a single ``query`` string, applies code-fixed top_k, score threshold and
source-type filter, and returns a list of clipped evidence blocks that
include only the public fields required for a citation line. The retriever
object, vector store, embeddings and full chunk metadata never leave this
module.

The model never sees URLs: ``source_url`` is stripped from the chunk payload
and from the citation pipeline. Each chunk's evidence text is truncated to
``max_chunk_text_chars`` and the whole ``data`` payload is capped at
``max_payload_chars`` to bound the model context size.
"""

from __future__ import annotations

from typing import Any, Iterable

from ..rag_context import RetrieverProtocol
from .contracts import (
    MedicalTool,
    ToolExecutionContext,
    ToolResult,
    ToolResultStatus,
    ToolErrorCode,
)


DEFAULT_CHUNK_TEXT_CHARS = 500
DEFAULT_PAYLOAD_CHARS = 4000


class RetrieveGeneralEvidenceTool:
    """Whitelisted RAG tool for the medical_qa route."""

    name = "retrieve_general_evidence"
    allowed_routes = frozenset({"medical_qa"})
    idempotent = True
    side_effect = "read_only"

    @staticmethod
    def validate_output(data: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(data, dict):
            return False, "data_not_dict"
        chunks = data.get("chunks")
        if chunks is not None and not isinstance(chunks, list):
            return False, "chunks_not_list"
        if isinstance(chunks, list) and any(not isinstance(c, dict) for c in chunks):
            return False, "chunk_item_not_dict"
        return True, "ok"

    def __init__(
        self,
        retriever: RetrieverProtocol | None,
        top_k: int = 3,
        score_threshold: float | None = None,
        allowed_source_types: Iterable[str] = ("clinical_guideline", "health_education"),
        max_chunk_text_chars: int = DEFAULT_CHUNK_TEXT_CHARS,
        max_payload_chars: int = DEFAULT_PAYLOAD_CHARS,
    ) -> None:
        self.retriever = retriever
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        self.top_k = top_k
        if score_threshold is not None and (
            isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float))
        ):
            raise TypeError("score_threshold must be numeric or None")
        self.score_threshold = (
            float(score_threshold) if score_threshold is not None else None
        )
        source_types = tuple(
            sorted({str(value) for value in allowed_source_types if value})
        )
        if not source_types:
            raise ValueError("allowed_source_types must contain at least one value")
        self.allowed_source_types = source_types
        if (
            isinstance(max_chunk_text_chars, bool)
            or not isinstance(max_chunk_text_chars, int)
            or max_chunk_text_chars <= 0
        ):
            raise ValueError("max_chunk_text_chars must be a positive integer")
        self.max_chunk_text_chars = max_chunk_text_chars
        if (
            isinstance(max_payload_chars, bool)
            or not isinstance(max_payload_chars, int)
            or max_payload_chars <= 0
        ):
            raise ValueError("max_payload_chars must be a positive integer")
        self.max_payload_chars = max_payload_chars

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "retrieve_general_evidence",
                "description": "检索与用户问题相关的一般医学或健康教育证据。",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 200,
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
        if self.retriever is None:
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.EMPTY,
                data={"chunks": []},
                error_code=ToolErrorCode.MISSING_DEPENDENCY,
            )
        try:
            hits = self.retriever.retrieve(
                query.strip(),
                top_k=self.top_k,
                score_threshold=self.score_threshold,
            )
        except Exception:
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.ERROR,
                error_code=ToolErrorCode.EXECUTION_ERROR,
            )
        if not isinstance(hits, list):
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.ERROR,
                error_code=ToolErrorCode.EXECUTION_ERROR,
            )
        chunks: list[dict[str, Any]] = []
        used_chars = 0
        for index, hit in enumerate(hits, 1):
            metadata = getattr(hit.chunk, "metadata", {}) or {}
            source_type = str(metadata.get("source_type", ""))
            if not source_type or source_type not in self.allowed_source_types:
                continue
            text = str(hit.chunk.text)
            if len(text) > self.max_chunk_text_chars:
                text = text[: self.max_chunk_text_chars]
            block = {
                "citation_id": f"[{index}]",
                "title": str(hit.chunk.title),
                "section": " / ".join(hit.chunk.section_path or []),
                "publisher": str(metadata.get("publisher", "")),
                "version": str(metadata.get("version", "")),
                "publish_date": str(metadata.get("publish_date", "")),
                "text": text,
            }
            block_size = sum(len(str(value)) for value in block.values())
            if used_chars + block_size > self.max_payload_chars:
                break
            used_chars += block_size
            chunks.append(block)
            if len(chunks) >= self.top_k:
                break
        if not chunks:
            return ToolResult(
                tool_name=self.name,
                status=ToolResultStatus.EMPTY,
                data={"chunks": []},
                error_code=ToolErrorCode.OK,
            )
        return ToolResult(
            tool_name=self.name,
            status=ToolResultStatus.SUCCESS,
            data={"chunks": chunks},
            error_code=ToolErrorCode.OK,
        )
