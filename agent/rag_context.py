"""Small adapter that turns retrieval hits into model context and citations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from rag.schemas import SearchHit

from .evidence_grounding import split_sentences


class RetrieverProtocol(Protocol):
    vector_store: object

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        ...


@dataclass(frozen=True)
class RAGContext:
    evidence_text: str
    citations: list[str]
    retrieved_count: int
    retrieval_backend: str
    # Stage 17B: one entry per evidence block, in block order. Values are
    # "complete" (no cut), "sentence" (cut at a sentence boundary) or "hard"
    # (fallback cut). Observation only; never affects the text itself.
    truncation_modes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SentenceEvidence:
    """One evidence sentence with its source chunk and document identity.

    ``evidence_id`` is 1-based and aligned with the citation ``[n]`` produced by
    ``build_rag_context`` for the same (deduplicated, truncated) hit list, so a
    grounding result can trace a claim back to a concrete citation.

    ``document_id`` / ``source_type`` / ``document_type`` are populated from the
    chunk when available and complete the claim → sentence → chunk → document →
    citation trace. They are empty strings when the metadata is absent, keeping
    the structure backward compatible.
    """

    evidence_id: int
    sentence: str
    chunk_id: str = ""
    document_id: str = ""
    source_type: str = ""
    document_type: str = ""


# Stage 17B: 4 blocks x 450 chars keeps the same ~1800-char budget as the old
# 3 x 600 while covering one more independent evidence block (Stage 17A: the
# 4th block is what recovers gold chunks that ranked 4th after filtering).
PROMPT_EVIDENCE_BLOCK_CHARS = 450
MAX_CONTEXT_BLOCKS = 4

TRUNCATION_COMPLETE = "complete"
TRUNCATION_SENTENCE = "sentence"
TRUNCATION_HARD = "hard"
_SENTENCE_ENDS = "。！？；"
# A boundary earlier than this share of the cap would throw away too much text,
# so the call falls back to the historical hard cut instead.
_MIN_BOUNDARY_SHARE = 0.6


def _dedupe_hits(hits: list[SearchHit]) -> list[SearchHit]:
    unique: list[SearchHit] = []
    seen: set[str] = set()
    for hit in hits:
        if not isinstance(hit, SearchHit):
            raise TypeError("retriever entries must be SearchHit objects")
        if hit.chunk.chunk_id in seen:
            continue
        seen.add(hit.chunk.chunk_id)
        unique.append(hit)
    return unique


def _select_blocks(hits: list[SearchHit]) -> list[SearchHit]:
    """Dedupe by chunk_id, then keep at most MAX_CONTEXT_BLOCKS.

    Applied by both build_rag_context and build_sentence_evidence so the block
    list (and therefore the citation numbering) can never drift between them.
    """

    return _dedupe_hits(hits)[:MAX_CONTEXT_BLOCKS]


def _truncate_with_mode(text: str, max_chars: int | None) -> tuple[str, str]:
    """Cut text to max_chars, preferring a sentence boundary.

    Returns (text, mode). The result never exceeds max_chars and keeps the
    historical ellipsis marker whenever anything was cut, so callers cannot
    mistake a truncated block for a complete one. A boundary is only used when
    it sits in the last 40% of the window; otherwise the hard cut applies.
    """

    if max_chars is None or len(text) <= max_chars:
        return text, TRUNCATION_COMPLETE
    window = text[: max_chars - 1]  # reserve one character for the ellipsis
    boundary = max(window.rfind(char) for char in _SENTENCE_ENDS)
    if boundary >= int(max_chars * _MIN_BOUNDARY_SHARE):
        return window[: boundary + 1].rstrip() + "…", TRUNCATION_SENTENCE
    return window.rstrip() + "…", TRUNCATION_HARD


def _truncate_text(text: str, max_chars: int | None) -> str:
    return _truncate_with_mode(text, max_chars)[0]


def truncation_status(modes: tuple[str, ...] | list[str]) -> str:
    """Aggregate per-block modes into one trace value."""

    used = {mode for mode in modes if mode != TRUNCATION_COMPLETE}
    if not used:
        return "none"
    if used == {TRUNCATION_SENTENCE}:
        return "sentence_boundary"
    if used == {TRUNCATION_HARD}:
        return "hard_cut"
    return "mixed"


def build_rag_context(
    hits: list[SearchHit],
    retriever: object,
    *,
    max_chars_per_block: int | None = None,
) -> RAGContext:
    if not isinstance(hits, list):
        raise TypeError("retriever must return a list")
    if max_chars_per_block is not None:
        if (
            isinstance(max_chars_per_block, bool)
            or not isinstance(max_chars_per_block, int)
            or max_chars_per_block <= 0
        ):
            raise ValueError("max_chars_per_block must be a positive integer or None")
    unique: list[SearchHit] = _select_blocks(hits)
    evidence_blocks: list[str] = []
    citations: list[str] = []
    modes: list[str] = []
    for number, hit in enumerate(unique, 1):
        section = " / ".join(hit.chunk.section_path)
        text, mode = _truncate_with_mode(hit.chunk.text, max_chars_per_block)
        modes.append(mode)
        evidence_blocks.append(
            f"[证据{number}]\n标题：{hit.chunk.title}\n章节：{section}\n内容：{text}"
        )
        parts = [hit.chunk.title]
        publisher = hit.chunk.metadata.get("publisher", "")
        version = hit.chunk.metadata.get("version", "")
        publish_date = hit.chunk.metadata.get("publish_date", "")
        source_url = hit.chunk.metadata.get("source_url", "")
        for value in (publisher, version or publish_date, section, source_url):
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
        citations.append(f"[{number}] " + "｜".join(parts))
    store = getattr(retriever, "vector_store", retriever)
    return RAGContext(
        evidence_text="\n\n".join(evidence_blocks),
        citations=citations,
        retrieved_count=len(unique),
        retrieval_backend=type(store).__name__,
        truncation_modes=tuple(modes),
    )


def build_sentence_evidence(
    hits: list[SearchHit],
    *,
    max_chars_per_block: int | None = None,
) -> list[SentenceEvidence]:
    """Split kept evidence into sentences, preserving the chunk→sentence map.

    Applies the exact same dedup and truncation as ``build_rag_context`` so
    ``evidence_id`` lines up with the citation ``[n]``. Used by claim-level
    grounding to match claims against the precise evidence the model saw.
    """

    if not isinstance(hits, list):
        raise TypeError("retriever must return a list")
    if max_chars_per_block is not None and (
        isinstance(max_chars_per_block, bool)
        or not isinstance(max_chars_per_block, int)
        or max_chars_per_block <= 0
    ):
        raise ValueError("max_chars_per_block must be a positive integer or None")
    out: list[SentenceEvidence] = []
    for number, hit in enumerate(_select_blocks(hits), 1):
        text = _truncate_text(hit.chunk.text, max_chars_per_block)
        metadata = hit.chunk.metadata or {}
        for sentence in split_sentences(text):
            out.append(
                SentenceEvidence(
                    evidence_id=number,
                    sentence=sentence,
                    chunk_id=hit.chunk.chunk_id,
                    document_id=getattr(hit.chunk, "doc_id", "") or "",
                    source_type=str(metadata.get("source_type", "") or ""),
                    document_type=str(metadata.get("document_type", "") or ""),
                )
            )
    return out


def sanitize_model_citations(answer: str) -> str:
    """Remove model-authored reference sections and links, preserving normal [1] text."""

    text = re.split(r"\n\s*(?:#+\s*)?参考资料\s*[:：]", answer, maxsplit=1)[0]
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)\s]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    return text.strip()


def append_citations(answer: str, citations: list[str]) -> str:
    if not citations:
        return answer
    return f"{answer}\n\n参考资料：\n" + "\n".join(citations)
