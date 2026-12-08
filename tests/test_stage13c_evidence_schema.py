# -*- coding: utf-8 -*-
"""Stage 13C tests: sentence-level evidence structure + structured claims schema.

No model / network / GPU. Pure schema and adapter tests.
"""
from __future__ import annotations

import pytest

from agent.evidence_grounding import evaluate_answer
from agent.rag_context import SentenceEvidence, build_rag_context, build_sentence_evidence
from agent.schemas import GroundingClaim, SkillResponse
from rag.schemas import DocumentChunk, SearchHit


def _hit(chunk_id: str, text: str, title: str = "测试指南") -> SearchHit:
    return SearchHit(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text=text,
            title=title,
            section_path=["第一条"],
            chunk_index=0,
            char_start=0,
            char_end=len(text),
            metadata={"source_type": "official", "document_type": "临床指南", "publisher": "机构"},
        ),
        score=0.9,
        rank=1,
    )


class _Retriever:
    def __init__(self, hits):
        self.hits = hits


# ---------------------------------------------------------------------------
# GroundingClaim schema
# ---------------------------------------------------------------------------

def test_grounding_claim_defaults_and_serialization():
    claim = GroundingClaim(
        claim_type="dosage", claim_text="1.0g", status="supported",
        severity="severe", supported=True, matched_evidence_ids=[1],
    )
    assert claim.unit == ""
    assert claim.normalized_value == ""
    assert claim.to_dict()["claim_type"] == "dosage"
    assert claim.to_dict()["matched_evidence_ids"] == [1]


def test_skill_response_accepts_grounding_claims():
    claims = [GroundingClaim("drug", "阿莫西林", "insufficient", "moderate", False)]
    resp = SkillResponse(answer="答", skill_name="medical_qa", grounding_claims=claims)
    assert resp.grounding_claims == claims


def test_skill_response_rejects_non_grounding_claim():
    with pytest.raises(TypeError):
        SkillResponse(answer="答", skill_name="medical_qa", grounding_claims=["not-a-claim"])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# build_sentence_evidence: alignment with citations
# ---------------------------------------------------------------------------

def test_build_sentence_evidence_splits_and_aligns():
    hits = [
        _hit("a", "第一句。第二句！"),
        _hit("b", "第三句？第四句；第五句"),
    ]
    sentences = build_sentence_evidence(hits)
    assert [s.evidence_id for s in sentences] == [1, 1, 2, 2, 2]
    assert sentences[0].chunk_id == "a"
    assert sentences[2].chunk_id == "b"
    assert sentences[0].sentence == "第一句"


def test_build_sentence_evidence_dedup_matches_citations():
    hits = [_hit("a", "第一句。"), _hit("a", "第一句。"), _hit("b", "第二句。")]
    sentences = build_sentence_evidence(hits)
    assert {s.evidence_id for s in sentences} == {1, 2}  # deduped
    ctx = build_rag_context(hits, _Retriever(hits))
    assert ctx.retrieved_count == 2
    assert len(ctx.citations) == 2


def test_build_sentence_evidence_truncation_alignment():
    long_text = "甲" * 700 + "结尾句。"
    hits = [_hit("a", long_text)]
    sentences = build_sentence_evidence(hits, max_chars_per_block=600)
    # truncated to 600 chars + "…", then split; the tail "结尾句" is dropped.
    joined = "".join(s.sentence for s in sentences)
    assert joined.endswith("…")
    assert "结尾句" not in joined
    # citations and sentence evidence agree on the same (single) chunk
    ctx = build_rag_context(hits, _Retriever(hits), max_chars_per_block=600)
    assert ctx.retrieved_count == 1


def test_build_sentence_evidence_rejects_bad_input():
    with pytest.raises(TypeError):
        build_sentence_evidence("not-a-list")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_sentence_evidence([_hit("a", "x")], max_chars_per_block=0)


# ---------------------------------------------------------------------------
# GroundingResult.to_records -> GroundingClaim
# ---------------------------------------------------------------------------

def test_grounding_result_to_records_maps_to_schema():
    result = evaluate_answer(
        "推荐阿莫西林1.0g。", ["推荐阿莫西林1000mg。"], citation_count=0
    )
    records = result.to_records()
    assert records
    # Every record can be wrapped into the schema dataclass without error.
    claims = [GroundingClaim(**record) for record in records]
    assert any(c.claim_type == "dosage" and c.status == "supported" for c in claims)
    assert set(records[0].keys()) == {
        "claim_type", "claim_text", "status", "severity", "supported",
        "matched_evidence_ids", "normalized_value", "unit", "parameter",
    }


def test_grounding_result_to_records_no_raw_chunk_text():
    result = evaluate_answer("推荐阿莫西林1.0g。", ["推荐阿莫西林1000mg。"], citation_count=0)
    import json
    payload = json.dumps(result.to_records(), ensure_ascii=False)
    # claim_text is the *answer* claim, not the evidence chunk body
    assert "推荐阿莫西林1000mg" not in payload


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
