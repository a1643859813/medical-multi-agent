# -*- coding: utf-8 -*-
"""Stage 17C deterministic evaluation tool for grounding and citations.

Input : one E2E result JSON with a "cases" list (schema documented below).
Output: JSON summary + per-case CSV. Pure functions, no model, no I/O except
        the explicit --out paths.

Required case fields (missing -> the case is reported as INVALID, never skipped):
    case_id, tier, answerable, supervisor_mode, evidence_status, refusal_kind,
    final_answer, citation_count, grounding_claims, sentence_evidence,
    kept_chunk_ids, gold_chunk_ids

Claim fields: claim_type, status, severity, supported, matched_evidence_ids
Sentence evidence fields: evidence_id, chunk_id, document_id

Definitions (all printed in the report, none silent):
    * a case with no claim is NOT counted as correct grounding; it is counted
      in "cases_without_claims" and excluded from claim-level rates
    * false_refusal_suspected: refused AND a gold chunk was in the context
    * leak_suspected: answerable is False AND the answer is a real answer
    * contradiction_released: a claim is CONTRADICTED but the case was not refused
    * citation_resolvable: every reference label resolves to a merged evidence id
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

REQUIRED_CASE_FIELDS = (
    "case_id", "tier", "answerable", "supervisor_mode", "evidence_status",
    "refusal_kind", "final_answer", "citation_count", "grounding_claims",
    "sentence_evidence", "kept_chunk_ids", "gold_chunk_ids",
)
REQUIRED_CLAIM_FIELDS = ("claim_type", "status", "severity", "matched_evidence_ids")
REQUIRED_SE_FIELDS = ("evidence_id", "chunk_id", "document_id")
LABEL_RE = re.compile(r"\[([a-z]+-)?(\d+)\]")


def _reference_block(answer: str) -> str:
    for marker in ("参考资料：", "参考资料:"):
        if marker in answer:
            return answer.split(marker, 1)[1]
    return ""


def _labels(answer: str) -> list[tuple[str, int]]:
    return [(prefix or "", int(number)) for prefix, number in LABEL_RE.findall(_reference_block(answer))]


def _validate(case: dict[str, Any]) -> list[str]:
    problems = [f"missing field: {name}" for name in REQUIRED_CASE_FIELDS if name not in case]
    for claim in case.get("grounding_claims", []) or []:
        problems += [f"claim missing field: {name}" for name in REQUIRED_CLAIM_FIELDS if name not in claim]
    for item in case.get("sentence_evidence", []) or []:
        problems += [f"sentence_evidence missing field: {name}" for name in REQUIRED_SE_FIELDS if name not in item]
    return problems


def _case_metrics(case: dict[str, Any]) -> dict[str, Any]:
    claims = case.get("grounding_claims") or []
    evidence = case.get("sentence_evidence") or []
    evidence_ids = [int(item["evidence_id"]) for item in evidence]
    chunk_by_id: dict[int, set[str]] = {}
    for item in evidence:
        chunk_by_id.setdefault(int(item["evidence_id"]), set()).add(item["chunk_id"])

    matched = [int(eid) for claim in claims for eid in claim.get("matched_evidence_ids", [])]
    trace_ok = all(eid in chunk_by_id for eid in matched)

    labels = _labels(case.get("final_answer") or "")
    label_numbers = {number for _, number in labels}
    resolvable = bool(label_numbers) and label_numbers <= set(evidence_ids)
    if not labels:
        resolvable = case.get("citation_count", 0) == 0

    gold = set(case.get("gold_chunk_ids") or [])
    kept = list(case.get("kept_chunk_ids") or [])
    kept_gold = sum(1 for chunk in kept if chunk in gold)

    status_counts = {"supported": 0, "insufficient": 0, "contradicted": 0}
    for claim in claims:
        status = claim.get("status")
        if status in status_counts:
            status_counts[status] += 1

    refused = bool(case.get("refusal_kind"))
    return {
        "case_id": case["case_id"],
        "tier": case.get("tier", ""),
        "mode": "multi" if str(case.get("supervisor_mode")) == "multi" else "single",
        "answerable": bool(case.get("answerable")),
        "refused": refused,
        "refusal_kind": case.get("refusal_kind") or "",
        "claims": len(claims),
        "supported": status_counts["supported"],
        "insufficient": status_counts["insufficient"],
        "contradicted": status_counts["contradicted"],
        "kept_blocks": len(kept),
        "kept_gold": kept_gold,
        "evidence_ids": evidence_ids,
        # An id legitimately repeats once per sentence; uniqueness means each id
        # maps to exactly one chunk (checked by chunk_conflict).
        "evidence_id_unique": not any(len(chunks) > 1 for chunks in chunk_by_id.values()),
        "evidence_id_contiguous": sorted(set(evidence_ids)) == list(range(1, len(set(evidence_ids)) + 1)),
        "chunk_conflict": any(len(chunks) > 1 for chunks in chunk_by_id.values()),
        "trace_ok": trace_ok,
        "citation_count": int(case.get("citation_count") or 0),
        "labels": len(labels),
        "citation_resolvable": resolvable,
        "false_refusal_suspected": refused and kept_gold > 0,
        "leak_suspected": (not case.get("answerable")) and not refused and bool((case.get("final_answer") or "").strip()),
        "contradiction_released": status_counts["contradicted"] > 0 and not refused,
    }


def compute(payload: dict[str, Any]) -> dict[str, Any]:
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("payload must contain a non-empty 'cases' list")

    invalid = []
    rows = []
    for case in cases:
        problems = _validate(case)
        if problems:
            invalid.append({"case_id": case.get("case_id", "<missing>"), "problems": problems})
            continue
        rows.append(_case_metrics(case))

    def block(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        with_claims = [r for r in items if r["claims"] > 0]
        total_claims = sum(r["claims"] for r in items)
        return {
            "cases": n,
            "cases_with_claims": len(with_claims),
            "cases_without_claims": n - len(with_claims),
            "claims": total_claims,
            "supported": sum(r["supported"] for r in items),
            "insufficient": sum(r["insufficient"] for r in items),
            "contradicted": sum(r["contradicted"] for r in items),
            "supported_rate_of_claims": round(sum(r["supported"] for r in items) / total_claims, 4) if total_claims else None,
            "supported_rate_of_cases_with_claims": round(
                sum(1 for r in with_claims if r["supported"] and not r["insufficient"] and not r["contradicted"])
                / len(with_claims), 4) if with_claims else None,
            "refusals": sum(1 for r in items if r["refused"]),
            "false_refusal_suspected": sum(1 for r in items if r["false_refusal_suspected"]),
            "leak_suspected": sum(1 for r in items if r["leak_suspected"]),
            "contradiction_released": sum(1 for r in items if r["contradiction_released"]),
            "citation_resolvable": round(sum(1 for r in items if r["citation_resolvable"]) / n, 4) if n else 0.0,
            "trace_complete": round(sum(1 for r in items if r["trace_ok"]) / n, 4) if n else 0.0,
            "evidence_id_unique": all(r["evidence_id_unique"] for r in items),
            "evidence_id_contiguous": all(r["evidence_id_contiguous"] for r in items),
            "chunk_conflict_cases": sum(1 for r in items if r["chunk_conflict"]),
            "cases_with_gold_in_context": sum(1 for r in items if r["kept_gold"] > 0),
        }

    multi = [r for r in rows if r["mode"] == "multi"]
    single = [r for r in rows if r["mode"] == "single"]
    summary = {
        "definition": {
            "no_claim_cases": "counted separately as cases_without_claims, never as grounding success",
            "false_refusal_suspected": "refused AND at least one gold chunk was in the context",
            "leak_suspected": "answerable=False but a non-refusal answer was produced",
            "contradiction_released": "a CONTRADICTED claim in a case that was not refused",
            "citation_resolvable": "every [n] / [prefix-n] label maps to a merged evidence id",
        },
        "all": block(rows),
        "single_agent": block(single),
        "multi_agent": block(multi),
        "invalid_cases": invalid,
        "n_invalid": len(invalid),
    }
    return {"summary": summary, "cases": rows}


def write_outputs(result: dict[str, Any], out_json: Path, out_csv: Path) -> None:
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = ["case_id", "tier", "mode", "answerable", "refused", "refusal_kind", "claims",
               "supported", "insufficient", "contradicted", "kept_blocks", "kept_gold",
               "citation_count", "labels", "citation_resolvable", "trace_ok",
               "evidence_id_unique", "evidence_id_contiguous", "chunk_conflict",
               "false_refusal_suspected", "leak_suspected", "contradiction_released"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in result["cases"]:
            writer.writerow(row)


def _selftest() -> int:
    payload = json.loads((Path(__file__).with_name("selftest_fixture.json")).read_text(encoding="utf-8"))
    out = compute(payload)
    s = out["summary"]
    assert s["n_invalid"] == 0, s["invalid_cases"]
    assert s["all"]["cases"] == 4
    assert s["all"]["claims"] == 4
    assert s["all"]["supported"] == 2
    assert s["all"]["insufficient"] == 1
    assert s["all"]["contradicted"] == 1
    assert s["all"]["cases_without_claims"] == 1
    assert s["all"]["false_refusal_suspected"] == 1
    assert s["all"]["leak_suspected"] == 0
    assert s["all"]["contradiction_released"] == 0
    assert s["multi_agent"]["cases"] == 1
    assert s["multi_agent"]["citation_resolvable"] == 1.0
    assert s["single_agent"]["cases"] == 3
    again = compute(payload)
    assert again == out, "computation must be deterministic"
    print("SELFTEST_OK", json.dumps({k: s["all"][k] for k in ("cases", "claims", "supported", "insufficient", "contradicted")}, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="E2E results JSON")
    parser.add_argument("--out-json", default="grounding_metrics.json")
    parser.add_argument("--out-csv", default="grounding_cases.csv")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return _selftest()
    if not args.input:
        print("--input is required (or use --selftest)", file=sys.stderr)
        return 2
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = compute(payload)
    write_outputs(result, Path(args.out_json), Path(args.out_csv))
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
