"""Offline benchmark for Ticket P0: Context Engineering & Dynamic Compression.

Evaluates:
1. Input token reduction across 15-turn realistic Chinese medical dialogues.
2. Critical clinical fact recall (allergies, chronic diseases, active
   medications, key vitals, and special populations) at turn 15 after
   multi-step rolling compression.
3. Zero 2048-token window overflows when ``ContextBudget(tokenizer=None,
   max_context_tokens=2048)`` reconciles ``requested_max_tokens=512``
   (the exact ``v2_ev_007`` failure mode).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.context_budget import (
    ContextBudget,
    ContextBudgetError,
    estimate_messages_tokens,
    fit_evidence,
)
from agent.memory.summarizer import ConversationSummarizer
from agent.schemas import ChatMessage, MessageRole

DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "datasets" / "long_medical_dialogues.jsonl"


@dataclass
class _StubChunk:
    chunk_id: str
    doc_id: str
    text: str


@dataclass
class _StubHit:
    chunk: _StubChunk
    score: float = 0.9


@dataclass
class _StubRAGContext:
    citations: list[str]
    retrieved_count: int
    truncation_modes: list[str]


def load_dialogues(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def evaluate_dataset(
    dataset_path: Path = DEFAULT_DATASET,
    *,
    recent_turns: int = 4,
    summary_threshold_turns: int = 6,
    max_summary_tokens: int = 240,
    max_context_tokens: int = 2048,
    requested_max_tokens: int = 512,
) -> dict[str, Any]:
    dialogues = load_dialogues(dataset_path)
    summarizer = ConversationSummarizer(
        recent_turns=recent_turns,
        max_summary_tokens=max_summary_tokens,
    )
    budget = ContextBudget(
        tokenizer=None,
        max_context_tokens=max_context_tokens,
        reserve_output_tokens=384,
        safety_margin_tokens=16,
    )

    total_raw_tokens = 0
    total_compressed_tokens = 0
    total_facts = 0
    recalled_facts = 0
    overflow_count = 0
    per_dialogue: list[dict[str, Any]] = []

    stub_hits = [
        _StubHit(
            _StubChunk(
                f"ev_{i}",
                f"guide_{i}",
                f"临床诊疗指南要点{i}：建议结合患者既往慢病史、过敏史和当前用药规范随访，定期监测血压血糖等指标并记录异常变化。" * 5,
            )
        )
        for i in range(4)
    ]

    for row in dialogues:
        messages = [
            ChatMessage(
                MessageRole.USER if item["role"] == "user" else MessageRole.ASSISTANT,
                item["content"],
            )
            for item in row["messages"]
        ]
        # Simulate step-by-step rolling compression across turns 1..15.
        rolling_history: list[ChatMessage] = []
        rolling_summary = ""
        user_turns_seen = 0
        for msg in messages:
            rolling_history.append(msg)
            if msg.role is MessageRole.USER:
                user_turns_seen += 1
            elif user_turns_seen > summary_threshold_turns:
                res = summarizer.summarize(rolling_history, previous_summary=rolling_summary)
                rolling_history = res.recent_messages
                rolling_summary = res.summary

        # Final turn evaluation: compare uncompressed full 15-turn prompt vs compressed prompt.
        raw_dicts = [{"role": m.role.value, "content": m.content} for m in messages]
        raw_tokens = estimate_messages_tokens(raw_dicts)

        compressed_dicts = [
            {"role": "system", "content": "你是医疗科普助手。\n" + rolling_summary},
            *[{"role": m.role.value, "content": m.content} for m in rolling_history],
        ]
        compressed_tokens = estimate_messages_tokens(compressed_dicts)

        total_raw_tokens += raw_tokens
        total_compressed_tokens += compressed_tokens

        # Check critical clinical fact recall in (summary + recent verbatim window).
        visible_text = rolling_summary + "\n" + "\n".join(m.content for m in rolling_history)
        required = list(row["required_facts"])
        missing = [fact for fact in required if fact not in visible_text]
        total_facts += len(required)
        recalled_facts += len(required) - len(missing)

        # Verify 2048-window + max_tokens=512 produces 0 overflows with 4 RAG blocks attached.
        def _build(kept: list[_StubHit], max_chars: int):
            ev_text = "\n".join(h.chunk.text[:max_chars] for h in kept)
            sys_prompt = "你是医疗科普助手，请严格依据证据回答。\n" + rolling_summary + "\n\n" + ev_text
            msgs = [{"role": "system", "content": sys_prompt}]
            msgs.extend({"role": m.role.value, "content": m.content} for m in rolling_history)
            ctx = _StubRAGContext(
                citations=[f"[{idx + 1}] {h.chunk.doc_id}" for idx, h in enumerate(kept)],
                retrieved_count=len(kept),
                truncation_modes=["sentence"] * len(kept),
            )
            return msgs, ctx

        overflowed = False
        fitted_input_tokens = 0
        try:
            fit = fit_evidence(
                budget,
                _build,
                stub_hits,
                initial_max_chars=450,
                requested_max_tokens=requested_max_tokens,
            )
            fitted_input_tokens = fit.stats.input_tokens
            if fitted_input_tokens + requested_max_tokens + budget.safety_margin_tokens > max_context_tokens:
                overflowed = True
        except ContextBudgetError:
            overflowed = True

        if overflowed:
            overflow_count += 1

        reduction = (raw_tokens - compressed_tokens) / raw_tokens if raw_tokens > 0 else 0.0
        per_dialogue.append(
            {
                "id": row["id"],
                "domain": row["domain"],
                "turns": sum(1 for m in messages if m.role is MessageRole.USER),
                "raw_tokens": raw_tokens,
                "compressed_tokens": compressed_tokens,
                "token_reduction": round(reduction, 4),
                "facts_recalled": len(required) - len(missing),
                "facts_total": len(required),
                "missing_facts": missing,
                "fitted_input_tokens_with_rag": fitted_input_tokens,
                "overflowed": overflowed,
            }
        )

    avg_reduction = (
        (total_raw_tokens - total_compressed_tokens) / total_raw_tokens
        if total_raw_tokens > 0
        else 0.0
    )
    fact_recall = recalled_facts / total_facts if total_facts > 0 else 1.0
    passed = avg_reduction >= 0.35 and fact_recall >= 0.95 and overflow_count == 0
    return {
        "dataset": str(dataset_path.name),
        "dialogue_count": len(dialogues),
        "total_raw_tokens": total_raw_tokens,
        "total_compressed_tokens": total_compressed_tokens,
        "token_reduction": round(avg_reduction, 4),
        "facts_recalled": recalled_facts,
        "facts_total": total_facts,
        "fact_recall": round(fact_recall, 4),
        "overflow_count": overflow_count,
        "thresholds": {
            "min_token_reduction": 0.35,
            "min_fact_recall": 0.95,
            "max_overflow_count": 0,
        },
        "passed": passed,
        "per_dialogue": per_dialogue,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Ticket P0 context compression.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args(argv)
    report = evaluate_dataset(args.dataset)
    summary = {k: v for k, v in report.items() if k != "per_dialogue"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
