"""Unit and regression tests for Ticket P0: Context Engineering & Dynamic Compression."""

from __future__ import annotations

import os
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from agent.context_budget import (
    ContextBudget,
    ContextBudgetError,
    estimate_messages_tokens,
    estimate_text_tokens,
    fit_evidence,
    get_budget,
)
from agent.memory.summarizer import (
    ConversationSummarizer,
    extract_clinical_facts,
)
from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import ChatMessage, MessageRole
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill


@dataclass
class _FakeChunk:
    chunk_id: str
    doc_id: str
    text: str


@dataclass
class _FakeHit:
    chunk: _FakeChunk
    score: float = 0.9


@dataclass
class _FakeRAGContext:
    citations: list[str]
    retrieved_count: int
    truncation_modes: list[str]


class _FakeTrace:
    def __init__(self) -> None:
        self.events: list[str] = []

    def add_event(self, name: str) -> None:
        self.events.append(name)


class ContextBudgetHeuristicAndReserveTests(unittest.TestCase):
    def test_cjk_estimator_does_not_severely_undercount_chinese(self) -> None:
        chinese_text = "患者既往有高血压病史五年，目前规律服用氨氯地平五毫克每日一次，对青霉素过敏。"
        est = estimate_text_tokens(chinese_text)
        # 39 CJK/punct chars should estimate close to ~35-40 tokens, not ~9 tokens.
        self.assertGreaterEqual(est, 30)
        self.assertLessEqual(est, 45)
        self.assertEqual(estimate_text_tokens(""), 0)

    def test_heuristic_budget_reconciles_requested_max_tokens_512_no_2048_overflow(self) -> None:
        """Exact regression for v2_ev_007 (2048 window + max_tokens=512)."""
        budget = ContextBudget(
            tokenizer=None,
            max_context_tokens=2048,
            reserve_output_tokens=384,
            safety_margin_tokens=16,
        )
        self.assertEqual(budget.tokenizer_mode, "heuristic")
        self.assertEqual(budget.input_limit(), 1648)
        self.assertEqual(budget.input_limit(reserve_output_tokens=512), 1520)

        # Build 4 heavy Chinese evidence blocks (~450 chars each -> ~1800+ tokens total).
        hits = [
            _FakeHit(_FakeChunk(f"c{i}", f"d{i}", f"临床指南证据{i}：" + "高血压患者应规范监测血压并遵医嘱规律用药。" * 24))
            for i in range(4)
        ]

        def _build(kept: list[_FakeHit], max_chars: int):
            evidence = "\n".join(h.chunk.text[:max_chars] for h in kept)
            msgs = [
                {"role": "system", "content": "你是医疗科普助手，请严格依据证据回答。\n" + evidence},
                {"role": "user", "content": "高血压患者如何规范测量家庭血压并记录？"},
            ]
            ctx = _FakeRAGContext(
                citations=[f"[{i + 1}] {h.chunk.doc_id}" for i, h in enumerate(kept)],
                retrieved_count=len(kept),
                truncation_modes=["sentence"] * len(kept),
            )
            return msgs, ctx

        fit = fit_evidence(budget, _build, hits, initial_max_chars=450, requested_max_tokens=512)
        self.assertEqual(fit.stats.reserved_output_tokens, 512)
        self.assertLessEqual(
            fit.stats.input_tokens + 512 + budget.safety_margin_tokens,
            2048,
        )
        self.assertEqual(len(fit.rag_context.citations), len(fit.kept_hits))

    def test_get_budget_falls_back_to_heuristic_when_local_tokenizer_missing(self) -> None:
        import agent.context_budget as cb

        with patch.object(cb, "_budget_singleton", None), patch.object(
            cb, "_budget_load_attempted", False
        ), patch.object(cb, "load_tokenizer", side_effect=OSError("no local weights")), patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("CONTEXT_BUDGET_DISABLED", None)
            budget = get_budget()
            self.assertIsNotNone(budget)
            assert budget is not None
            self.assertEqual(budget.tokenizer_mode, "heuristic")

    def test_fit_evidence_raises_when_fixed_prefix_exceeds_budget(self) -> None:
        budget = ContextBudget(tokenizer=None, max_context_tokens=80, reserve_output_tokens=20, safety_margin_tokens=10)
        hits = [_FakeHit(_FakeChunk("c1", "d1", "高血压指南内容" * 20))]

        def _build(kept, max_chars):
            msgs = [
                {"role": "system", "content": "系统提示词非常长" * 20},
                {"role": "user", "content": "请问什么是高血压？"},
            ]
            return msgs, _FakeRAGContext([], len(kept), [])

        with self.assertRaises(ContextBudgetError):
            fit_evidence(budget, _build, hits)


class ClinicalFactSummarizerTests(unittest.TestCase):
    def test_extract_clinical_facts_pins_all_five_categories_across_rolling_turns(self) -> None:
        early_turns = [
            ChatMessage(MessageRole.USER, "医生你好，我68岁，有高血压病史5年，对青霉素过敏。"),
            ChatMessage(MessageRole.ASSISTANT, "好的，已了解您的基本情况。"),
            ChatMessage(MessageRole.USER, "目前每天口服氨氯地平5mg，最近在家测血压152/94mmHg。"),
            ChatMessage(MessageRole.ASSISTANT, "建议继续记录早晚血压读数。"),
        ]
        facts = extract_clinical_facts(early_turns)
        self.assertIn("allergy", facts)
        self.assertIn("chronic", facts)
        self.assertIn("medication", facts)
        self.assertIn("vitals", facts)
        self.assertIn("population", facts)
        self.assertTrue(any("青霉素过敏" in item for item in facts["allergy"]))
        self.assertTrue(any("氨氯地平" in item for item in facts["medication"]))
        self.assertTrue(any("152/94" in item for item in facts["vitals"]))

        summarizer = ConversationSummarizer(recent_turns=2, max_summary_tokens=220)
        long_history = early_turns + [
            ChatMessage(MessageRole.USER, f"第{i}轮补充问题：平时饮食控盐、散步时间和复诊检查项目需要注意什么？" + "谢谢医生耐心解答。" * 6)
            for i in range(3, 13)
        ]
        result = summarizer.summarize(long_history)
        self.assertGreater(result.tokens_before, result.tokens_after)
        self.assertGreater(result.compression_ratio, 0.35)
        self.assertLessEqual(estimate_text_tokens(result.summary), 225)
        self.assertIn("青霉素过敏", result.summary)
        self.assertIn("氨氯地平", result.summary)
        self.assertIn("152/94", result.summary)

        # Rolling step 2: pass previous_summary forward with new turns; early facts remain pinned!
        later_turns = [
            ChatMessage(MessageRole.USER, "最近睡眠不太好，半夜容易醒。"),
            ChatMessage(MessageRole.ASSISTANT, "可以记录一周的作息时间。"),
            ChatMessage(MessageRole.USER, "晚上喝温牛奶有帮助吗？"),
            ChatMessage(MessageRole.ASSISTANT, "睡前适量温热饮品通常温和。"),
            ChatMessage(MessageRole.USER, "复诊需要空腹吗？"),
        ]
        rolled = summarizer.summarize(later_turns, previous_summary=result.summary)
        self.assertIn("青霉素过敏", rolled.summary)
        self.assertIn("氨氯地平", rolled.summary)

    def test_orchestrator_summarizes_in_session_without_memory_service(self) -> None:
        model = MockModelClient(ModelReply(content="ok"))
        orch = MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=40),
            medical_qa_skill=MedicalQASkill(model),
            memory_service=None,
            summarizer=ConversationSummarizer(recent_turns=2, max_summary_tokens=220),
            summary_threshold_turns=3,
        )
        history = [
            ChatMessage(MessageRole.USER, "我有糖尿病和高血压，对头孢过敏，正在吃二甲双胍0.5g。"),
            ChatMessage(MessageRole.ASSISTANT, "收到，请继续描述。"),
            ChatMessage(MessageRole.USER, "空腹血糖7.9mmol/L。"),
            ChatMessage(MessageRole.ASSISTANT, "建议持续监测。"),
            ChatMessage(MessageRole.USER, "晚饭后散步半小时可以吗？"),
            ChatMessage(MessageRole.ASSISTANT, "一般建议餐后适度活动。"),
            ChatMessage(MessageRole.USER, "明天复诊需要带什么资料？"),
            ChatMessage(MessageRole.ASSISTANT, "带上血糖血压记录和用药清单。"),
        ]
        trace = _FakeTrace()
        summary = orch._summarize_history("u_ephemeral", "s_ephemeral", history, trace)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertIn("history_summarized", trace.events)
        self.assertIn("头孢过敏", summary)
        self.assertIn("二甲双胍", summary)
        # History trimmed in place to last 2 user turns (4 messages).
        self.assertEqual(len(history), 4)

    def test_15_turn_benchmark_meets_p0_acceptance_thresholds(self) -> None:
        from evaluation.context_compression_eval import evaluate_dataset

        report = evaluate_dataset()
        self.assertEqual(report["dialogue_count"], 10)
        self.assertGreaterEqual(report["token_reduction"], 0.35)
        self.assertGreaterEqual(report["fact_recall"], 0.95)
        self.assertEqual(report["overflow_count"], 0)
        self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
