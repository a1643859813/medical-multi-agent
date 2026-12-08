"""Integration tests for orchestrator-level conversation summary wiring.

These verify the summary path added to ``MedicalAgentOrchestrator`` connects
``ConversationSummarizer`` to the memory service's ``get_summary`` /
``upsert_summary`` (which enforce the opt-in consent gate). No real LLM is
invoked; the summarizer's deterministic extractive fallback is used.
"""

from __future__ import annotations

import unittest

from agent.memory import ConversationSummarizer, MemoryService
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import ChatMessage, MessageRole
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from agent.model_client import MockModelClient, ModelReply
from agent.stage_trace import StageTraceCollector


def msg(content: str, role: MessageRole = MessageRole.USER) -> ChatMessage:
    return ChatMessage(role, content)


class _FakeTrace:
    """Minimal stand-in for TraceInfo so _summarize_history can record events."""

    def __init__(self):
        self.events = []

    def add_event(self, name):
        self.events.append(name)


def _make_orchestrator(memory_service=None, summarizer=None, threshold=None):
    model = MockModelClient(ModelReply(content="ok"))
    return MedicalAgentOrchestrator(
        router=RuleBasedMedicalRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(max_messages=20),
        medical_qa_skill=MedicalQASkill(model),
        memory_service=memory_service,
        summarizer=summarizer,
        summary_threshold_turns=threshold,
    )


class SummaryIntegrationTests(unittest.TestCase):
    def test_no_summarizer_is_noop(self):
        svc = MemoryService()
        orch = _make_orchestrator(memory_service=svc)
        history = [msg("u1"), msg("a1", MessageRole.ASSISTANT), msg("u2")]
        result = orch._summarize_history("u", "s", history, _FakeTrace())
        self.assertIsNone(result)
        # history untouched when summarizer is absent
        self.assertEqual(len(history), 3)

    def test_below_threshold_does_not_summarize(self):
        svc = MemoryService()
        svc.update_consent("u", memory_enabled=True)
        orch = _make_orchestrator(
            memory_service=svc,
            summarizer=ConversationSummarizer(recent_turns=1),
            threshold=5,
        )
        history = [msg("u1"), msg("a1", MessageRole.ASSISTANT), msg("u2")]
        result = orch._summarize_history("u", "s", history, _FakeTrace())
        self.assertIsNone(result)
        self.assertEqual(len(history), 3)

    def test_above_threshold_summarizes_and_persists(self):
        svc = MemoryService()
        svc.update_consent("u", memory_enabled=True)
        orch = _make_orchestrator(
            memory_service=svc,
            summarizer=ConversationSummarizer(recent_turns=1),
            threshold=1,
        )
        history = [
            msg("u1"), msg("a1", MessageRole.ASSISTANT),
            msg("u2"), msg("a2", MessageRole.ASSISTANT),
        ]
        result = orch._summarize_history("u", "s", history, _FakeTrace())
        self.assertIsNotNone(result)
        # recent_turns=1 keeps only the last user turn (and interleaved reply)
        self.assertEqual([m.content for m in history], ["u2", "a2"])
        # summary persisted through the consent-gated service
        stored = svc.get_summary("u", "s")
        self.assertIsNotNone(stored)
        self.assertIn("u1", stored["summary"])

    def test_unauthorized_user_does_not_persist_summary(self):
        svc = MemoryService()  # default opt-in: user has NOT consented
        orch = _make_orchestrator(
            memory_service=svc,
            summarizer=ConversationSummarizer(recent_turns=1),
            threshold=1,
        )
        history = [
            msg("u1"), msg("a1", MessageRole.ASSISTANT),
            msg("u2"), msg("a2", MessageRole.ASSISTANT),
        ]
        # The summarizer still trims history, but upsert_summary is gated and
        # returns None, so nothing is persisted.
        orch._summarize_history("u", "s", history, _FakeTrace())
        self.assertIsNone(svc.get_summary("u", "s"))


if __name__ == "__main__":
    unittest.main()
