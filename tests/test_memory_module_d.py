"""Module D: Memory & context management tests.

Covers: persistent session store, conversation summarizer + token budget,
independent summary storage, consolidation, TTL, authorization, isolation,
and database degradation. No real LLM is invoked anywhere — summary and
consolidation generators are injected as deterministic mocks.
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.memory import (
    Consolidator,
    ConversationSummarizer,
    MemoryCandidate,
    MemoryRecord,
    MemoryService,
    MemoryStatus,
    MemoryType,
    SQLiteMemoryStore,
    SourceType,
    Sensitivity,
)
from agent.schemas import ChatMessage, MessageRole
from agent.sqlite_session_store import SQLiteSessionStore


def msg(content: str, role: MessageRole = MessageRole.USER) -> ChatMessage:
    return ChatMessage(role, content)


def iso(days_from_now: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days_from_now)).isoformat()


# --------------------------------------------------------------------------- #
# Task 1: SQLiteSessionStore persistence
# --------------------------------------------------------------------------- #
class SQLiteSessionStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = str(Path(self._tmp.name) / "sessions.db")
        self._stores: list[SQLiteSessionStore] = []
        self.addCleanup(self._close_stores)

    def _close_stores(self) -> None:
        for store in self._stores:
            try:
                store.close()
            except Exception:
                pass

    def _store(self, **kwargs) -> SQLiteSessionStore:
        store = SQLiteSessionStore(self.path, **kwargs)
        self._stores.append(store)
        return store

    def test_persist_across_reopen(self) -> None:
        store = self._store()
        store.append_message("u", "s", msg("hello"))
        store.close()
        reopened = self._store()
        self.assertEqual([m.content for m in reopened.get_messages("u", "s")], ["hello"])

    def test_user_and_session_isolation(self) -> None:
        store = self._store()
        store.append_message("a", "s", msg("A"))
        store.append_message("b", "s", msg("B"))
        store.append_message("a", "t", msg("other"))
        self.assertEqual([m.content for m in store.get_messages("b", "s")], ["B"])
        self.assertEqual([m.content for m in store.get_messages("a", "s")], ["A"])

    def test_clear_session_and_confirm_unreadable(self) -> None:
        store = self._store()
        store.append_message("u", "s", msg("secret"))
        self.assertTrue(store.clear_session("u", "s"))
        self.assertEqual(store.get_messages("u", "s"), [])
        self.assertFalse(store.session_exists("u", "s"))

    def test_clear_user_removes_all_sessions(self) -> None:
        store = self._store()
        store.append_message("u", "one", msg("1"))
        store.append_message("u", "two", msg("2"))
        store.append_message("v", "one", msg("keep"))
        self.assertEqual(store.clear_user("u"), 2)
        self.assertEqual(store.message_count("u", "one"), 0)
        self.assertEqual(store.message_count("v", "one"), 1)

    def test_window_trimming_persisted(self) -> None:
        store = self._store(max_messages=3)
        for value in ("one", "two", "three", "four"):
            store.append_message("u", "s", msg(value))
        self.assertEqual(
            [m.content for m in store.get_messages("u", "s")],
            ["two", "three", "four"],
        )

    def test_retention_cleanup(self) -> None:
        store = self._store(retention_days=1)
        store.append_message("u", "s", msg("old"))
        threshold = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        store._db.execute(
            "UPDATE session_messages SET created_at=? WHERE user_id=? AND session_id=?",
            (threshold, "u", "s"),
        )
        store._db.commit()
        removed = store.cleanup_expired()
        self.assertEqual(removed, 1)
        self.assertEqual(store.get_messages("u", "s"), [])

    def test_no_retention_is_noop(self) -> None:
        store = self._store()
        store.append_message("u", "s", msg("x"))
        self.assertEqual(store.cleanup_expired(), 0)


# --------------------------------------------------------------------------- #
# Task 2: ConversationSummarizer + token budget
# --------------------------------------------------------------------------- #
class SummarizerTests(unittest.TestCase):
    def _mock_generator(self, previous: str):
        def gen(messages, previous_summary):
            texts = [m.content for m in messages if m.role is MessageRole.USER]
            return previous_summary + "||" + ";".join(texts)
        return gen

    def test_recent_turns_kept_verbatim(self) -> None:
        summ = ConversationSummarizer(recent_turns=2)
        msgs = [msg(f"u{i}") for i in range(6)]
        result = summ.summarize(msgs)
        # last two user turns kept, older four folded into summary
        self.assertEqual([m.content for m in result.recent_messages], ["u4", "u5"])
        self.assertEqual(result.compressed_turn_count, 4)
        self.assertIn("u0", result.summary)

    def test_summary_rolls_with_previous(self) -> None:
        summ = ConversationSummarizer(
            generator=self._mock_generator("prev"), recent_turns=1
        )
        msgs = [msg("a"), msg("b"), msg("c")]
        result = summ.summarize(msgs, previous_summary="prev")
        self.assertTrue(result.summary.startswith("prev"))
        self.assertIn("a", result.summary)
        self.assertIn("b", result.summary)
        self.assertEqual([m.content for m in result.recent_messages], ["c"])

    def test_token_budget_drops_oldest(self) -> None:
        summ = ConversationSummarizer(recent_turns=10, max_tokens=10)
        msgs = [msg("x" * 100) for _ in range(5)]
        result = summ.summarize(msgs)
        # A single 100-char message is ~25 tokens and cannot be split further,
        # so the budget keeps only the most recent message.
        self.assertEqual(len(result.recent_messages), 1)
        self.assertEqual(result.recent_messages[0].content, "x" * 100)

    def test_empty_messages(self) -> None:
        summ = ConversationSummarizer(recent_turns=2)
        result = summ.summarize([])
        self.assertEqual(result.recent_messages, [])
        self.assertEqual(result.summary, "")
        self.assertEqual(result.total_turns, 0)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ConversationSummarizer(recent_turns=-1)
        with self.assertRaises(ValueError):
            ConversationSummarizer(max_tokens=0)


# --------------------------------------------------------------------------- #
# Task 3: independent conversation_summaries storage
# --------------------------------------------------------------------------- #
class SummaryStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteMemoryStore(":memory:")

    def test_crud_and_isolation(self) -> None:
        self.assertIsNone(self.store.get_summary("u", "s"))
        self.store.upsert_summary("u", "s", "summary one", compressed_turn_count=3)
        got = self.store.get_summary("u", "s")
        self.assertEqual(got["summary"], "summary one")
        self.assertEqual(got["compressed_turn_count"], 3)
        # update rolls
        self.store.upsert_summary("u", "s", "summary two", compressed_turn_count=5)
        self.assertEqual(self.store.get_summary("u", "s")["summary"], "summary two")
        # other user/session isolated
        self.assertIsNone(self.store.get_summary("v", "s"))
        self.assertIsNone(self.store.get_summary("u", "t"))
        # delete
        self.assertTrue(self.store.delete_summary("u", "s"))
        self.assertIsNone(self.store.get_summary("u", "s"))

    def test_delete_summaries_for_user(self) -> None:
        self.store.upsert_summary("u", "s1", "a")
        self.store.upsert_summary("u", "s2", "b")
        self.store.upsert_summary("v", "s1", "c")
        self.assertEqual(self.store.delete_summaries_for_user("u"), 2)
        self.assertIsNone(self.store.get_summary("u", "s1"))
        self.assertIsNotNone(self.store.get_summary("v", "s1"))


# --------------------------------------------------------------------------- #
# Task 4: Consolidator
# --------------------------------------------------------------------------- #
class ConsolidatorTests(unittest.TestCase):
    def _episode(self, value: str, mid: str = "m1"):
        from agent.memory import MemoryRecord, MemoryStatus
        return MemoryRecord(
            memory_id=mid, user_id="u", memory_type=MemoryType.EPISODIC,
            key="k", value=value, status=MemoryStatus.ACTIVE,
            source_type=SourceType.USER_CONFIRMED_EPISODE,
            sensitivity=Sensitivity.MEDIUM,
        )

    def test_generate_aggregates_episodes(self) -> None:
        c = Consolidator()
        episodes = [self._episode("want to lose weight", "a"), self._episode("sleep better", "b")]
        cand = c.generate(episodes)
        self.assertEqual(cand.memory_type, MemoryType.GOAL)
        self.assertIn("lose weight", cand.value)
        self.assertEqual(cand.source_episode_ids, ("a", "b"))

    def test_generate_empty_returns_none(self) -> None:
        self.assertIsNone(Consolidator().generate([]))

    def test_to_memory_candidate_pins_user_confirmed_source(self) -> None:
        c = Consolidator()
        cand = c.generate([self._episode("x")])
        mc = c.to_memory_candidate(cand)
        self.assertEqual(mc.source_type, SourceType.USER_CONFIRMED_EPISODE)

    def test_consolidate_respects_policy(self) -> None:
        svc = MemoryService(config={"enable_consolidation": True})
        svc.update_consent("u", memory_enabled=True, allow_goals=True)
        episodes = [self._episode("goal text")]
        record, status = svc.consolidate_episodes("u", episodes)
        self.assertEqual(status, "ok")
        self.assertIsNotNone(record)

    def test_consolidate_disabled_by_default(self) -> None:
        svc = MemoryService()
        record, status = svc.consolidate_episodes("u", [self._episode("x")])
        self.assertIsNone(record)
        self.assertIsNone(status)


# --------------------------------------------------------------------------- #
# Task 5: TTL defaults
# --------------------------------------------------------------------------- #
class TTLTests(unittest.TestCase):
    def _cand(self, mtype, value="v"):
        return MemoryCandidate(mtype, "k", value, SourceType.USER_REPORTED)

    def test_health_context_gets_365_day_ttl(self) -> None:
        store = SQLiteMemoryStore(":memory:")
        store.update_consent("u", memory_enabled=True, allow_health_context=True)
        rec = store.create("u", self._cand(MemoryType.HEALTH_CONTEXT))
        self.assertIsNotNone(rec.expires_at)
        expiry = datetime.fromisoformat(rec.expires_at)
        created = datetime.fromisoformat(rec.created_at)
        self.assertAlmostEqual((expiry - created).days, 365, delta=1)

    def test_episodic_gets_180_day_ttl(self) -> None:
        store = SQLiteMemoryStore(":memory:")
        store.update_consent("u", memory_enabled=True, allow_episodes=True)
        rec = store.create("u", self._cand(MemoryType.EPISODIC))
        expiry = datetime.fromisoformat(rec.expires_at)
        created = datetime.fromisoformat(rec.created_at)
        self.assertAlmostEqual((expiry - created).days, 180, delta=1)

    def test_profile_has_no_ttl(self) -> None:
        store = SQLiteMemoryStore(":memory:")
        store.update_consent("u", memory_enabled=True, allow_profile=True)
        rec = store.create(
            "u", MemoryCandidate(MemoryType.PROFILE, "k", "v", SourceType.USER_PREFERENCE)
        )
        self.assertIsNone(rec.expires_at)

    def test_explicit_expiry_not_overridden(self) -> None:
        store = SQLiteMemoryStore(":memory:")
        store.update_consent("u", memory_enabled=True, allow_health_context=True)
        rec = store.create(
            "u", MemoryCandidate(MemoryType.HEALTH_CONTEXT, "k", "v",
                                 SourceType.USER_REPORTED, expires_at="2029-01-01T00:00:00+00:00")
        )
        self.assertEqual(rec.expires_at, "2029-01-01T00:00:00+00:00")


# --------------------------------------------------------------------------- #
# Task 6: authorization & safety
# --------------------------------------------------------------------------- #
class AuthorizationSafetyTests(unittest.TestCase):
    def test_write_rejected_when_memory_disabled(self) -> None:
        svc = MemoryService()
        svc.disable_memory("u")
        _, status = svc.manager.write_candidate(
            "u", MemoryCandidate(MemoryType.PROFILE, "k", "v", SourceType.USER_PREFERENCE)
        )
        self.assertEqual(status, "memory_disabled")

    def test_default_consent_is_opt_in(self) -> None:
        # A brand-new user must NOT be authorized until they explicitly opt in.
        svc = MemoryService()
        consent = svc.get_consent("never-seen-user")
        self.assertFalse(consent.memory_enabled)
        self.assertFalse(consent.allow_profile)
        self.assertFalse(consent.allow_health_context)
        self.assertFalse(consent.allow_goals)
        self.assertFalse(consent.allow_episodes)

    def test_write_rejected_for_user_without_consent(self) -> None:
        svc = MemoryService()
        _, status = svc.manager.write_candidate(
            "u", MemoryCandidate(MemoryType.PROFILE, "k", "v", SourceType.USER_PREFERENCE)
        )
        self.assertEqual(status, "memory_disabled")

    def test_opt_in_flag_cannot_be_disabled(self) -> None:
        from agent.memory.service import MemoryService as _Svc
        with self.assertRaises(ValueError):
            _Svc(config={"write_requires_explicit_opt_in": False})

    def test_health_context_requires_user_reported(self) -> None:
        svc = MemoryService()
        svc.update_consent("u", memory_enabled=True, allow_health_context=True)
        _, status = svc.manager.write_candidate(
            "u", MemoryCandidate(MemoryType.HEALTH_CONTEXT, "k", "v", SourceType.USER_PREFERENCE)
        )
        self.assertEqual(status, "health_context_requires_user_reported")

    def test_forbidden_source_rejected(self) -> None:
        svc = MemoryService()
        svc.update_consent("u", memory_enabled=True, allow_profile=True)
        from agent.memory import SourceType
        # a non-user source must be rejected
        with self.assertRaises(ValueError):
            SourceType("model_inferred")
        _, status = svc.manager.write_candidate(
            "u", MemoryCandidate(MemoryType.PROFILE, "k", "v", SourceType.USER_GOAL)
        )
        # USER_GOAL is a legitimate source enum, so it passes source check
        self.assertEqual(status, "ok")

    def test_context_notice_no_longer_mojibake(self) -> None:
        from agent.memory.context import CONTEXT_NOTICE
        self.assertNotIn("?", CONTEXT_NOTICE)
        self.assertIn("授权", CONTEXT_NOTICE)


# --------------------------------------------------------------------------- #
# Task 7: opt-in authorization gate covers ALL indirect paths
# --------------------------------------------------------------------------- #
class OptInIndirectPathTests(unittest.TestCase):
    """Verify every indirect read/write path respects the opt-in consent gate.

    These are the paths that bypass ``MemoryManager.write_candidate`` (the only
    path already gated by :class:`MemoryPolicy`): summary upsert/read, memory
    retrieval/build_context, and consolidation. All must reject when the user
    has not explicitly granted consent.
    """

    def test_upsert_summary_rejected_without_consent(self) -> None:
        svc = MemoryService()
        result = svc.upsert_summary("u", "s", "sensitive summary", 3)
        self.assertIsNone(result)
        self.assertIsNone(svc.get_summary("u", "s"))

    def test_upsert_summary_allowed_after_consent(self) -> None:
        svc = MemoryService()
        svc.update_consent("u", memory_enabled=True)
        result = svc.upsert_summary("u", "s", "summary", 1)
        self.assertIsNotNone(result)
        self.assertEqual(result["summary"], "summary")

    def test_get_summary_rejected_without_consent(self) -> None:
        svc = MemoryService()
        # Write while authorized, then revoke; reading must be blocked.
        svc.update_consent("u", memory_enabled=True)
        svc.upsert_summary("u", "s", "secret", 1)
        svc.disable_memory("u")
        self.assertIsNone(svc.get_summary("u", "s"))

    def test_consolidation_persist_rejected_without_consent(self) -> None:
        svc = MemoryService(config={"enable_consolidation": True})
        episodes = [
            MemoryRecord(
                memory_id="a", user_id="u", memory_type=MemoryType.EPISODIC,
                key="k", value="want to lose weight", status=MemoryStatus.ACTIVE,
                source_type=SourceType.USER_CONFIRMED_EPISODE,
                sensitivity=Sensitivity.MEDIUM,
            )
        ]
        record, status = svc.consolidate_episodes("u", episodes)
        self.assertIsNone(record)
        self.assertIsNotNone(status)
        self.assertEqual(status, "memory_disabled")

    def test_consolidation_persist_allowed_after_consent(self) -> None:
        svc = MemoryService(config={"enable_consolidation": True})
        svc.update_consent("u", memory_enabled=True, allow_goals=True)
        episodes = [
            MemoryRecord(
                memory_id="a", user_id="u", memory_type=MemoryType.EPISODIC,
                key="k", value="want to lose weight", status=MemoryStatus.ACTIVE,
                source_type=SourceType.USER_CONFIRMED_EPISODE,
                sensitivity=Sensitivity.MEDIUM,
            )
        ]
        record, status = svc.consolidate_episodes("u", episodes)
        self.assertEqual(status, "ok")
        self.assertIsNotNone(record)

    def test_retrieval_blocked_without_consent(self) -> None:
        svc = MemoryService()
        svc.update_consent("u", memory_enabled=True, allow_profile=True)
        svc.manager.write_candidate(
            "u", MemoryCandidate(MemoryType.PROFILE, "p", "pref", SourceType.USER_PREFERENCE)
        )
        svc.disable_memory("u")
        self.assertEqual(svc.retrieve_for_agent("u", "health_consultation", "pref"), [])
        self.assertEqual(svc.build_context("u", "health_consultation", "pref"), "")

    def test_retrieval_returns_after_consent(self) -> None:
        svc = MemoryService()
        svc.update_consent("u", memory_enabled=True, allow_profile=True)
        svc.manager.write_candidate(
            "u", MemoryCandidate(MemoryType.PROFILE, "p", "pref", SourceType.USER_PREFERENCE)
        )
        self.assertEqual(len(svc.retrieve_for_agent("u", "health_consultation", "pref")), 1)

    def test_revoke_consent_blocks_read_and_write(self) -> None:
        svc = MemoryService()
        svc.update_consent("u", memory_enabled=True, allow_profile=True)
        svc.manager.write_candidate(
            "u", MemoryCandidate(MemoryType.PROFILE, "p", "pref", SourceType.USER_PREFERENCE)
        )
        # Revoke: existing data stays, but both read and write are blocked.
        svc.disable_memory("u")
        self.assertEqual(svc.retrieve_for_agent("u", "health_consultation", "pref"), [])
        _, status = svc.manager.write_candidate(
            "u", MemoryCandidate(MemoryType.PROFILE, "p2", "v", SourceType.USER_PREFERENCE)
        )
        self.assertEqual(status, "memory_disabled")
        # Re-authorize restores access to previously stored data.
        svc.update_consent("u", memory_enabled=True, allow_profile=True)
        self.assertEqual(len(svc.retrieve_for_agent("u", "health_consultation", "pref")), 1)


# --------------------------------------------------------------------------- #
# Task 6: DB degradation (safe fallback)
# --------------------------------------------------------------------------- #
class DegradationTests(unittest.TestCase):
    def test_process_write_intent_raises_but_is_catchable(self) -> None:
        # The store raising on a closed DB is the expected contract; the
        # orchestrator already wraps memory calls in try/except. Verify the
        # failure is a normal exception (catchable), not a process crash.
        store = SQLiteMemoryStore(":memory:")
        svc = MemoryService(store=store)
        svc.update_consent("u", memory_enabled=True, allow_profile=True)
        store.close()
        with self.assertRaises(Exception):
            svc.process_write_intent("u", "请记住偏好简洁")

    def test_get_summary_raises_on_closed_db(self) -> None:
        store = SQLiteMemoryStore(":memory:")
        store.close()
        with self.assertRaises(Exception):
            store.get_summary("u", "s")


if __name__ == "__main__":
    unittest.main()
