from __future__ import annotations

import inspect
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import agent.session_store as session_store_module
from agent.schemas import ChatMessage, MessageRole
from agent.session_store import InMemorySessionStore


def message(content: str, role: MessageRole = MessageRole.USER) -> ChatMessage:
    return ChatMessage(role, content)


class InitializationAndValidationTests(unittest.TestCase):
    def test_01_default_max_messages(self) -> None:
        self.assertEqual(InMemorySessionStore().max_messages, 20)

    def test_02_custom_max_messages(self) -> None:
        self.assertEqual(InMemorySessionStore(8).max_messages, 8)

    def test_03_zero_max_messages_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InMemorySessionStore(0)

    def test_04_negative_max_messages_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InMemorySessionStore(-1)

    def test_05_non_integer_max_messages_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            InMemorySessionStore(2.5)  # type: ignore[arg-type]

    def test_06_bool_max_messages_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            InMemorySessionStore(True)

    def test_07_empty_user_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InMemorySessionStore().get_messages("", "session")

    def test_08_whitespace_user_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InMemorySessionStore().get_messages("   ", "session")

    def test_09_empty_session_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InMemorySessionStore().get_messages("user", "")

    def test_10_whitespace_session_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InMemorySessionStore().get_messages("user", "   ")

    def test_11_non_chat_message_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            InMemorySessionStore().append_message("user", "session", "message")  # type: ignore[arg-type]


class BasicMessageOperationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemorySessionStore()

    def test_12_new_session_returns_empty_list(self) -> None:
        self.assertEqual(self.store.get_messages("user", "session"), [])

    def test_13_appended_message_can_be_read(self) -> None:
        self.store.append_message("user", "session", message("hello"))
        self.assertEqual(self.store.get_messages("user", "session"), [message("hello")])

    def test_14_message_order_is_preserved(self) -> None:
        self.store.append_message("user", "session", message("first"))
        self.store.append_message("user", "session", message("second", MessageRole.ASSISTANT))
        self.assertEqual(
            [item.content for item in self.store.get_messages("user", "session")],
            ["first", "second"],
        )

    def test_15_message_count(self) -> None:
        self.store.append_message("user", "session", message("one"))
        self.store.append_message("user", "session", message("two"))
        self.assertEqual(self.store.message_count("user", "session"), 2)

    def test_16_session_exists_for_missing_session(self) -> None:
        self.assertFalse(self.store.session_exists("user", "missing"))

    def test_17_querying_missing_session_does_not_create_it(self) -> None:
        self.store.get_messages("user", "missing")
        self.store.message_count("user", "missing")
        self.assertFalse(self.store.session_exists("user", "missing"))

    def test_18_session_exists_after_append(self) -> None:
        self.store.append_message("user", "session", message("hello"))
        self.assertTrue(self.store.session_exists("user", "session"))


class IsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemorySessionStore()

    def test_19_users_are_isolated(self) -> None:
        self.store.append_message("user-a", "session", message("a"))
        self.assertEqual(self.store.get_messages("user-b", "session"), [])

    def test_20_sessions_are_isolated_for_same_user(self) -> None:
        self.store.append_message("user", "one", message("one"))
        self.assertEqual(self.store.get_messages("user", "two"), [])

    def test_21_colons_in_ids_do_not_collide(self) -> None:
        self.store.append_message("a:b", "c", message("first"))
        self.store.append_message("a", "b:c", message("second"))
        self.assertEqual(self.store.get_messages("a:b", "c")[0].content, "first")
        self.assertEqual(self.store.get_messages("a", "b:c")[0].content, "second")

    def test_22_clear_session_does_not_affect_sibling_session(self) -> None:
        self.store.append_message("user", "one", message("one"))
        self.store.append_message("user", "two", message("two"))
        self.store.clear_session("user", "one")
        self.assertEqual(self.store.get_messages("user", "two")[0].content, "two")

    def test_23_clear_user_does_not_affect_other_user(self) -> None:
        self.store.append_message("user-a", "session", message("a"))
        self.store.append_message("user-b", "session", message("b"))
        self.store.clear_user("user-a")
        self.assertEqual(self.store.get_messages("user-b", "session")[0].content, "b")


class WindowTrimmingTests(unittest.TestCase):
    def test_24_messages_within_limit_are_retained(self) -> None:
        store = InMemorySessionStore(3)
        for value in ("one", "two", "three"):
            store.append_message("user", "session", message(value))
        self.assertEqual(store.message_count("user", "session"), 3)

    def test_25_oldest_message_is_removed_over_limit(self) -> None:
        store = InMemorySessionStore(2)
        for value in ("one", "two", "three"):
            store.append_message("user", "session", message(value))
        self.assertNotIn("one", [item.content for item in store.get_messages("user", "session")])

    def test_26_trimmed_messages_keep_order(self) -> None:
        store = InMemorySessionStore(3)
        for value in ("one", "two", "three", "four", "five"):
            store.append_message("user", "session", message(value))
        self.assertEqual(
            [item.content for item in store.get_messages("user", "session")],
            ["three", "four", "five"],
        )

    def test_27_limit_one_keeps_only_latest_message(self) -> None:
        store = InMemorySessionStore(1)
        store.append_message("user", "session", message("old"))
        store.append_message("user", "session", message("latest"))
        self.assertEqual(store.get_messages("user", "session"), [message("latest")])

    def test_28_sessions_trim_independently(self) -> None:
        store = InMemorySessionStore(2)
        for value in ("a1", "a2", "a3"):
            store.append_message("user", "a", message(value))
        store.append_message("user", "b", message("b1"))
        self.assertEqual(store.message_count("user", "a"), 2)
        self.assertEqual(store.message_count("user", "b"), 1)


class CopyProtectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemorySessionStore()

    def test_29_mutating_original_message_does_not_change_store(self) -> None:
        original = message("original")
        self.store.append_message("user", "session", original)
        original.content = "changed"
        self.assertEqual(self.store.get_messages("user", "session")[0].content, "original")

    def test_30_mutating_returned_list_does_not_change_store(self) -> None:
        self.store.append_message("user", "session", message("stored"))
        returned = self.store.get_messages("user", "session")
        returned.append(message("external"))
        self.assertEqual(self.store.message_count("user", "session"), 1)

    def test_31_mutating_returned_message_does_not_change_store(self) -> None:
        self.store.append_message("user", "session", message("stored"))
        returned = self.store.get_messages("user", "session")
        returned[0].content = "changed"
        self.assertEqual(self.store.get_messages("user", "session")[0].content, "stored")

    def test_32_get_messages_returns_distinct_lists(self) -> None:
        self.store.append_message("user", "session", message("stored"))
        self.assertIsNot(
            self.store.get_messages("user", "session"),
            self.store.get_messages("user", "session"),
        )

    def test_33_sessions_do_not_share_internal_lists(self) -> None:
        self.store.append_message("user", "one", message("one"))
        self.store.append_message("user", "two", message("two"))
        self.assertIsNot(
            self.store._sessions[("user", "one")],
            self.store._sessions[("user", "two")],
        )


class ClearingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemorySessionStore()

    def test_34_clear_existing_session_returns_true(self) -> None:
        self.store.append_message("user", "session", message("stored"))
        self.assertTrue(self.store.clear_session("user", "session"))

    def test_35_clear_missing_session_returns_false(self) -> None:
        self.assertFalse(self.store.clear_session("user", "missing"))

    def test_36_clear_user_returns_removed_session_count(self) -> None:
        self.store.append_message("user", "one", message("one"))
        self.store.append_message("user", "two", message("two"))
        self.store.append_message("other", "one", message("other"))
        self.assertEqual(self.store.clear_user("user"), 2)

    def test_37_clear_missing_user_returns_zero(self) -> None:
        self.assertEqual(self.store.clear_user("missing"), 0)

    def test_38_clear_all_returns_previous_session_count(self) -> None:
        self.store.append_message("user", "one", message("one"))
        self.store.append_message("user", "two", message("two"))
        self.assertEqual(self.store.clear_all(), 2)

    def test_39_clear_all_removes_every_session(self) -> None:
        self.store.append_message("user-a", "one", message("one"))
        self.store.append_message("user-b", "two", message("two"))
        self.store.clear_all()
        self.assertFalse(self.store.session_exists("user-a", "one"))
        self.assertFalse(self.store.session_exists("user-b", "two"))

    def test_40_session_can_be_recreated_after_clear(self) -> None:
        self.store.append_message("user", "session", message("old"))
        self.store.clear_session("user", "session")
        self.store.append_message("user", "session", message("new"))
        self.assertEqual(self.store.get_messages("user", "session"), [message("new")])


class BoundaryAndConcurrencyTests(unittest.TestCase):
    def test_41_store_creates_no_business_state_file(self) -> None:
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            os.chdir(temp)
            try:
                before = set(Path(temp).iterdir())
                store = InMemorySessionStore()
                store.append_message("user", "session", message("stored"))
                store.get_messages("user", "session")
                store.clear_all()
                after = set(Path(temp).iterdir())
            finally:
                os.chdir(previous)
        self.assertEqual(before, after)

    def test_42_store_has_no_persistence_or_memory_methods(self) -> None:
        for name in ("save", "load", "remember", "recall", "export_history"):
            self.assertFalse(hasattr(InMemorySessionStore, name))

    def test_43_read_operations_do_not_create_sessions(self) -> None:
        store = InMemorySessionStore()
        store.get_messages("user", "session")
        store.message_count("user", "session")
        store.session_exists("user", "session")
        self.assertEqual(store._sessions, {})

    def test_44_store_does_not_depend_on_model_client(self) -> None:
        source = inspect.getsource(session_store_module)
        self.assertNotIn("model_client", source)
        self.assertNotIn("ModelClient", source)

    def test_45_store_does_not_read_environment_or_training_config(self) -> None:
        source = inspect.getsource(session_store_module)
        for forbidden in ("os.environ", "getenv", "llama_facroty_configs", "checkpoint", "lora"):
            self.assertNotIn(forbidden, source.lower())

    def test_46_threads_can_append_to_same_session(self) -> None:
        store = InMemorySessionStore(100)
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(store.append_message, "user", "session", message(f"m-{index}"))
                for index in range(80)
            ]
            for future in futures:
                future.result()
        self.assertEqual(store.message_count("user", "session"), 80)

    def test_47_concurrent_message_count_respects_limit(self) -> None:
        store = InMemorySessionStore(20)
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(store.append_message, "user", "session", message(f"m-{index}"))
                for index in range(100)
            ]
            for future in futures:
                future.result()
        self.assertLessEqual(store.message_count("user", "session"), 20)

    def test_48_threads_on_different_sessions_do_not_mix_messages(self) -> None:
        store = InMemorySessionStore(50)
        session_ids = ("one", "two", "three", "four")
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(
                    store.append_message,
                    "user",
                    session_id,
                    message(f"{session_id}-{index}"),
                )
                for session_id in session_ids
                for index in range(20)
            ]
            for future in futures:
                future.result()
        for session_id in session_ids:
            contents = [item.content for item in store.get_messages("user", session_id)]
            self.assertEqual(len(contents), 20)
            self.assertTrue(all(item.startswith(f"{session_id}-") for item in contents))


if __name__ == "__main__":
    unittest.main()
