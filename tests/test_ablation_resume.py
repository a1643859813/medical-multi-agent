import json
import tempfile
import unittest
from pathlib import Path


class AblationResumeTests(unittest.TestCase):
    def test_only_complete_matching_records_are_resumed(self):
        from evaluation.ablation.storage import JsonlResultStore

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text(
                json.dumps({"schema_version": 1, "fingerprint": "good", "key": "a", "status": "completed"}) + "\n"
                + json.dumps({"schema_version": 1, "fingerprint": "other", "key": "b", "status": "completed"}) + "\n"
                + "{broken",
                encoding="utf-8",
            )
            store = JsonlResultStore(path)
            self.assertEqual(store.completed_keys("good"), {"a"})

    def test_append_is_immediately_readable(self):
        from evaluation.ablation.storage import JsonlResultStore

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            JsonlResultStore(path).append({"key": "x", "status": "completed"})
            self.assertIn('"key":"x"', path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
