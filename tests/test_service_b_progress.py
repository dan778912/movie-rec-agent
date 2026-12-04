import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.app.service_b.progress import PROGRESS_SCHEMA, ProgressError, ProgressStore, atomic_write


class OfflineProgressTest(unittest.TestCase):
    def identity(self, candidate="a" * 64):
        return {"schema_version": PROGRESS_SCHEMA, "candidate": candidate, "users": [1, 2]}

    def test_atomic_write_does_not_publish_partial_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "record.json"
            target.write_text("previous complete record", encoding="utf-8")
            with patch("src.app.service_b.progress.os.replace", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    atomic_write(target, {"ok": True})
            self.assertEqual(target.read_text(encoding="utf-8"), "previous complete record")
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_compatible_resume_preserves_records_and_marks_interrupted_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            first = ProgressStore(root, self.identity())
            first.commit_user({"user_id": 1, "status": "completed", "prediction": {}})
            first.set_current_user(2)
            resumed = ProgressStore(root, self.identity(), resume=True)
            self.assertEqual(set(resumed.records()), {1})
            attempts = json.loads((root / "progress_attempts.json").read_text())
            self.assertEqual(attempts[0]["outcome"], "interrupted")
            self.assertEqual(attempts[0]["current_user_id"], 2)
            resumed.finish("complete")

    def test_mismatched_resume_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            ProgressStore(root, self.identity())
            with self.assertRaisesRegex(ProgressError, "identity mismatch"):
                ProgressStore(root, self.identity("b" * 64), resume=True)

    def test_duplicate_user_commit_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ProgressStore(Path(tmp) / "run", self.identity())
            record = {"user_id": 1, "status": "failed", "failure": {"error": "x"}}
            store.commit_user(record)
            with self.assertRaisesRegex(ProgressError, "already has"):
                store.commit_user(record)
            store.finish("incomplete")

    def test_failed_user_is_terminal_and_retained_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            first = ProgressStore(root, self.identity())
            failure = {"user_id": 2, "status": "failed", "failure": {"error": "TimeoutError: call"}}
            first.commit_user(failure)
            first.finish("incomplete")
            resumed = ProgressStore(root, self.identity(), resume=True)
            self.assertEqual(resumed.records()[2]["failure"], failure["failure"])
            with self.assertRaisesRegex(ProgressError, "already has"):
                resumed.commit_user(failure)
            resumed.finish("incomplete")


if __name__ == "__main__":
    unittest.main()
