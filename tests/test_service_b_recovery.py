"""Real subprocess recovery between controller actions, without retrying ranking."""
import re
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.agent.config import AgentConfig
from src.app.service_b.main import create_app
from src.app.service_b.model import ProcessModel, RECOVERY_POLICY
from src.app.service_b.offline import run_episode
from src.app.service_b.runtime import Resources, Timed
from tests.service_b_helpers import ScriptedModel, ScriptedRetriever, catalog


def rank_timeout_worker(connection, settings):
    """First worker times out ranking; its replacement only gets the next action."""
    marker = Path(settings["marker"])
    if marker.exists():
        time.sleep(settings.get("restart_delay", 0))
        if settings.get("restart_fails"):
            connection.send(("error", "synthetic reload failure"))
            return
    connection.send(("ready", {"device": "synthetic-subprocess"}))
    while True:
        try:
            prompt = connection.recv()
        except EOFError:
            return
        if prompt is None:
            return
        task = re.search(r'Output format: \{"action": "(\w+)"', prompt)[1]
        with Path(settings["actions"]).open("a", encoding="utf-8") as log:
            log.write(task + "\n")
        if task == "rank_candidates" and not marker.exists():
            marker.touch()
            time.sleep(20)
        connection.send(("ok", ScriptedModel().generate(prompt)))


class BetweenActionRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.adapter = self.root / "adapter"
        self.adapter.mkdir()
        for name in ("adapter_config.json", "tokenizer_config.json"):
            (self.adapter / name).write_text("{}", encoding="utf-8")
        (self.adapter / "adapter_model.safetensors").write_bytes(b"synthetic-checkpoint")

    def model(self, **changes):
        settings = {"adapter_path": str(self.adapter), "base_model": "synthetic",
                    "base_revision": "a" * 40, "seed": 0, "device": "cpu",
                    "max_input_tokens": 6144, "max_new_tokens": 1024,
                    "call_timeout_seconds": .12, "startup_timeout_seconds": 5,
                    "max_worker_restarts": 1, "marker": str(self.root / "rank-failed"),
                    "actions": str(self.root / "actions.txt"), **changes}
        model = ProcessModel(settings, worker=rank_timeout_worker)
        self.addCleanup(model.close)
        return model

    def resources(self, model, timeout=5):
        return Resources(model, ScriptedRetriever(), catalog(), AgentConfig(
            label="synthetic-recovery-test", explanation_failure_policy="template", grounding_policy="flag"),
            {"request_timeout_seconds": timeout})

    def episode(self, model, timeout=5):
        return run_episode(self.resources(model, timeout),
            {"user_id": 1, "text": "Comedy", "history_movie_ids": [1]},
            list(range(2, 52)), {}, "validation")

    def assert_ranking_not_retried(self, pred, trace, measurements, audit):
        self.assertEqual([r["movie_id"] for r in pred["recommendations"]], list(range(2, 52)))
        self.assertEqual(trace["termination_reason"], "fallback")
        self.assertEqual(trace["fallback_reason"], "model_error:rank_candidates")
        self.assertTrue(measurements["timed_out"])
        self.assertEqual(measurements["invalid_action_count"], 0)
        actions = (self.root / "actions.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(actions.count("rank_candidates"), 1)
        failures = [c for c in audit["model_call_audit"] if c["error_type"] == "TimeoutError"]
        self.assertGreaterEqual(len(failures), 1)
        self.assertIn("worker terminated", failures[0]["error_message"])
        self.assertEqual(measurements["model_call_count"], len(audit["model_call_audit"]))

    def test_offline_recovers_for_explanation_and_counts_wait_in_latency(self):
        model = self.model(restart_delay=.05)
        pred, trace, measurements, audit = self.episode(model)
        self.assert_ranking_not_retried(pred, trace, measurements, audit)
        self.assertEqual(trace["events"][-1]["source"], "model")
        actions = (self.root / "actions.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(actions.count("explain_recommendations"), 1)
        recovery = audit["model_call_audit"][-1]["worker_recovery"]
        self.assertEqual(recovery["policy"], RECOVERY_POLICY)
        self.assertEqual(recovery["status"], "recovered")
        self.assertGreater(recovery["latency_ms"], 0)
        self.assertGreaterEqual(audit["model_call_audit"][-1]["latency_ms"], recovery["latency_ms"])
        self.assertGreaterEqual(measurements["latency_ms"]["model"], recovery["latency_ms"])
        self.assertGreaterEqual(measurements["latency_ms"]["end_to_end"], recovery["latency_ms"])
        self.assertEqual(model.restart_count, 1)
        self.assertTrue(model.ready)

    def test_restart_failure_uses_labelled_metadata_explanations(self):
        model = self.model(restart_fails=True)
        pred, trace, measurements, audit = self.episode(model)
        self.assert_ranking_not_retried(pred, trace, measurements, audit)
        event = trace["events"][-1]
        self.assertEqual(event["source"], "catalog_metadata_fallback")
        self.assertEqual(len(event["explanations"]), 10)
        call = audit["model_call_audit"][-1]
        self.assertEqual(call["worker_recovery"]["status"], "failed")
        self.assertIn("synthetic reload failure", call["error_message"])
        self.assertFalse(model.ready)

    def test_slow_restart_stops_at_remaining_episode_deadline(self):
        model = self.model(restart_delay=2)
        started = time.perf_counter()
        pred, trace, measurements, audit = self.episode(model, timeout=.5)
        self.assert_ranking_not_retried(pred, trace, measurements, audit)
        self.assertLess(time.perf_counter() - started, 1.5)
        self.assertEqual(trace["events"][-1]["source"], "catalog_metadata_fallback")
        call = audit["model_call_audit"][-1]
        self.assertEqual(call["error_type"], "TimeoutError")
        self.assertEqual(call["worker_recovery"]["status"], "failed")
        self.assertEqual(call["worker_recovery"]["error_type"], "TimeoutError")
        self.assertNotIn("explain_recommendations", (self.root / "actions.txt").read_text())
        self.assertFalse(model.ready)

    def test_restart_budget_failure_uses_metadata_without_starting_a_worker(self):
        model = self.model(max_worker_restarts=0)
        pred, trace, measurements, audit = self.episode(model)
        self.assert_ranking_not_retried(pred, trace, measurements, audit)
        self.assertEqual(trace["events"][-1]["source"], "catalog_metadata_fallback")
        self.assertIn("budget exhausted", audit["model_call_audit"][-1]["error_message"])
        self.assertEqual(model.restart_count, 0)

    def test_expired_deadline_does_not_restart_or_send_next_action(self):
        model = self.model()
        with model.lock:
            model._stop()
        model.deadline = time.monotonic() - 1
        with self.assertRaises(TimeoutError):
            model.generate('Output format: {"action": "explain_recommendations"}')
        self.assertEqual(model.restart_count, 0)
        self.assertFalse((self.root / "actions.txt").exists())

    def test_wait_for_existing_recovery_lock_is_deadline_bounded(self):
        model = self.model()
        model.deadline = time.monotonic() + .05
        model.lock.acquire()
        try:
            started = time.perf_counter()
            with self.assertRaisesRegex(TimeoutError, "waiting for inference worker"):
                model.generate("not sent")
            self.assertLess(time.perf_counter() - started, .3)
        finally:
            model.lock.release()
        self.assertFalse((self.root / "actions.txt").exists())

    def test_checkpoint_change_is_not_loaded_during_recovery(self):
        model = self.model()
        with model.lock:
            model._stop()
        (self.adapter / "adapter_model.safetensors").write_bytes(b"changed-checkpoint")
        model.deadline = time.monotonic() + 2
        with self.assertRaisesRegex(RuntimeError, "Checkpoint changed"):
            model.generate("not sent")
        self.assertEqual(model.restart_count, 0)
        self.assertFalse((self.root / "actions.txt").exists())

    def test_expired_later_call_does_not_repeat_previous_recovery_audit(self):
        model = self.model()
        self.episode(model)
        model.deadline = time.monotonic() - 1
        audit = Timed(model)
        with self.assertRaises(TimeoutError):
            audit.generate("not sent")
        self.assertNotIn("worker_recovery", audit.model_call_audit[-1])
        self.assertEqual(model.restart_count, 1)

    def test_live_v1_recovers_before_explanation_without_retrying_ranking(self):
        model = self.model()
        with TestClient(create_app(self.resources(model), state_secret="synthetic-state-secret-" * 3)) as client:
            response = client.post("/v1/decide", json={"profile_text": "Comedy", "history_movie_ids": [1]})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual([r["movie_id"] for r in result["items"]], list(range(2, 12)))
        self.assertEqual(result["decision_trace"]["termination_reason"], "fallback")
        self.assertEqual(result["decision_trace"]["events"][-1]["source"], "model")
        self.assertEqual(result["model_call_audit"][-1]["worker_recovery"]["status"], "recovered")
        actions = (self.root / "actions.txt").read_text().splitlines()
        self.assertEqual(actions.count("rank_candidates"), 1)
        self.assertEqual(actions.count("explain_recommendations"), 1)


if __name__ == "__main__":
    unittest.main()
