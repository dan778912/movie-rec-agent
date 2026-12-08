"""Tests for the Service B run review (src/agent/run_review.py).

The run folders here are made by the real controller with a scripted model (the example's stand-ins), then
written in the layout of Member 3's offline runner: telemetry.jsonl (telemetry plus model_call_audit),
p2_trace.jsonl and p2.jsonl. Each scripted user takes one path the review must recognise.
"""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.agent import example
from src.agent import raw_output_check as rc
from src.agent import run_review as rr
from src.agent.config import AgentConfig
from src.agent.decide import decide, resume
from src.agent.trace import telemetry_record, to_trace_record

CONFIG = AgentConfig(label="run-review-test", explanation_failure_policy="template", grounding_policy="flag")
RANK, EXPLAIN = "rank_candidates", "explain_recommendations"


def _shown(prompt):
    return [int(m[1]) for m in (example._LINE.match(line) for line in prompt.splitlines()) if m]


def _rank_text(ids, closed=True):
    body = '{"action": "rank_candidates", "movie_ids": [' + ", ".join(str(i) for i in ids)
    return body + "]}" if closed else body + ", "


class ScriptedModel(example.DemoModel):
    """The demo model, with some tasks replaced. Records each call the way Service B's audit does."""

    def __init__(self, **overrides):
        self.overrides, self.calls = overrides, []

    def generate(self, prompt):
        task = prompt.split('Output format: {"action": "', 1)[1].split('"', 1)[0]
        tokens = None
        try:
            if task in self.overrides:
                raw = self.overrides[task](prompt)
                if isinstance(raw, tuple):
                    raw, tokens = raw
            else:
                raw = super().generate(prompt)
        except Exception as error:
            self.calls.append({"call": len(self.calls) + 1, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                               "raw_sha256": None, "error_type": type(error).__name__, "error_message": str(error),
                               "latency_ms": 300000.0})
            raise
        self.calls.append({"call": len(self.calls) + 1, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                           "raw_text": raw, "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(), "raw_type": "str",
                           "error_type": None, "error_message": None, "latency_ms": 1000.0 + len(raw),
                           "worker_metrics": {"output_tokens": tokens or max(1, len(raw) // 4)}})
        return raw


def _timeout(prompt):
    raise TimeoutError("Inference timeout; worker terminated")


def _unavailable(prompt):
    raise RuntimeError("Inference worker unavailable")


def _demo_explain(prompt):
    return example.DemoModel().generate(prompt)


def _explain_missing_one(prompt):
    action = json.loads(_demo_explain(prompt))
    action["explanations"] = action["explanations"][:-1]
    return json.dumps(action)


def _explain_invented_tag(prompt):
    action = json.loads(_demo_explain(prompt))
    action["explanations"][0]["text"] = 'It is tagged "zombie apocalypse".'
    return json.dumps(action)


DIRECT = {"assess_sufficiency": lambda p: '{"action": "assess_sufficiency", "sufficient": true}',
          "evaluate_candidates": lambda p: '{"action": "evaluate_candidates", "pool_sufficient": true}'}

SCENARIOS = {
    1: ("accepted_direct", dict(DIRECT)),
    2: ("clarify_search_accepted", {}),
    3: ("complete_then_kept_going", {**DIRECT, RANK: lambda p: (_rank_text(_shown(p) + _shown(p)[:4], closed=False), 1024)}),
    4: ("near_miss", {**DIRECT, RANK: lambda p: _rank_text(_shown(p)[:-1])}),
    5: ("cut_off_incomplete", {**DIRECT, RANK: lambda p: (_rank_text(_shown(p)[:3] * 9, closed=False), 1024)}),
    6: ("repeated_question", {"assess_sufficiency": lambda p: '{"action": "assess_sufficiency", "sufficient": false}'}),
    7: ("timeout", {**DIRECT, RANK: _timeout, EXPLAIN: _unavailable}),
    8: ("explanation_invalid", {**DIRECT, EXPLAIN: _explain_missing_one}),
    9: ("unsupported_explanation", {**DIRECT, EXPLAIN: _explain_invented_tag}),
}


def run_episode(user_id, overrides, config=CONFIG):
    model = ScriptedModel(**overrides)
    call = dict(model=model, retriever=example.DemoRetriever(), catalog=example.CATALOG)
    request = {"profile_text": example.PROFILE, "history_movie_ids": example.HISTORY, "clarifications": [],
               "user_id": user_id, "split": "validation"}
    decision = decide(request, config=config, **call)
    while decision.response["action"] == "ask":
        decision = resume(decision.state, "I mostly enjoy Thriller movies.", "test_simulator", **call)
    state = decision.state
    telemetry = {"user_id": user_id, "answers": [], "model_call_audit": model.calls, "model_calls": len(model.calls),
                 "search_calls": state.retrievals, "telemetry": telemetry_record(state)}
    prediction = {"method": "p2", "split": "validation", "user_id": user_id,
                  "recommendations": [{"movie_id": m, "rank": i + 1, "score": round(1 - i / len(state.ranked), 6)}
                                      for i, m in enumerate(state.ranked)]}
    return telemetry, to_trace_record(state), prediction


def write_run(directory, users=SCENARIOS, edit=None):
    directory.mkdir(parents=True, exist_ok=True)
    rows = {name: [] for name in rr.RUN_FILES}
    for user_id, (_, overrides) in users.items():
        telemetry, trace, prediction = run_episode(user_id, overrides)
        rows["telemetry.jsonl"].append(telemetry)
        rows["p2_trace.jsonl"].append(trace)
        rows["p2.jsonl"].append(prediction)
    if edit:
        edit(rows)
    for name, records in rows.items():
        (directory / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return directory


class RunReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.run_dir = write_run(cls.base / "run")
        episodes, _ = rr.load_run(cls.run_dir)
        cls.reviewed = rr.review_run("step", episodes)
        cls.summary = cls.reviewed["summary"]
        cls.tags = {u: ep["tags"] for u, ep in cls.reviewed["episodes"].items()}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_takes_the_intended_paths(self):
        t = self.tags
        self.assertIn("model_ranking_accepted", t[1])
        self.assertTrue({"clarifications:1", "wider_retrieval", "model_ranking_accepted"} <= set(t[2]))
        self.assertIn("fallback:repeated_question", t[6])
        self.assertTrue({"fallback:model_error", "explanation_fallback:model_error"} <= set(t[7]))
        self.assertIn("explanation_fallback:unbound_ids", t[8])
        self.assertIn("grounding:unsupported", t[9])

    def test_parser_recheck_agrees_with_every_recorded_verdict(self):
        recheck = self.summary["parser_recheck"]
        calls = sum(len(ep["episode"]["telemetry"]["model_call_audit"]) for ep in self.reviewed["episodes"].values())
        self.assertEqual(recheck["disagreements"], 0)
        self.assertEqual(recheck["calls_without_output"], 2)  # user 7: the ranking timeout and the unavailable worker
        self.assertEqual(recheck["outputs_checked"] + recheck["calls_without_output"], calls)

    def test_a_changed_recorded_verdict_is_reported(self):
        def flip(rows):
            decision = rows["telemetry.jsonl"][0]["telemetry"]["decisions"][0]
            decision["valid"], decision["error"] = False, {"code": "invalid_action", "message": "edited"}
        episodes, _ = rr.load_run(write_run(self.base / "flipped", {1: SCENARIOS[1]}, flip))
        recheck = rr.review_run("x", episodes)["summary"]["parser_recheck"]
        self.assertEqual(recheck["disagreements"], 1)
        self.assertEqual(recheck["disagreement_examples"][0]["parser"], [True, None])

    def test_every_fallback_is_exact_b3_and_every_accepted_ranking_is_final(self):
        self.assertEqual(self.summary["safe_failure_checks"]["violations"], 0)

    def test_a_fallback_that_is_not_b3_order_is_a_violation(self):
        def swap(rows):
            recs = rows["p2.jsonl"][0]["recommendations"]
            recs[0]["movie_id"], recs[1]["movie_id"] = recs[1]["movie_id"], recs[0]["movie_id"]
        episodes, _ = rr.load_run(write_run(self.base / "swapped", {4: SCENARIOS[4]}, swap))
        checks = rr.review_run("x", episodes)["summary"]["safe_failure_checks"]
        self.assertEqual(checks["violations"], 1)
        self.assertEqual(checks["examples"][0], {"user_id": 4, "check": "fallback_is_exact_b3"})

    def test_ranking_classes_and_what_if_counts(self):
        classes = {u: ep["diagnosis"]["class"] for u, ep in self.reviewed["episodes"].items() if ep["diagnosis"]}
        self.assertEqual(classes[1], rr.ACCEPTED)
        self.assertEqual(classes[3], rr.COMPLETE_THEN_KEPT_GOING)
        self.assertEqual(classes[4], rr.NEAR_MISS)
        self.assertEqual(classes[5], rr.CUT_OFF_INCOMPLETE)
        self.assertEqual(classes[7], rr.NO_OUTPUT)
        self.assertNotIn(6, classes)  # the repeated question ended the episode before any ranking
        accepted = sum(c == rr.ACCEPTED for c in classes.values())
        self.assertEqual(self.summary["what_if_model_rankings"]["now"], accepted)
        self.assertEqual(self.summary["what_if_model_rankings"]["with_stop_rule"], accepted + 1)
        self.assertEqual(self.summary["what_if_model_rankings"]["with_stop_rule_and_completion"], accepted + 2)
        self.assertEqual(self.reviewed["episodes"][4]["diagnosis"]["missing"], 1)

    def test_ranking_diagnosis_on_its_own(self):
        pool = [5, 6, 7]

        def step(text, valid=False, tokens=10):
            return {"raw_text": text, "recorded_valid": valid, "output_tokens": tokens}

        # Complete, then more IDs and a closed list: the stop rule applies even though the JSON parses.
        closed_extra = rr.ranking_diagnosis(step(_rank_text([7, 5, 6, 6])), pool)
        self.assertEqual((closed_extra["class"], closed_extra["stop_rule"], closed_extra["completion"]),
                         (rr.COMPLETE_THEN_KEPT_GOING, True, False))
        # The same IDs, but a movie is repeated before the list is complete: a near miss, not the stop rule.
        early_repeat = rr.ranking_diagnosis(step(_rank_text([7, 7, 5, 6])), pool)
        self.assertEqual((early_repeat["class"], early_repeat["repeated"], early_repeat["missing"]), (rr.NEAR_MISS, 1, 0))
        unshown = rr.ranking_diagnosis(step(_rank_text([7, 5, 99])), pool)
        self.assertEqual((unshown["missing"], unshown["unshown"]), (1, 1))
        self.assertEqual(rr.ranking_diagnosis(step(_rank_text([7, 7], closed=False)), pool)["class"], rr.CUT_OFF_INCOMPLETE)
        self.assertEqual(rr.ranking_diagnosis(step("I cannot rank these."), pool)["class"], rr.NOT_PARSEABLE)
        self.assertEqual(rr.ranking_diagnosis(step(_rank_text(pool), valid=True), pool)["class"], rr.ACCEPTED)
        self.assertEqual(rr.ranking_diagnosis(step(None), pool)["class"], rr.NO_OUTPUT)
        capped = rr.ranking_diagnosis(step('{"action": "rank_candidates", "movie_ids": [7, 5', tokens=1024), pool)
        self.assertTrue(capped["at_token_cap"])

    def test_what_if_rankings_equal_what_the_controller_does_with_the_repair_on(self):
        for policy, changed in (("stop_rule", {3: "stop_rule"}), ("stop_rule_and_completion", {3: "stop_rule", 4: "completion"})):
            with self.subTest(policy):
                records, changes = rr.what_if_predictions(self.reviewed, policy)
                self.assertEqual({c["user_id"]: c["repair"] for c in changes}, changed)
                by_user = {r["user_id"]: r for r in records}
                for user_id in by_user:
                    live_config = AgentConfig(**{**CONFIG.to_dict(), "ranking_repair": policy})
                    _, _, live = run_episode(user_id, SCENARIOS[user_id][1], live_config)
                    self.assertEqual(by_user[user_id]["recommendations"], live["recommendations"], user_id)

    def test_reason_code(self):
        self.assertEqual(rr.reason_code("invalid_action:rank_candidates:unbound_ids"), "unbound_ids")
        self.assertEqual(rr.reason_code("model_error:rank_candidates"), "model_error")
        self.assertEqual(rr.reason_code("budget_exhausted"), "budget_exhausted")

    def test_grounding_counts_cover_model_explanations_only(self):
        grounding = self.summary["grounding_model_explanations"]
        model_written = sum(1 for ep in self.reviewed["episodes"].values()
                            if ep["episode"]["telemetry"]["telemetry"]["explanation_source"] == "model")
        self.assertEqual(sum(grounding.values()), 10 * model_written)
        self.assertGreaterEqual(grounding.get("unsupported", 0), 1)
        flagged = [row for row in self.reviewed["flagged"] if row["status"] == "unsupported"]
        self.assertTrue(any(row["user_id"] == 9 and "zombie apocalypse" in row["text"] for row in flagged))

    def test_examples_pick_one_distinct_episode_per_path(self):
        examples = {e["kind"]: e for e in rr.select_examples({"step": self.reviewed})}
        expected = {"model_ranking_accepted": 1, "two_clarifications": None, "wider_retrieval": 2,
                    "fallback_ranking_skipped_movies": 4, "fallback_ranking_complete_then_kept_going": 3,
                    "fallback_ranking_cut_off": 5, "fallback_repeated_question": 6, "fallback_model_timeout": 7,
                    "explanation_fallback_invalid_output": 8, "grounding_unsupported": 9}
        for kind, user_id in expected.items():
            with self.subTest(kind):
                if user_id is None:
                    self.assertNotIn(kind, examples)  # no scripted user asks two questions
                else:
                    self.assertEqual(examples[kind]["user_id"], user_id)
        users = [e["user_id"] for e in examples.values()]
        self.assertEqual(len(users), len(set(users)))
        timeout = examples["fallback_model_timeout"]
        self.assertEqual([s["call_error"] is not None for s in timeout["model_steps"]][-2:], [True, True])
        accepted = examples["model_ranking_accepted"]
        self.assertEqual(len(accepted["recommended_top_ten"]), 10)
        self.assertTrue(all(item["screen_status"] for item in accepted["recommended_top_ten"]))
        self.assertTrue(all(s["model_output"] for s in accepted["model_steps"]))

    def test_examples_come_from_the_run_where_the_path_is_most_common(self):
        one = write_run(self.base / "one_cut_off", {5: SCENARIOS[5]})
        two = write_run(self.base / "two_cut_offs", {5: SCENARIOS[5], 15: SCENARIOS[5]})
        reviewed = {label: rr.review_run(label, rr.load_run(path)[0]) for label, path in (("a", one), ("b", two))}
        chosen = {e["kind"]: e["checkpoint"] for e in rr.select_examples(reviewed)}
        self.assertEqual(chosen["fallback_ranking_cut_off"], "b")

    def test_files_that_do_not_belong_together_are_refused(self):
        def drop_call(rows):
            rows["telemetry.jsonl"][0]["model_call_audit"].pop()
        short, _ = rr.load_run(write_run(self.base / "short_audit", {1: SCENARIOS[1]}, drop_call))
        with self.assertRaises(rc.InputError):
            rr.model_steps(short[1])

        def wrong_hash(rows):
            rows["telemetry.jsonl"][0]["telemetry"]["decisions"][0]["raw_sha256"] = "0" * 64
        with self.assertRaises(rc.InputError):
            rr.model_steps(rr.load_run(write_run(self.base / "wrong_hash", {1: SCENARIOS[1]}, wrong_hash))[0][1])

        def missing_user(rows):
            rows["p2.jsonl"].pop()
        with self.assertRaises(rc.InputError):
            rr.load_run(write_run(self.base / "missing_user", {1: SCENARIOS[1], 4: SCENARIOS[4]}, missing_user))

    def test_cli_writes_three_files_without_local_paths(self):
        out = self.base / "cli_out"
        with redirect_stdout(io.StringIO()) as printed:
            code = rr.main(["--run", f"step={self.run_dir}", "--output-dir", str(out)])
        self.assertEqual(code, 0)
        self.assertIn("parser re-check", printed.getvalue())
        summary_text = (out / "run_review_summary.json").read_text(encoding="utf-8")
        self.assertNotIn(str(self.base), summary_text)
        summary = json.loads(summary_text)
        self.assertEqual(summary["schema_version"], rr.SCHEMA_VERSION)
        self.assertEqual(set(summary["inputs"]["step"]), set(rr.RUN_FILES))
        examples = [json.loads(line) for line in (out / "trace_examples.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([e["kind"] for e in examples], [e["kind"] for e in summary["examples"]])
        with (out / "flagged_explanations.csv").open(encoding="utf-8") as handle:
            self.assertEqual(tuple(csv.DictReader(handle).fieldnames), rr.FLAGGED_COLUMNS)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(rr.main(["--run", "no-equals-sign", "--output-dir", str(out)]), 2)

    def test_cli_what_if_files_are_labelled(self):
        what_if = self.base / "what_if"
        with redirect_stdout(io.StringIO()):
            rr.main(["--run", f"step={self.run_dir}", "--output-dir", str(self.base / "cli_out2"), "--what-if-dir", str(what_if)])
        summary = json.loads((what_if / "what_if_summary.json").read_text(encoding="utf-8"))
        self.assertIn("NOT AN EXPORT", summary["note"])
        self.assertEqual(set(summary["files"]), {"step.stop_rule.p2.jsonl", "step.stop_rule_and_completion.p2.jsonl"})
        self.assertEqual(summary["files"]["step.stop_rule.p2.jsonl"]["changed_user_ids"], [3])
        lines = (what_if / "step.stop_rule.p2.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(SCENARIOS))


if __name__ == "__main__":
    unittest.main()
