"""Acceptance evidence: the grounding screen on real explanations, and replaying recorded outputs through the controller.

The fixtures build Member 1-style samples by running the controller itself with the training answers, so every
recorded prompt is byte-identical to what the controller renders, as it is for Member 1's real samples.
"""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.agent import controller as ctl
from src.agent import evidence as ev
from src.agent.grounding import PASSED_SCREEN, UNSUPPORTED
from src.profiles.agent_text import serialize_action

PROFILE = "Highly rated movies: Heat (1995) (5/5; genres: Action, Crime; tags: heist, a, b)."
CATALOG = {i: {"movie_id": i, "title": f"Movie {i} (1999)", "genres": ["Comedy"] if i % 2 else ["Drama"],
               "tags": [f"tag{i}"]} for i in range(1, 60)}
INITIAL = list(range(1, 13))  # 12 movies, enough for ten explanations
HISTORY = [500]
QUESTION, ANSWER = "Which genres do you enjoy most?", "I mostly watch comedies."


def explanations(ids, invent_for=None):
    return [{"movie_id": m, "text": f"It is listed under {CATALOG[m]['genres'][0]}."
             + (' It is tagged "space opera".' if m == invent_for else "")} for m in ids]


def build_world(episode_id, plan, *, injected=(), added=()):
    """Run the controller on the training answers and record each prompt as Member 1's generator would."""
    state = ctl.start_episode(PROFILE, INITIAL, HISTORY)
    samples, events, number = [], [], 0
    for kind, value in plan:
        if kind == "answer":
            state = ctl.apply_answer(state, value, "simulator")
            events.append({"action": "ask_clarification", "question": state.clarifications[-1]["question"],
                           "answer": value})
            continue
        if kind == "retrieval":
            state = ctl.apply_retrieval(state, list(added), "index-v1")
            events.append({"action": "retrieve_candidates", "added_movie_ids": list(added)})
            continue
        task = ctl.next_step(state).task
        if task == "rank_candidates" and injected:
            state = state.copy()
            state.pool = state.pool + list(injected)
        if task == "rank_candidates":
            value = {"action": task, "movie_ids": list(reversed(state.pool))}
        if task == "explain_recommendations":
            value = {"action": task, "explanations": explanations(state.ranked[:10])}
        shown = (state.pool if task in ("evaluate_candidates", "retrieve_candidates", "rank_candidates")
                 else state.ranked[:10] if task == "explain_recommendations" else None)
        samples.append({"sample_id": f"{episode_id}:{number:02d}:{task}", "episode_id": episode_id, "user_id": 7,
                        "task": task, "prompt_version": "p2-prompt-v1", "prompt": ctl.build_prompt(state, CATALOG),
                        "target": value, "completion": serialize_action(value),
                        "state": {"candidate_movie_ids": None if shown is None else list(shown),
                                  "clarifications": [{"question": t["question"], "answer": t["answer"]}
                                                     for t in state.clarifications],
                                  "profile_text": PROFILE}})
        number += 1
        if task not in ("ask_clarification", "retrieve_candidates"):  # recorded with the answer / search result
            events.append(dict(value))
        state = ctl.apply_model_output(state, serialize_action(value), catalog=CATALOG)
    episode = {"episode_id": episode_id, "user_id": "7", "split": "dev", "profile_text": PROFILE,
               "initial_candidate_movie_ids": INITIAL, "visible_movie_ids": HISTORY,
               "injected_movie_ids": list(injected), "sample_ids": [s["sample_id"] for s in samples],
               "events": events}
    return episode, samples


def model_step(action, **fields):
    return ("model", {"action": action, **fields})


DIRECT = [model_step("assess_sufficiency", sufficient=True), model_step("evaluate_candidates", pool_sufficient=True),
          ("model", None), ("model", None)]
ASKING = [model_step("assess_sufficiency", sufficient=False), model_step("ask_clarification", question=QUESTION),
          ("answer", ANSWER), model_step("assess_sufficiency", sufficient=True),
          model_step("evaluate_candidates", pool_sufficient=True), ("model", None), ("model", None)]
SEARCHING = [model_step("assess_sufficiency", sufficient=True), model_step("evaluate_candidates", pool_sufficient=False),
             model_step("retrieve_candidates", query="more comedies"), ("retrieval", None),
             model_step("evaluate_candidates", pool_sufficient=True), ("model", None), ("model", None)]


def gold_outputs(samples, **replace):
    """Raw outputs: the training completion for every sample, except the tasks given in ``replace``."""
    return {s["sample_id"]: {"sample_id": s["sample_id"], "task": s["task"],
                             "raw_output": replace.get(s["task"], s["completion"])} for s in samples}


class ReplayTest(unittest.TestCase):
    def replay(self, plan, raw_replace=None, **world):
        episode, samples = build_world("dev:7:0", plan, **world)
        by_id = {s["sample_id"]: s for s in samples}
        index = {ev._sha(s["prompt"]): s["sample_id"] for s in samples}
        raws = gold_outputs(samples, **(raw_replace or {}))
        record = ev.replay_episode(episode, by_id, index, raws, CATALOG, ctl.AgentConfig())
        record["shows"] = ev.classify(record)
        return record

    def test_training_answers_replay_to_the_end(self):
        for plan, tag in ((DIRECT, "direct_to_ranking"), (ASKING, "clarification"), (SEARCHING, "wider_retrieval")):
            with self.subTest(tag=tag):
                record = self.replay(plan, added=[40, 41, 42])
                self.assertIsNone(record["stopped"])
                self.assertEqual(record["termination_reason"], "recommend")
                self.assertIn(tag, record["shows"])
                self.assertIn("model_ranking_accepted", record["shows"])

    def test_question_answer_and_search_are_labelled_as_replayed(self):
        record = self.replay(ASKING)
        answer = next(s for s in record["steps"] if s["kind"] == "answer")
        self.assertEqual((answer["question"], answer["answer"]), (QUESTION, ANSWER))
        self.assertIn("training episode", answer["note"])
        search = next(s for s in self.replay(SEARCHING, added=[40, 41])["steps"] if s["kind"] == "retrieval")
        self.assertIn("not a live search", search["note"])

    def test_a_different_decision_ends_the_replay_with_the_reason(self):
        record = self.replay(DIRECT, {"assess_sufficiency": serialize_action(
            {"action": "assess_sufficiency", "sufficient": False})})
        self.assertEqual(record["stopped"]["at"], "ask_clarification")
        self.assertIn("earlier choices differ", record["stopped"]["reason"])
        self.assertIn("decision_differs_from_training:assess_sufficiency", record["shows"])

    def test_a_different_question_ends_the_replay_at_the_answer(self):
        record = self.replay(ASKING, {"ask_clarification": serialize_action(
            {"action": "ask_clarification", "question": "Any favourite actors?"})})
        self.assertEqual(record["stopped"]["at"], "answer")

    def test_a_rejected_ranking_takes_the_b3_fallback_and_stops_at_the_explanations(self):
        record = self.replay(DIRECT, {"rank_candidates": serialize_action(
            {"action": "rank_candidates", "movie_ids": INITIAL[:-1]})})
        self.assertEqual(record["termination_reason"], "fallback")
        self.assertEqual(record["fallback_reason"], "invalid_action:rank_candidates:unbound_ids")
        self.assertEqual(record["ranking_used_first_ten"], INITIAL[:10])
        self.assertEqual(record["stopped"]["at"], "explain_recommendations")
        self.assertIn("different top ten", record["stopped"]["reason"])
        self.assertIn("fallback:unbound_ids", record["shows"])
        rank = next(s for s in record["steps"] if s.get("task") == "rank_candidates")
        self.assertEqual((rank["valid"], rank["error"]["code"]), (False, "unbound_ids"))

    def test_injected_movies_are_added_at_the_ranking_step_and_noted(self):
        record = self.replay(DIRECT, injected=[50, 51])
        self.assertIsNone(record["stopped"])
        self.assertTrue(any("2 injected held-out movie(s)" in note for note in record["notes"]))

    def test_movies_that_were_not_injected_are_never_added(self):
        # The training episode searched; a model that skips the search must not be given the searched movies.
        episode, samples = build_world("dev:7:0", SEARCHING, added=[40, 41])
        raws = gold_outputs(samples)
        evaluate = next(s for s in samples if s["task"] == "evaluate_candidates")
        raws[evaluate["sample_id"]]["raw_output"] = serialize_action(
            {"action": "evaluate_candidates", "pool_sufficient": True})
        record = ev.replay_episode(episode, {s["sample_id"]: s for s in samples},
                                   {ev._sha(s["prompt"]): s["sample_id"] for s in samples}, raws, CATALOG,
                                   ctl.AgentConfig())
        self.assertEqual(record["stopped"]["at"], "rank_candidates")
        self.assertEqual(record["notes"], [])

    def test_a_missing_output_ends_the_replay(self):
        episode, samples = build_world("dev:7:0", DIRECT)
        raws = gold_outputs(samples)
        del raws[samples[1]["sample_id"]]
        record = ev.replay_episode(episode, {s["sample_id"]: s for s in samples},
                                   {ev._sha(s["prompt"]): s["sample_id"] for s in samples}, raws, CATALOG,
                                   ctl.AgentConfig())
        self.assertIn("no output", record["stopped"]["reason"])


class GroundingTest(unittest.TestCase):
    def setUp(self):
        _, self.samples = build_world("dev:7:0", DIRECT)
        self.explain = next(s for s in self.samples if s["task"] == "explain_recommendations")

    def test_each_explanation_gets_a_row_and_an_invented_tag_is_unsupported(self):
        ids = self.explain["state"]["candidate_movie_ids"]
        invented = serialize_action({"action": "explain_recommendations", "explanations": explanations(ids, ids[2])})
        rows, invalid = ev.grounding_rows("stepX", [{"sample_id": self.explain["sample_id"], "task":
                                                     "explain_recommendations", "raw_output": invented}],
                                          {s["sample_id"]: s for s in self.samples}, CATALOG)
        self.assertEqual((len(rows), invalid), (10, {}))
        self.assertEqual([r["position"] for r in rows], list(range(1, 11)))
        self.assertEqual(rows[2]["status"], UNSUPPORTED)
        self.assertIn("tag_not_displayed", rows[2]["problem_codes"])
        self.assertEqual({r["status"] for i, r in enumerate(rows) if i != 2}, {PASSED_SCREEN})
        summary = ev.summarize_grounding(rows, invalid)
        self.assertEqual((summary["explanation_sets_screened"], summary["sets_with_unsupported"]), (1, 1))

    def test_unusable_explanations_are_counted_not_screened(self):
        rows, invalid = ev.grounding_rows("stepX", [{"sample_id": self.explain["sample_id"], "task":
                                                     "explain_recommendations", "raw_output": "{not json"}],
                                          {s["sample_id"]: s for s in self.samples}, CATALOG)
        self.assertEqual((rows, invalid), ([], {"invalid_action": 1}))

    def test_training_answers_baseline(self):
        baseline = ev.baseline_grounding(self.samples, CATALOG)
        self.assertEqual(baseline, {"explanation_sets": 1, "explanations": 10, "statuses": {PASSED_SCREEN: 10},
                                    "sets_with_unsupported": 0})


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        episode, samples = build_world("dev:7:0", DIRECT)
        self.samples = self.write("samples.jsonl", samples)
        self.episodes = self.write("episodes.jsonl", [episode])
        self.raw = self.write("raw.jsonl", gold_outputs(samples).values())
        self.catalog = self.write("movie_documents.jsonl", [
            {"movie_id": d["movie_id"], "title": d["title"], "genres": d["genres"], "tags": d["tags"]}
            for d in CATALOG.values()])

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows):
        path = self.dir / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ev.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_grounding_and_replay_write_their_files(self):
        common = ["--raw", f"stepX={self.raw}", "--samples", str(self.samples), "--catalog", str(self.catalog)]
        code, _, _ = self.run_cli("grounding", *common, "--output-dir", str(self.dir / "g"))
        self.assertEqual(code, 0)
        with (self.dir / "g" / "grounding_explanations.csv").open(encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 10)
        summary = json.loads((self.dir / "g" / "grounding_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["screen"], "p2-grounding-screen-v1/flag")
        self.assertNotIn(str(self.dir), json.dumps(summary["inputs"]))
        code, _, _ = self.run_cli("replay", *common, "--episodes", str(self.episodes), "--output-dir",
                                  str(self.dir / "r"))
        self.assertEqual(code, 0)
        record = json.loads((self.dir / "r" / "replay_episodes.jsonl").read_text(encoding="utf-8"))
        self.assertEqual((record["checkpoint"], record["stopped"]), ("stepX", None))
        code, _, err = self.run_cli("replay", *common, "--episodes", str(self.episodes), "--output-dir",
                                    str(self.dir / "r"))
        self.assertEqual(code, 2)
        self.assertIn("already exists", err)

    def test_raw_labels_are_required_and_unique(self):
        for raws in (["no-label"], [f"a={self.raw}", f"a={self.raw}"]):
            args = [item for raw in raws for item in ("--raw", raw)]
            code, _, err = self.run_cli("grounding", *args, "--samples", str(self.samples), "--catalog",
                                        str(self.catalog), "--output-dir", str(self.dir / "x"))
            self.assertEqual(code, 2)
            self.assertIn("label", err)


if __name__ == "__main__":
    unittest.main()
