"""The raw-output checker gives each output the controller's own verdict, and its diagnostics never change it."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.agent import actions, raw_output_check as rc
from src.agent.actions import INVALID_ACTION, REPEATED_QUESTION, UNBOUND_IDS, UNEXPECTED_ACTION
from src.agent.config import AgentConfig
from src.agent.grounding import PASSED_SCREEN, UNSUPPORTED
from src.profiles.agent_text import serialize_action

PROFILE = ("Highly rated movies: Heat (1995) (5/5; genres: Action, Crime, Thriller; tags: heist, a, b). "
           "Low rated movies: Cats (2019) (1/5).")
FIRST_QUESTION = "What is one of your favorite movies?"
CATALOG = {
    10: {"movie_id": 10, "title": "GoldenEye (1995)", "genres": ["Action", "Adventure", "Thriller"], "tags": ["bond"]},
    356: {"movie_id": 356, "title": "Forrest Gump (1994)", "genres": ["Comedy", "Drama", "Romance"], "tags": ["classic"]},
    168: {"movie_id": 168, "title": "First Knight (1995)", "genres": ["Action", "Drama", "Romance"], "tags": []},
}
POOL, TOP = [10, 356, 168], [356, 10]
GOOD_EXPLANATIONS = [{"movie_id": 356, "text": "It is listed under Comedy and Drama."},
                     {"movie_id": 10, "text": "Like Heat (1995), which you rated 5/5, it is listed under Action."}]
TARGETS = {
    "assess_sufficiency": {"action": "assess_sufficiency", "sufficient": False},
    "ask_clarification": {"action": "ask_clarification", "question": "Which genres do you enjoy most?"},
    "evaluate_candidates": {"action": "evaluate_candidates", "pool_sufficient": True},
    "retrieve_candidates": {"action": "retrieve_candidates", "query": "slow heist thrillers"},
    "rank_candidates": {"action": "rank_candidates", "movie_ids": [356, 10, 168]},
    "explain_recommendations": {"action": "explain_recommendations", "explanations": GOOD_EXPLANATIONS},
}
SHOWN = {"evaluate_candidates": POOL, "retrieve_candidates": POOL, "rank_candidates": POOL,
         "explain_recommendations": TOP}


def sample(task, sample_id=None):
    clarifications = [{"question": FIRST_QUESTION, "answer": "I really enjoyed Heat (1995) (5/5)."}] \
        if task == "ask_clarification" else []
    return {"sample_id": sample_id or task, "user_id": 7, "task": task, "prompt_version": "p2-prompt-v1",
            "target": TARGETS[task], "completion": serialize_action(TARGETS[task]),
            "state": {"candidate_movie_ids": SHOWN.get(task), "clarifications": clarifications,
                      "profile_text": PROFILE}}


SAMPLES = {task: sample(task) for task in TARGETS}


def raw(task, text, sample_id=None, **extra):
    return {"sample_id": sample_id or task, "task": task, "raw_output": text, **extra}


def gold(task, **extra):
    return raw(task, serialize_action(TARGETS[task]), **extra)


def act(**fields):
    return serialize_action(fields)


def run(raw_rows, samples=SAMPLES, catalog=None, **options):
    return rc.check(raw_rows, samples, catalog, **options)


def only(report):
    (row,) = report["records"]
    return row


class SameVerdictAsTheControllerTest(unittest.TestCase):
    def test_uses_the_controllers_parser_not_a_copy(self):
        self.assertIs(rc.parse_model_output, actions.parse_model_output)

    def test_training_targets_are_all_valid(self):
        report = run([gold(task) for task in TARGETS])
        self.assertEqual(report["overall"]["valid"], 6)
        self.assertEqual(report["overall"]["invalid_by_code"], {})
        self.assertEqual(set(report["by_task"]), set(TARGETS))
        self.assertTrue(all("raw_preview" not in row for row in report["records"]))

    def test_each_rejection_gets_the_controllers_code(self):
        cases = [
            ("rank_candidates", act(action="assess_sufficiency", sufficient=True), UNEXPECTED_ACTION),
            ("rank_candidates", act(action="rank_candidates", movie_ids=[356, 10]), UNBOUND_IDS),
            ("rank_candidates", act(action="rank_candidates", movie_ids=[356, 10, 168, 999]), UNBOUND_IDS),
            ("explain_recommendations",
             act(action="explain_recommendations", explanations=GOOD_EXPLANATIONS[::-1]), UNBOUND_IDS),
            ("ask_clarification", act(action="ask_clarification", question="what is one of your FAVORITE movies"),
             REPEATED_QUESTION),
            ("assess_sufficiency", '{"action": "assess_sufficiency", "sufficient": "true"}', INVALID_ACTION),
            ("assess_sufficiency", None, INVALID_ACTION),
        ]
        for task, text, code in cases:
            with self.subTest(task=task, text=text):
                row = only(run([raw(task, text)]))
                self.assertFalse(row["valid"])
                self.assertEqual(row["code"], code)
                self.assertIn("raw_preview", row)
                context = rc.sample_context(SAMPLES[task])
                with self.assertRaises(actions.AgentActionError) as caught:
                    actions.parse_model_output(text, task, **context)
                self.assertEqual(caught.exception.code, code)

    def test_text_that_is_not_a_string_has_no_hash(self):
        row = only(run([raw("assess_sufficiency", None)]))
        self.assertIsNone(row["raw_sha256"])
        self.assertIsNone(row["raw_chars"])

    def test_repeated_question_rule_follows_the_config(self):
        repeat = raw("ask_clarification", act(action="ask_clarification", question=FIRST_QUESTION))
        self.assertTrue(AgentConfig().reject_repeated_questions)
        self.assertEqual(only(run([repeat]))["code"], REPEATED_QUESTION)
        report = run([repeat], reject_repeated_questions=False)
        self.assertTrue(only(report)["valid"])
        self.assertFalse(report["parser"]["reject_repeated_questions"])


class FormatDiagnosticTest(unittest.TestCase):
    """What relaxing the parser would recover (A9). The strict verdict never changes."""

    def check_format(self, task, text, kind, recovered_valid, recovered_code=None):
        row = only(run([raw(task, text)]))
        self.assertFalse(row["valid"])
        self.assertEqual(row["code"], INVALID_ACTION)
        self.assertEqual(row["format"], {"kind": kind, "recovered_valid": recovered_valid,
                                         "recovered_code": recovered_code})

    def test_fenced(self):
        body = serialize_action(TARGETS["rank_candidates"])
        self.check_format("rank_candidates", f"```json\n{body}\n```", "fenced", True)
        self.check_format("rank_candidates", f"```\n{body}\n```\n", "fenced", True)

    def test_surrounding_text(self):
        body = serialize_action(TARGETS["assess_sufficiency"])
        self.check_format("assess_sufficiency", f"Here is my answer: {body}", "surrounding_text", True)
        self.check_format("assess_sufficiency", f"{body}\nI hope this helps.", "surrounding_text", True)

    def test_cut_off(self):
        body = serialize_action(TARGETS["explain_recommendations"])
        self.check_format("explain_recommendations", body[: len(body) // 2], "looks_cut_off", False)

    def test_unwrapped_output_that_is_still_wrong_keeps_its_real_code(self):
        missing = act(action="rank_candidates", movie_ids=[356, 10])
        self.check_format("rank_candidates", f"```json\n{missing}\n```", "fenced", False, UNBOUND_IDS)

    def test_no_diagnostic_when_nothing_was_wrapped(self):
        for text in ("I think the user needs more questions.",
                     '{"action": "assess_sufficiency", "sufficient": true, "reason": "enough"}'):
            with self.subTest(text=text):
                self.assertIsNone(only(run([raw("assess_sufficiency", text)]))["format"])

    def test_summary_counts_only_what_would_be_recovered(self):
        body = serialize_action(TARGETS["rank_candidates"])
        report = run([raw("rank_candidates", f"```json\n{body}\n```", "a"),
                      raw("rank_candidates", body[:20], "b"),
                      raw("rank_candidates", body, "c")],
                     samples={key: sample("rank_candidates", key) for key in "abc"})
        summary = report["overall"]
        self.assertEqual((summary["valid"], summary["valid_if_format_relaxed"]), (1, 2))
        self.assertEqual(summary["format"], {"fenced": 1, "surrounding_text": 0, "looks_cut_off": 1})


class IdDifferenceTest(unittest.TestCase):
    def difference(self, task, text):
        return only(run([raw(task, text)]))["id_difference"]

    def test_missing_and_extra_ranking_ids(self):
        missing = self.difference("rank_candidates", act(action="rank_candidates", movie_ids=[356, 10]))
        self.assertEqual((missing["missing"], missing["missing_ids"], missing["extra"]), (1, [168], 0))
        extra = self.difference("rank_candidates", act(action="rank_candidates", movie_ids=[356, 10, 168, 999]))
        self.assertEqual((extra["extra"], extra["extra_ids"], extra["order_only"]), (1, [999], False))

    def test_explanations_in_the_wrong_order(self):
        swapped = self.difference("explain_recommendations",
                                  act(action="explain_recommendations", explanations=GOOD_EXPLANATIONS[::-1]))
        self.assertTrue(swapped["order_only"])


class SummaryTest(unittest.TestCase):
    def test_decisions_and_agreement_with_the_training_target(self):
        report = run([raw("assess_sufficiency", act(action="assess_sufficiency", sufficient=True))])
        row = only(report)
        self.assertEqual((row["decision"], row["matches_target"]), (True, False))
        self.assertEqual(report["by_task"]["assess_sufficiency"]["decisions"],
                         {"true": 1, "false": 0, "matches_target": 0})
        self.assertNotIn("decisions", report["overall"])

    def test_member6_flag_disagreement(self):
        missing = act(action="rank_candidates", movie_ids=[356, 10])
        report = run([raw("rank_candidates", missing, valid=True)])
        self.assertEqual(report["overall"]["member6_flag"], {"records": 1, "disagreements": 1})
        self.assertNotIn("member6_flag", run([gold("rank_candidates")])["overall"])

    def test_latency_uses_nearest_rank_percentiles(self):
        samples = {f"s{i}": sample("assess_sufficiency", f"s{i}") for i in range(20)}
        rows = [gold("assess_sufficiency", sample_id=f"s{i}", latency_ms=100.0 * (i + 1), prompt_tokens=900 + i)
                for i in range(20)]
        summary = run(rows, samples=samples)["overall"]
        self.assertEqual(summary["latency_ms"], {"records": 20, "p50": 1000.0, "p95": 1900.0, "max": 2000.0})
        self.assertEqual(summary["prompt_tokens_max"], 919)


class GroundingTest(unittest.TestCase):
    def test_screen_runs_on_valid_explanations_with_a_catalog(self):
        clean = only(run([gold("explain_recommendations")], catalog=CATALOG))
        self.assertEqual(clean["grounding"]["statuses"], {PASSED_SCREEN: 2})
        invented = [GOOD_EXPLANATIONS[0],
                    {"movie_id": 10, "text": "Like Pulp Fiction (1994), it is listed under Action."}]
        report = run([raw("explain_recommendations", act(action="explain_recommendations", explanations=invented))],
                     catalog=CATALOG)
        self.assertEqual(only(report)["grounding"]["unsupported"], 1)
        self.assertEqual(report["overall"]["grounding"]["sets_with_unsupported"], 1)
        self.assertIn(UNSUPPORTED, report["overall"]["grounding"]["statuses"])

    def test_no_screen_without_a_catalog_and_none_for_invalid_output(self):
        self.assertNotIn("grounding", only(run([gold("explain_recommendations")])))
        swapped = act(action="explain_recommendations", explanations=GOOD_EXPLANATIONS[::-1])
        self.assertNotIn("grounding", only(run([raw("explain_recommendations", swapped)], catalog=CATALOG)))

    def test_missing_catalog_entry_is_an_input_error(self):
        with self.assertRaisesRegex(rc.InputError, "no entry"):
            run([gold("explain_recommendations")], catalog={356: CATALOG[356]})


class FilesAndCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.samples = self.write("samples.jsonl", SAMPLES.values())
        self.catalog = self.write("movie_documents.jsonl", [
            {"movie_id": doc["movie_id"], "title": doc["title"], "genres": doc["genres"],
             "genome_tags": doc["tags"], "user_tags": [], "text": "unused"} for doc in CATALOG.values()])

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows):
        path = self.dir / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_input_errors(self):
        good = gold("assess_sufficiency")
        cases = {
            "appears twice": [good, good],
            "not in samples.jsonl": [raw("assess_sufficiency", "x", "nope")],
            "but the raw output says": [raw("rank_candidates", "x", "assess_sufficiency")],
            "missing": [{"sample_id": "assess_sufficiency", "task": "assess_sufficiency"}],
            "unknown task": [raw("pick_movie", "x")],
        }
        for message, rows in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(rc.InputError, message):
                    rc.build_report(self.write("raw.jsonl", rows), self.samples)
        broken = self.dir / "broken.jsonl"
        broken.write_text("{not json\n", encoding="utf-8")
        with self.assertRaisesRegex(rc.InputError, "line 1: not JSON"):
            rc.build_report(broken, self.samples)

    def test_catalog_rows_get_the_displayed_tags(self):
        docs = rc.load_catalog(self.catalog)
        self.assertEqual(docs[10], CATALOG[10])

    def test_cli_writes_the_report_and_refuses_to_overwrite(self):
        raw_path = self.write("p2_raw_outputs.jsonl", [gold(task) for task in TARGETS])
        output = self.dir / "out" / "report.json"
        argv = ["--raw", str(raw_path), "--samples", str(self.samples), "--catalog", str(self.catalog),
                "--output", str(output)]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(rc.main(argv), 0)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["schema_version"], rc.SCHEMA_VERSION)
        self.assertEqual(report["overall"]["valid"], 6)
        self.assertEqual({name: entry["name"] for name, entry in report["inputs"].items()},
                         {"raw_outputs": "p2_raw_outputs.jsonl", "samples": "samples.jsonl",
                          "catalog": "movie_documents.jsonl"})
        self.assertIn("overall", stdout.getvalue())
        before = output.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(rc.main(argv), 2)
        self.assertIn("already exists", stderr.getvalue())
        self.assertEqual(output.read_bytes(), before)

    def test_cli_reports_input_errors_without_writing(self):
        raw_path = self.write("raw.jsonl", [raw("assess_sufficiency", "x", "nope")])
        output = self.dir / "report.json"
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(rc.main(["--raw", str(raw_path), "--samples", str(self.samples),
                                      "--output", str(output)]), 2)
        self.assertIn("not in samples.jsonl", stderr.getvalue())
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
