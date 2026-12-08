"""Tests for the ranking repairs (src/agent/ranking_repair.py, decisions A19 and A18): off by default, and when a
run switches them on, used only for the cases they are defined for, with the strict verdict kept on record."""

import json
import unittest

from src.agent import controller as ctl
from src.agent import example
from src.agent import ranking_repair as rp
from src.agent.config import AgentConfig, ConfigError
from src.agent.decide import decide
from src.agent.manifest import PARSER_VERSION, agent_policy, controller_counts, manifest_episode
from src.agent.state import EpisodeState
from src.agent.trace import telemetry_record, to_trace_record

POOL = [5, 6, 7]


def rank_text(ids, closed=True):
    body = '{"action": "rank_candidates", "movie_ids": [' + ", ".join(str(i) for i in ids)
    return body + "]}" if closed else body + ", "


class Functions(unittest.TestCase):
    def test_written_ids_reads_only_delimited_numbers_of_a_ranking_action(self):
        self.assertEqual(rp.written_ids(rank_text([7, 5, 6])), [7, 5, 6])
        self.assertEqual(rp.written_ids('{"action": "rank_candidates", "movie_ids": [7, 5, 61'), [7, 5])  # 61 may be cut
        self.assertIsNone(rp.written_ids('Here you go: {"action": "rank_candidates", "movie_ids": [7]}'))
        self.assertIsNone(rp.written_ids('{"action": "explain_recommendations", "movie_ids": [7]}'))
        self.assertIsNone(rp.written_ids(None))

    def test_stop_rule_takes_a_complete_list_and_nothing_less(self):
        self.assertEqual(rp.stop_rule(rank_text([7, 5, 6, 6, 5]), POOL), [7, 5, 6])  # closed, extras after
        self.assertEqual(rp.stop_rule(rank_text([7, 5, 6, 7], closed=False), POOL), [7, 5, 6])  # cut off
        self.assertEqual(rp.stop_rule(rank_text([7, 5, 6], closed=False), POOL), [7, 5, 6])  # bracket never closed
        self.assertIsNone(rp.stop_rule(rank_text([7, 7, 5, 6]), POOL))  # a repeat before the list is complete
        self.assertIsNone(rp.stop_rule(rank_text([7, 5, 9, 6]), POOL))  # an unshown movie inside the first three
        self.assertIsNone(rp.stop_rule(rank_text([7, 5]), POOL))

    def test_completion_keeps_model_order_and_adds_the_rest_in_pool_order(self):
        pool = [40, 12, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20]  # shown order is not numeric order
        model = [12, 12, 3, 99, 4, 5, 6, 7, 8, 9, 10, 11]  # a repeat, an unshown movie, 40 and 20 missing
        self.assertEqual(rp.complete(rank_text(model), pool, 10), [12, 3, 4, 5, 6, 7, 8, 9, 10, 11, 40, 20])

    def test_completion_refuses_anything_but_a_well_formed_action_with_enough_shown_movies(self):
        pool = list(range(1, 13))
        self.assertIsNone(rp.complete(rank_text(pool[:9]), pool, 10))  # fewer than ten of the model's own
        self.assertIsNone(rp.complete(rank_text(pool, closed=False), pool, 10))  # not JSON
        self.assertIsNone(rp.complete(json.dumps({"action": "rank_candidates", "movie_ids": pool, "note": 1}), pool, 10))
        self.assertIsNone(rp.complete(json.dumps({"action": "rank_candidates", "movie_ids": [True] * 12}), pool, 10))
        # A pool smaller than ten is explained in full, so the model must supply all of it (repeats aside).
        self.assertIsNone(rp.complete(rank_text([7, 5]), POOL, 10))
        self.assertEqual(rp.complete(rank_text([7, 7, 5, 6]), POOL, 10), [7, 5, 6])

    def test_policies(self):
        pool = list(range(1, 13))
        complete_then_more = rank_text(pool + [1], closed=False)
        near_miss = rank_text(pool[:-1])
        self.assertIsNone(rp.repair_ranking(complete_then_more, pool, "off", 10))
        self.assertEqual(rp.repair_ranking(complete_then_more, pool, "stop_rule", 10), (pool, rp.STOP_RULE))
        self.assertIsNone(rp.repair_ranking(near_miss, pool, "stop_rule", 10))
        self.assertEqual(rp.repair_ranking(near_miss, pool, "stop_rule_and_completion", 10), (pool, rp.COMPLETION))
        # A closed list that is complete and then repeats could be completed too; the stop rule comes first.
        closed_extra = rank_text(pool + [1])
        self.assertEqual(rp.repair_ranking(closed_extra, pool, "stop_rule_and_completion", 10), (pool, rp.STOP_RULE))
        with self.assertRaises(ValueError):
            rp.repair_ranking(near_miss, pool, "lenient", 10)

    def test_config_default_is_off_and_values_are_checked(self):
        self.assertEqual(AgentConfig().ranking_repair, "off")
        with self.assertRaises(ConfigError):
            AgentConfig(ranking_repair="always")
        stored = AgentConfig().to_dict()
        del stored["ranking_repair"]  # a config stored before the field existed
        self.assertEqual(AgentConfig.from_dict(stored).ranking_repair, "off")


class ScriptedRank(example.DemoModel):
    """The demo model with a chosen ranking output: ``rank(shown_ids) -> text``, or an exception."""

    def __init__(self, rank):
        self.rank = rank

    def generate(self, prompt):
        if 'Output format: {"action": "rank_candidates"' in prompt:
            shown = [int(m[1]) for m in (example._LINE.match(line) for line in prompt.splitlines()) if m]
            return self.rank(shown)
        return super().generate(prompt)


def run(rank, repair="off"):
    config = AgentConfig(label="repair-test", ranking_repair=repair, explanation_failure_policy="template")
    request = {"profile_text": example.PROFILE, "history_movie_ids": example.HISTORY, "user_id": 3, "split": "validation",
               "clarifications": [{"question": "Which movie genres do you enjoy most?", "answer": "Thrillers."}]}
    return decide(request, model=ScriptedRank(rank), retriever=example.DemoRetriever(), catalog=example.CATALOG,
                  config=config)


def complete_then_more(shown):
    return rank_text(list(reversed(shown)) + shown[:3], closed=False)


def near_miss(shown):
    return rank_text(list(reversed(shown))[:-1])


class Controller(unittest.TestCase):
    def test_off_by_default_a_rejected_ranking_still_takes_the_b3_order(self):
        state = run(complete_then_more).state
        self.assertEqual(state.termination_reason, "fallback")
        self.assertEqual(state.ranked, state.initial_pool[: state.config.ranking_size])
        self.assertIsNone(telemetry_record(state)["ranking_repair"])
        self.assertEqual(agent_policy(state.config, timeout_ms=1000)["parser_version"], PARSER_VERSION)

    def test_stop_rule_uses_the_models_complete_list_and_keeps_the_strict_verdict(self):
        state = run(complete_then_more, "stop_rule").state
        pool = state.pool
        self.assertEqual(state.termination_reason, "recommend")
        self.assertEqual(state.ranked, list(reversed(pool))[: state.config.ranking_size])
        rank = [d for d in state.decisions if d["task"] == "rank_candidates"]
        self.assertEqual(len(rank), 1)
        self.assertEqual((rank[0]["valid"], rank[0]["error"]["code"], rank[0]["repair"]), (False, "invalid_action", "stop_rule"))
        event = next(e for e in state.events if e["action"] == "rank_candidates")
        self.assertEqual(event["ranking_repair"], "stop_rule")
        explained = next(e for e in state.events if e["action"] == "explain_recommendations")
        self.assertEqual([x["movie_id"] for x in explained["explanations"]], state.ranked[:10])
        counts = controller_counts(state)
        self.assertEqual((counts["invalid_action_count"], counts["repaired_ranking_count"]), (1, 1))
        self.assertEqual(telemetry_record(state)["ranking_repair"], "stop_rule")
        self.assertEqual(agent_policy(state.config, timeout_ms=1000)["parser_version"], f"{PARSER_VERSION}/stop_rule")

    def test_the_stop_rule_alone_does_not_complete_a_near_miss(self):
        self.assertEqual(run(near_miss, "stop_rule").state.termination_reason, "fallback")

    def test_completion_fills_a_near_miss_in_pool_order(self):
        state = run(near_miss, "stop_rule_and_completion").state
        expected = list(reversed(state.pool))[:-1] + [state.pool[0]]
        self.assertEqual(state.ranked, expected[: state.config.ranking_size])
        self.assertEqual(telemetry_record(state)["ranking_repair"], "completion")

    def test_unusable_text_and_failed_calls_still_fall_back(self):
        def raises(shown):
            raise TimeoutError("too slow")
        for rank in (lambda shown: "I would rather not.", raises):
            with self.subTest(rank=rank):
                state = run(rank, "stop_rule_and_completion").state
                self.assertEqual(state.termination_reason, "fallback")
                self.assertIsNone(telemetry_record(state)["ranking_repair"])

    def test_a_repaired_episode_round_trips_and_gives_a_valid_trace_and_manifest_entry(self):
        state = run(complete_then_more, "stop_rule").state
        again = EpisodeState.from_dict(json.loads(json.dumps(state.to_dict())))
        self.assertEqual(again.to_dict(), state.to_dict())
        trace = to_trace_record(state)
        self.assertEqual(trace["termination_reason"], "recommend")
        entry = manifest_episode(state, informative_answer_count=0, noninformative_answer_count=0, timed_out=False,
                                 latency_ms={"total": 1.0}, cost_usd=0.0)
        self.assertEqual(entry["invalid_action_count"], 1)
        self.assertNotIn("repaired_ranking_count", entry)  # not a manifest field until Member 2 adds one

    def test_a_valid_ranking_is_never_touched(self):
        exact = lambda shown: rank_text(list(reversed(shown)))
        on, off = run(exact, "stop_rule_and_completion").state, run(exact).state
        self.assertEqual(on.ranked, off.ranked)
        self.assertNotIn("repair", next(d for d in on.decisions if d["task"] == "rank_candidates"))


if __name__ == "__main__":
    unittest.main()
