import unittest

import json

from src.agent.config import AgentConfig
from src.app.service_b.checkpoint_smoke import _exercise_ranking_fallback, _validation_kwargs


class CheckpointSmokeTest(unittest.TestCase):
    def test_validation_bindings_come_from_displayed_state(self):
        ids = [7, 9]
        self.assertEqual(
            _validation_kwargs({"task": "rank_candidates", "state": {"candidate_movie_ids": ids}}),
            {"pool_ids": ids},
        )
        self.assertEqual(
            _validation_kwargs(
                {"task": "explain_recommendations", "state": {"candidate_movie_ids": ids}}
            ),
            {"explain_ids": ids},
        )

    def test_clarification_validation_uses_prior_questions(self):
        row = {
            "task": "ask_clarification",
            "state": {"clarifications": [{"question": "Which genre?", "answer": "Comedy"}]},
        }
        self.assertEqual(_validation_kwargs(row), {"previous_questions": ["Which genre?"]})

    def test_real_rank_output_replay_exercises_exact_original_order_fallback(self):
        row = {"state": {"profile_text": "Comedy", "candidate_movie_ids": list(range(1, 101))}}
        raw = json.dumps({"action": "rank_candidates", "movie_ids": list(range(1, 100))})
        result = _exercise_ranking_fallback(row, raw, AgentConfig().to_dict())
        self.assertEqual(result["termination_reason"], "fallback")
        self.assertEqual(result["invalid_decision_codes"], ["unbound_ids"])
        self.assertTrue(result["ranking_is_exact_original_b3_order"])
        self.assertEqual(result["ranking_count"], 50)


if __name__ == "__main__":
    unittest.main()
