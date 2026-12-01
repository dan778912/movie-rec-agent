"""Tests for src.app.service_b.local_real: the GPU-free real-catalog retriever and the
deterministic placeholder ranking model used for the Service A/B integration demo.

A stub encoder stands in for the real Qwen3 query encoder so these tests run fast and
offline; the fixtures under tests/fixtures/local_real are a tiny hand-built catalog/index,
not the real ~21,333-movie catalog.
"""

import json
import unittest
from pathlib import Path

import numpy as np

from src.app.service_b.local_real import RealCatalogModel, RealRetriever
from src.profiles.agent_text import render_prompt

FIXTURES = Path(__file__).parent / "fixtures" / "local_real"


class StubEncoder:
    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)
        self.queries = []

    def encode_query(self, text):
        self.queries.append(text)
        return self.vector


class RealRetrieverTests(unittest.TestCase):
    def test_initial_pool_orders_by_cosine_and_excludes_history(self):
        encoder = StubEncoder([1.0, 0.0])  # closest to movie 1, then 3, then 2
        retriever = RealRetriever(FIXTURES / "movie_documents.jsonl", FIXTURES / "index.npz",
                                   encoder=encoder, pool_size=10)
        result = retriever.initial_pool(profile_text="likes action movies", clarifications=[],
                                         history_movie_ids=[1])
        self.assertEqual(result.movie_ids, [3, 2])  # movie 1 excluded as watched
        self.assertEqual(result.index_version, RealRetriever.index_version)
        self.assertEqual(encoder.queries, ["likes action movies"])

    def test_search_respects_max_new_and_exclusions(self):
        encoder = StubEncoder([0.0, 1.0])  # closest to movie 2, then 3, then 1
        retriever = RealRetriever(FIXTURES / "movie_documents.jsonl", FIXTURES / "index.npz", encoder=encoder)
        result = retriever.search(query="sad drama", exclude_movie_ids=[2], max_new=1)
        self.assertEqual(result.movie_ids, [3])

    def test_catalog_and_index_mismatch_is_rejected(self):
        bad_index = FIXTURES / "bad_index.npz"
        np.savez(bad_index, movie_ids=np.array([1, 2], dtype=np.int64),
                 vectors=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        try:
            with self.assertRaises(ValueError):
                RealRetriever(FIXTURES / "movie_documents.jsonl", bad_index, encoder=StubEncoder([1.0, 0.0]))
        finally:
            bad_index.unlink()


CANDIDATES = [
    {"movie_id": 1, "title": "Alpha (2001)", "genres": ["Action"], "tags": ["chase", "fast"]},
    {"movie_id": 2, "title": "Beta (2002)", "genres": ["Drama"], "tags": ["slow", "sad"]},
    {"movie_id": 3, "title": "Gamma (2003)", "genres": ["Action", "Comedy"], "tags": ["chase", "funny"]},
]
LIKED_ACTION_PROFILE = (
    "Highly rated movies: Alpha (2001) (5/5; genres: Action; tags: chase, fast)."
)


class RealCatalogModelTests(unittest.TestCase):
    def setUp(self):
        self.model = RealCatalogModel()

    def test_asks_once_then_proceeds(self):
        first = json.loads(self.model.generate(render_prompt("assess_sufficiency", LIKED_ACTION_PROFILE, [])))
        self.assertEqual(first, {"action": "assess_sufficiency", "sufficient": False})
        turns = [{"question": "What mood?", "answer": "Action"}]
        second = json.loads(self.model.generate(render_prompt("assess_sufficiency", LIKED_ACTION_PROFILE, turns)))
        self.assertEqual(second, {"action": "assess_sufficiency", "sufficient": True})

    def test_evaluate_candidates_is_always_sufficient(self):
        out = json.loads(self.model.generate(
            render_prompt("evaluate_candidates", LIKED_ACTION_PROFILE, [], candidates=CANDIDATES)))
        self.assertEqual(out, {"action": "evaluate_candidates", "pool_sufficient": True})

    def test_rank_candidates_prefers_genre_and_tag_overlap(self):
        out = json.loads(self.model.generate(
            render_prompt("rank_candidates", LIKED_ACTION_PROFILE, [], candidates=CANDIDATES)))
        self.assertEqual(out["action"], "rank_candidates")
        self.assertEqual(set(out["movie_ids"]), {1, 2, 3})
        self.assertEqual(out["movie_ids"][0], 1)  # exact genre+tag match for the liked movie's own genre/tags
        self.assertEqual(out["movie_ids"][-1], 2)  # no overlap at all with liked genres/tags

    def test_explanations_are_grounded_in_the_shown_candidate_fields(self):
        out = json.loads(self.model.generate(
            render_prompt("explain_recommendations", LIKED_ACTION_PROFILE, [], candidates=CANDIDATES[:2])))
        self.assertEqual(out["action"], "explain_recommendations")
        explanations = {e["movie_id"]: e["text"] for e in out["explanations"]}
        self.assertEqual(set(explanations), {1, 2})
        self.assertIn("Action", explanations[1])
        self.assertIn("Drama", explanations[2])

    def test_unknown_task_raises(self):
        with self.assertRaises(ValueError):
            self.model.generate('Output format: {"action": "nonsense"}')


if __name__ == "__main__":
    unittest.main()
