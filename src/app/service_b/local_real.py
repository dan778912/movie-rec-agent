"""Local, GPU-free Service B resources for an end-to-end demo.

Real catalog, real embedding retrieval (cosine search over a cached embedding
matrix for the full ~21,333-movie catalog, no Chroma/GPU required) connected to
``src.agent.controller`` through the same ``ModelClient``/``Retriever``
protocols ``src/agent/decide.py`` defines.

The ranking/explanation step (``RealCatalogModel``) is an explicit, deterministic
placeholder for the not-yet-available Member 6 Qwen2.5-1.5B+LoRA checkpoint: no
GPU or trained checkpoint is available on this machine. It ranks real candidates
by genre/tag overlap with the user's real liked movies (parsed out of the real
profile text) and explains every pick with ``grounding.repair_text`` -- the
team's own always-grounded template -- so nothing here invents a fact. Replace
this module with the real checkpoint client and a Chroma-backed retriever once
both are available; ``src.agent.controller`` does not change either way.
"""
from __future__ import annotations

import re

import numpy as np

from src.agent.decide import RetrievalResult
from src.agent.grounding import repair_text
from src.profiles.agent_text import serialize_action
from src.retrieval.online import load_catalog

_CANDIDATE_LINE = re.compile(r"^\[(\d+)\] (.*?) \| genres: (.*?) \| tags: (.*)$")
_LIKED_ITEM = re.compile(r"genres: (.*?); tags: (.*?)\)")
_TASK = re.compile(r'Output format: \{"action": "(\w+)"')

QUERY_PROMPT = (
    "Instruct: Given a user's movie rating history, retrieve unseen movies that "
    "match the user's preferences.\nQuery: "
)


class QwenQueryEncoder:
    """Encodes a query with the same model/settings used to build the cached
    movie-document embedding index (Qwen/Qwen3-Embedding-0.6B), CPU only."""

    def __init__(self, model_id="Qwen/Qwen3-Embedding-0.6B",
                 revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
                 max_seq_length=2048, device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_id, revision=revision, device=device,
                                          trust_remote_code=False)
        self.model.max_seq_length = max_seq_length

    def encode_query(self, text: str) -> np.ndarray:
        vector = self.model.encode([text], prompt=QUERY_PROMPT, batch_size=1,
                                    convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vector, dtype=np.float32)[0]


class RealRetriever:
    """Real B3-style cosine retrieval over the real catalog, backed by a cached
    embedding matrix instead of a live Chroma server."""

    index_version = "local-real-qwen3-embedding-v1"

    def __init__(self, documents_path, index_npz_path, encoder=None, pool_size=50):
        self.catalog = load_catalog(documents_path)
        self.encoder = encoder or QwenQueryEncoder()
        data = np.load(index_npz_path)
        movie_ids, vectors = data["movie_ids"], data["vectors"].astype(np.float32)
        if set(movie_ids.tolist()) != set(self.catalog):
            raise ValueError("Embedding index and catalog movie IDs disagree")
        order = np.argsort(movie_ids)
        self._movie_ids = movie_ids[order]
        self._vectors = vectors[order]
        self.pool_size = pool_size

    def check_health(self):
        return True

    def initial_pool(self, *, profile_text, clarifications, history_movie_ids):
        updates = "\n".join(f"Answer: {t['answer']}\nQuestion: {t['question']}"
                             for t in reversed(clarifications))
        query = (updates + "\n" + profile_text) if updates else profile_text
        if not query.strip():
            query = "Movie recommendations"
        return self.search(query=query, exclude_movie_ids=history_movie_ids, max_new=self.pool_size)

    def search(self, *, query, exclude_movie_ids, max_new):
        if not isinstance(query, str) or not query.strip() or type(max_new) is not int or max_new <= 0:
            raise ValueError("Search requires a nonempty query and positive max_new")
        excluded = set(exclude_movie_ids)
        vector = self.encoder.encode_query(query)
        scores = self._vectors @ vector
        order = np.argsort(-scores)
        picked = []
        for idx in order:
            movie_id = int(self._movie_ids[idx])
            if movie_id in excluded:
                continue
            picked.append(movie_id)
            if len(picked) == max_new:
                break
        return RetrievalResult(picked, self.index_version)


def _extract_liked(profile_text: str) -> tuple[set[str], set[str]]:
    genres, tags = set(), set()
    for genre_text, tag_text in _LIKED_ITEM.findall(profile_text):
        genres |= {x.strip() for x in genre_text.split(",") if x.strip()}
        tags |= {x.strip() for x in tag_text.split(",") if x.strip()}
    return genres, tags


def _action(task: str, **fields) -> str:
    return serialize_action({"action": task, **fields})


class RealCatalogModel:
    """Deterministic, catalog-grounded placeholder for the not-yet-available Member 6
    checkpoint. See module docstring."""

    def generate(self, prompt: str) -> str:
        match = _TASK.search(prompt)
        if not match:
            raise ValueError("Could not find a task in the prompt")
        task = match.group(1)
        shown = [m for m in (_CANDIDATE_LINE.match(line) for line in prompt.splitlines()) if m]
        candidates = {
            int(m[1]): {
                "movie_id": int(m[1]),
                "title": m[2],
                "genres": [g.strip() for g in m[3].split(",") if g.strip()],
                "tags": [t.strip() for t in m[4].split(",") if t.strip()],
            }
            for m in shown
        }
        liked_genres, liked_tags = _extract_liked(prompt)

        if task == "assess_sufficiency":
            return _action(task, sufficient="None so far." not in prompt)
        if task == "ask_clarification":
            return _action(task, question="Which genres or moods are you most in the mood for tonight?")
        if task == "evaluate_candidates":
            return _action(task, pool_sufficient=True)
        if task == "retrieve_candidates":
            query = ("movies matching " + ", ".join(sorted(liked_genres))) if liked_genres else "popular movies"
            return _action(task, query=query)
        if task == "rank_candidates":
            def overlap_key(movie_id):
                movie = candidates[movie_id]
                score = 2 * len(set(movie["genres"]) & liked_genres) + len(set(movie["tags"]) & liked_tags)
                return (-score, movie_id)
            return _action(task, movie_ids=sorted(candidates, key=overlap_key))
        if task == "explain_recommendations":
            explanations = [{"movie_id": movie_id, "text": repair_text(candidates[movie_id])}
                             for movie_id in candidates]
            return _action(task, explanations=explanations)
        raise ValueError(f"Unknown task: {task}")
