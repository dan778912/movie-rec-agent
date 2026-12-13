"""Two proposed repairs for a ranking the strict parser rejected. **Off by default** (``ranking_repair="off"``).

Neither is adopted: Member 2 decides (decisions A19 and A18). They exist so a run can switch them on without a code
change, and so the run review can count, with the same code, what they would accept.

* **Stop rule (A19).** Read the model's list only up to the point where every shown movie has been listed once. It
  applies when the output starts as a ranking action and its first ``len(pool)`` IDs are exactly the shown pool in some
  order, whatever follows (more IDs, a cut-off at the token limit, a missing bracket). No movie choice changes: the
  result is the model's own complete list. It is the same as stopping generation at that point.
* **Ranking completion (A18).** For a well-formed ranking action (one JSON object with exactly ``action`` and
  ``movie_ids``, a list of integers) whose list is not an exact ordering of the pool: keep the model's order, drop
  repeats and movies that were not shown, then add the missing movies in the order the prompt showed them. It applies
  only when the model's own list supplies at least ``min_kept`` shown movies (the controller uses the ten that get
  explanations), so the explained top ten is always the model's choice and never the B3 order relabelled.

Anything else is not repaired and takes the B3 fallback as before. A repaired ranking keeps its strict verdict in the
record (``valid: false`` and the error) and is labelled with the repair, so it can be counted separately.
"""

from __future__ import annotations

import json
import re

from src.agent.config import RANKING_REPAIRS

STOP_RULE = "stop_rule"
COMPLETION = "completion"

_PREFIX = re.compile(r'\A\s*\{\s*"action"\s*:\s*"rank_candidates"\s*,\s*"movie_ids"\s*:\s*\[')
_NEXT_ID = re.compile(r"\s*(-?\d+)\s*(?:,|(?=\]))")


def written_ids(text: str) -> list[int] | None:
    """The IDs a ranking action lists, in order, read only while each is followed by a comma or the closing bracket
    (so a number cut off mid-way is not read). None when the text does not start as a ranking action."""
    if not isinstance(text, str):
        return None
    start = _PREFIX.match(text)
    if not start:
        return None
    ids, position = [], start.end()
    while True:
        found = _NEXT_ID.match(text, position)
        if not found:
            return ids
        ids.append(int(found.group(1)))
        position = found.end()


def stop_rule(text: str, pool: list[int]) -> list[int] | None:
    """The model's first ``len(pool)`` IDs when they are exactly the shown pool in some order, else None."""
    ids = written_ids(text)
    if ids is None or len(ids) < len(pool):
        return None
    prefix = ids[: len(pool)]
    return prefix if len(set(prefix)) == len(pool) and set(prefix) == set(pool) else None


def complete(text: str, pool: list[int], min_kept: int) -> list[int] | None:
    """The model's order without repeats or unshown movies, then the missing movies in pool order; None when the
    output is not a well-formed ranking action or supplies fewer than ``min_kept`` shown movies."""
    try:
        action = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    if not (isinstance(action, dict) and set(action) == {"action", "movie_ids"} and action["action"] == "rank_candidates"):
        return None
    ids = action["movie_ids"]
    if not (isinstance(ids, list) and all(type(value) is int for value in ids)):
        return None
    shown, kept = set(pool), []
    for movie_id in ids:
        if movie_id in shown and movie_id not in kept:
            kept.append(movie_id)
    if len(kept) < min(min_kept, len(pool)):
        return None
    kept_set = set(kept)
    return kept + [movie_id for movie_id in pool if movie_id not in kept_set]


def repair_ranking(text: str, pool: list[int], policy: str, min_kept: int) -> tuple[list[int], str] | None:
    """The repaired ranking and which repair made it, or None. ``policy`` is ``AgentConfig.ranking_repair``."""
    if policy not in RANKING_REPAIRS:
        raise ValueError(f"unknown ranking_repair {policy!r}")
    if policy == "off":
        return None
    ranking = stop_rule(text, pool)
    if ranking is not None:
        return ranking, STOP_RULE
    if policy == "stop_rule_and_completion":
        ranking = complete(text, pool, min_kept)
        if ranking is not None:
            return ranking, COMPLETION
    return None
