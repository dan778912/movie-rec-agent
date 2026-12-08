"""Limits and policies for the agent controller.

**Every default below is UNRATIFIED.** None has been approved by the team. Each is a proposal
taken from a named source, so changing one is a configuration change, not a code change.
``docs/member4_agent_decisions.md`` lists each open decision and what the code does meanwhile.

The values are stored inside every :class:`~src.agent.state.EpisodeState`, so a conversation that
pauses for a clarification answer keeps the limits it started with, and a trace shows exactly
which limits produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

# What to do when a budget runs out while the latest judgment is still "no":
#   fallback_b3_order   - Member 2's proposed v1 contract: rank the frozen B3 order and mark the
#                         trace ``termination_reason: "fallback"``.
#   rank_available_pool - Member 1 / midterm section 3.4: "proceed to ranking the available
#                         candidates", ranked by the model over the current pool.
# These two rules conflict and neither has been ratified (decision A1).
EXHAUSTION_POLICIES = ("fallback_b3_order", "rank_available_pool")

# What to do with an explanation the grounding screen marks "unsupported" (decision A4/A15):
#   off     - do not screen (development only; recorded as "unchecked")
#   flag    - keep the model's text, record the problems (default: changes nothing, hides nothing)
#   repair  - replace that explanation with a text built only from the movie's displayed catalog fields
#   reject  - treat the whole explanation as unusable (retries, then the episode ends "failed")
GROUNDING_POLICIES = ("off", "flag", "repair", "reject")

# What to do when the explanation step has no usable model output at all (invalid or cut-off JSON, the
# wrong movies, a timeout, or every retry rejected under grounding_policy="reject"):
#   fail     - the episode ends "failed": no trace, an explicit error, and Member 3's offline runner then
#              marks the whole run incomplete (default: the behaviour before this setting existed)
#   template - keep the model's ranking and write the ten explanations from each movie's own displayed
#              catalog fields (``repair_text``); the episode is recorded as using them (decision A4)
EXPLANATION_FAILURE_POLICIES = ("fail", "template")

# What to do with a ranking the strict parser rejects (decisions A19 and A18, src/agent/ranking_repair.py):
#   off                      - the B3 fallback, as before (default)
#   stop_rule                - accept the model's list up to the point where every shown movie is listed once
#   stop_rule_and_completion - also complete a well-formed near miss: model order, then the missing movies in
#                              the order shown
# A repaired ranking keeps its strict verdict in the record and is labelled, so it is counted separately.
RANKING_REPAIRS = ("off", "stop_rule", "stop_rule_and_completion")

# Fields added after the first stored states existed, with the value that reproduces the behaviour
# those states ran under. ``from_dict`` fills only these when absent; every other field stays required.
_ADDED_LATER = {"explanation_failure_policy": "fail", "ranking_repair": "off"}

# The product shows ten recommendations, and the shared validator requires exactly this many
# explanations (or fewer only when fewer movies are ranked).
EXPLAINED_MOVIES = 10


class ConfigError(ValueError):
    """Raised when a limit or policy value is invalid."""


def _require_int(name: str, value, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class AgentConfig:
    # Free-text provenance recorded in traces. Rename it when you freeze a real configuration.
    label: str = "unratified-defaults"

    # Source for the next three: Member 1's training design (midterm section 3.4):
    # at most 2 questions, 1 wider retrieval, a pool growing from 50 to at most 100.
    max_clarifications: int = 2
    max_retrievals: int = 1
    max_pool_size: int = 100

    # Source: proposed v1 contract, "at most eight control events". Eight is exactly the worst
    # case of the budgets above: 3 assessments + 2 questions + 2 pool evaluations + 1 retrieval.
    max_control_events: int = 8

    # Source: proposed v1 contract. The ranking event lists the final prediction's 50 movies.
    # Explanations cover the first ``min(10, ranking size)`` of them; that ten is fixed by the
    # contract and by Member 1's shared validator, so it is derived (``explain_count``), not set.
    ranking_size: int = 50

    # See EXHAUSTION_POLICIES. The default is the one Member 2's proposed validator can accept,
    # NOT a team decision.
    exhaustion_policy: str = "fallback_b3_order"

    # Extra attempts allowed after an unusable model output at the same step. 0 means the first
    # unusable output goes straight to the fallback. With greedy decoding a retry repeats the same
    # prompt and would usually produce the same output, so 0 is the least presumptuous default.
    max_invalid_actions_per_step: int = 0

    # The ask prompt says "Do not repeat a question". When True the controller enforces it.
    reject_repeated_questions: bool = True

    # See GROUNDING_POLICIES. Unratified: nobody has said what should happen to an ungrounded
    # explanation, so the default records it and changes nothing.
    grounding_policy: str = "flag"

    # See EXPLANATION_FAILURE_POLICIES. Unratified and OFF by default: "template" is a proposal for
    # Member 2 to accept (it changes what counts as a valid export), so nothing changes until it is chosen.
    explanation_failure_policy: str = "fail"

    # See RANKING_REPAIRS. Unratified and OFF by default: Member 2 decides whether a run may use either repair
    # (A19, A18). Measured on Member 3's provisional runs in docs/results/member4_run_review_v1.
    ranking_repair: str = "off"

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ConfigError("label must be a nonempty string")
        for name in ("max_clarifications", "max_retrievals", "max_invalid_actions_per_step"):
            _require_int(name, getattr(self, name), 0)
        for name in ("max_pool_size", "max_control_events", "ranking_size"):
            _require_int(name, getattr(self, name), 1)
        if self.exhaustion_policy not in EXHAUSTION_POLICIES:
            raise ConfigError(f"exhaustion_policy must be one of {EXHAUSTION_POLICIES}")
        if self.grounding_policy not in GROUNDING_POLICIES:
            raise ConfigError(f"grounding_policy must be one of {GROUNDING_POLICIES}")
        if self.explanation_failure_policy not in EXPLANATION_FAILURE_POLICIES:
            raise ConfigError(f"explanation_failure_policy must be one of {EXPLANATION_FAILURE_POLICIES}")
        if self.ranking_repair not in RANKING_REPAIRS:
            raise ConfigError(f"ranking_repair must be one of {RANKING_REPAIRS}")
        if type(self.reject_repeated_questions) is not bool:
            raise ConfigError("reject_repeated_questions must be a Boolean")

    @property
    def explain_count(self) -> int:
        """How many top-ranked movies get an explanation (the contract's ``min(10, required_count)``)."""
        return min(EXPLAINED_MOVIES, self.ranking_size)

    @property
    def worst_case_control_events(self) -> int:
        """Control events needed to use every budget: (asks + 1) assessments, asks, (retrievals + 1)
        pool evaluations and the retrievals themselves."""
        return 2 * self.max_clarifications + 2 * self.max_retrievals + 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> "AgentConfig":
        """Strict loader: every field must be present, so a stored state never silently picks up
        a newer default. The one exception is ``_ADDED_LATER``: a state stored before such a field existed
        loads with the value that reproduces how it ran."""
        if not isinstance(data, dict):
            raise ConfigError("config must be an object")
        data = {**{name: value for name, value in _ADDED_LATER.items() if name not in data}, **data}
        expected = set(cls.__dataclass_fields__)
        if set(data) != expected:
            missing, extra = sorted(expected - set(data)), sorted(set(data) - expected)
            raise ConfigError(f"config fields differ: missing {missing}, unexpected {extra}")
        return cls(**data)
