"""Review a Service B offline run with the controller's own parser, and pick real trace examples.

Reads the three files Member 3's offline runner writes for each checkpoint (``telemetry.jsonl``,
``p2_trace.jsonl`` and ``p2.jsonl``, joined by ``user_id``) and does four things. None of them changes a
recorded verdict or a ranking.

1. **Parser re-check.** Every model output in ``model_call_audit`` is parsed again with
   :func:`src.agent.actions.parse_model_output`, in the context the controller had at that step (the pool
   shown for a ranking, the final top ten for explanations, the earlier questions for a question). Any
   verdict or reason code that differs from the recorded one is listed.
2. **Safe-failure checks.** Every fallback episode must recommend exactly the frozen B3 order, and every
   accepted ranking must be the final list.
3. **Ranking diagnosis.** Each rejected ranking is put in one class (see :func:`ranking_diagnosis`), and two
   proposals are counted as what-ifs only: the stop rule (A19: read a ranking only up to the point where
   every shown movie has been listed once) and labelled ranking completion (A18).
4. **Trace examples.** One real episode for each path in Member 2's acceptance checklist (C1 model-driven
   controls, C2 safe failures, C4 grounded explanations), taken from the run where that path is most common.

With ``--what-if-dir`` it also writes, per run, the prediction file each repair setting would have produced
(``<label>.stop_rule.p2.jsonl`` and ``<label>.stop_rule_and_completion.p2.jsonl``), using the controller's own repair
code (:mod:`src.agent.ranking_repair`) on the recorded outputs. Only rankings change; explanations and traces are not
regenerated, so these are what-if files for comparison, never an export.

Usage::

    python3 -m src.agent.run_review --run step750=DIR [--run step1000=DIR ...] --output-dir OUT [--what-if-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from src.agent import raw_output_check as rc
from src.agent import ranking_repair as rp
from src.agent.actions import AgentActionError, parse_model_output
from src.agent.config import EXPLAINED_MOVIES
from src.agent.grounding import PASSED_SCREEN, UNSUPPORTED

SCHEMA_VERSION = "p2-run-review-v1"
RUN_FILES = ("telemetry.jsonl", "p2_trace.jsonl", "p2.jsonl")
DEFAULT_MAX_NEW_TOKENS = 1024
EXAMPLE_TEXT_CHARS = 6000
RANK, EXPLAIN, ASK = "rank_candidates", "explain_recommendations", "ask_clarification"
FLAGGED_COLUMNS = ("checkpoint", "user_id", "position", "movie_id", "status", "problem_codes", "problem_details", "text")

# Ranking classes, in the order they are reported.
ACCEPTED = "accepted"
COMPLETE_THEN_KEPT_GOING = "complete_then_kept_going"
NEAR_MISS = "near_miss"
CUT_OFF_INCOMPLETE = "cut_off_incomplete"
NOT_PARSEABLE = "not_parseable"
NO_OUTPUT = "no_output"
RANK_CLASSES = (ACCEPTED, COMPLETE_THEN_KEPT_GOING, NEAR_MISS, CUT_OFF_INCOMPLETE, NOT_PARSEABLE, NO_OUTPUT)

WHAT_IF_POLICIES = ("stop_rule", "stop_rule_and_completion")


# --- inputs ---------------------------------------------------------------------------------


def _rows_by_user(path: Path) -> dict[int, dict]:
    rows = {}
    for number, row in rc._jsonl(path):
        user_id = row.get("user_id")
        if type(user_id) is not int:
            raise rc.InputError(f"{path.name} line {number}: missing an integer user_id")
        if user_id in rows:
            raise rc.InputError(f"{path.name} line {number}: user {user_id} appears twice")
        rows[user_id] = row
    return rows


def load_run(directory: Path) -> tuple[dict[int, dict], dict]:
    """The run's episodes keyed by user, and the identity (name and SHA-256) of each file read."""
    paths = {name: directory / name for name in RUN_FILES}
    absent = [name for name, path in paths.items() if not path.is_file()]
    if absent:
        raise rc.InputError(f"{directory.name}: missing {absent}")
    telemetry, traces, predictions = (_rows_by_user(paths[name]) for name in RUN_FILES)
    if not telemetry.keys() == traces.keys() == predictions.keys():
        raise rc.InputError(f"{directory.name}: the three files do not cover the same users")
    episodes = {}
    for user_id in sorted(telemetry):
        ranking = [item["movie_id"] for item in sorted(predictions[user_id]["recommendations"], key=lambda item: item["rank"])]
        episodes[user_id] = {"user_id": user_id, "telemetry": telemetry[user_id], "trace": traces[user_id],
                             "prediction": predictions[user_id], "ranking": ranking}
    return episodes, {name: rc._file_identity(path) for name, path in paths.items()}


def model_steps(episode: dict) -> list[dict]:
    """Each model decision joined to its call record: the raw text, latency, output tokens, call error.

    The k-th decision with ``source: "model"`` is the k-th model call; a recorded hash that does not match
    the call's hash means the files do not belong together.
    """
    record = episode["telemetry"]
    decisions = [d for d in record["telemetry"]["decisions"] if d["source"] == "model"]
    calls = sorted(record["model_call_audit"], key=lambda call: call["call"])
    if len(decisions) != len(calls):
        raise rc.InputError(f"user {episode['user_id']}: {len(decisions)} model decisions but {len(calls)} model calls")
    steps = []
    for decision, call in zip(decisions, calls):
        if decision.get("raw_sha256") and decision["raw_sha256"] != call.get("raw_sha256"):
            raise rc.InputError(f"user {episode['user_id']}: decision {decision['index']} does not match call {call['call']}")
        error = decision.get("error") or {}
        steps.append({
            "index": decision["index"],
            "task": decision["task"],
            "recorded_valid": decision["valid"],
            "recorded_code": error.get("code") if isinstance(error, dict) else str(error),
            "parsed": decision.get("parsed"),
            "raw_text": call.get("raw_text"),
            "raw_sha256": call.get("raw_sha256"),
            "latency_ms": call.get("latency_ms"),
            "output_tokens": (call.get("worker_metrics") or {}).get("output_tokens"),
            "call_error": f"{call['error_type']}: {call.get('error_message')}" if call.get("error_type") else None,
        })
    return steps


# --- checks ---------------------------------------------------------------------------------


def recheck(episode: dict, steps: list[dict]) -> list[dict]:
    """The parser's verdict for each model output, in the context the controller had at that step."""
    config = episode["telemetry"]["telemetry"]["config"]
    pool = episode["trace"]["final_candidate_movie_ids"]
    top_ten = episode["ranking"][:10]
    previous_questions, results = [], []
    for step in steps:
        if step["raw_text"] is None:
            results.append({**step, "checked": False, "valid": None, "code": None, "agrees": None})
            continue
        context = {}
        if step["task"] == RANK:
            context["pool_ids"] = list(pool)
        elif step["task"] == EXPLAIN:
            context["explain_ids"] = list(top_ten)
        elif step["task"] == ASK:
            context["previous_questions"] = list(previous_questions)
            context["reject_repeated_questions"] = config.get("reject_repeated_questions", True)
        try:
            parse_model_output(step["raw_text"], step["task"], **context)
            valid, code = True, None
        except AgentActionError as error:
            valid, code = False, error.code
        agrees = valid == step["recorded_valid"] and (valid or code == step["recorded_code"])
        results.append({**step, "checked": True, "valid": valid, "code": code, "agrees": agrees})
        if step["task"] == ASK and step["recorded_valid"] and isinstance(step["parsed"], dict):
            previous_questions.append(step["parsed"]["question"])
    return results


def ranking_diagnosis(step: dict, pool: list[int], max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                      min_kept: int = EXPLAINED_MOVIES) -> dict:
    """One class for a ranking step, plus what the two repairs would do with it (what-if only), decided by the
    controller's own repair code (:mod:`src.agent.ranking_repair`).

    ``complete_then_kept_going``: the first len(pool) IDs are an exact ordering of the shown pool, but the model
    went on writing. The stop rule (A19) would accept exactly that prefix, so no movie choice changes.
    ``near_miss``: a well-formed list with missing, repeated or unshown IDs; ranking completion (A18) applies when the
    model's list supplies at least ``min_kept`` shown movies (``completion``).
    ``cut_off_incomplete``: not closed (or stopped at the token cap) and not complete before that.
    """
    text = step["raw_text"]
    at_cap = bool(step["output_tokens"] and step["output_tokens"] >= max_new_tokens)
    result = {"class": None, "at_token_cap": at_cap, "stop_rule": False, "completion": False}
    if text is None:
        result["class"] = NO_OUTPUT
        return result
    if step["recorded_valid"]:
        result["class"] = ACCEPTED
        return result
    written = rp.written_ids(text)
    result["ids_written"] = None if written is None else len(written)
    if rp.stop_rule(text, pool) is not None:
        result.update({"class": COMPLETE_THEN_KEPT_GOING, "stop_rule": True})
        return result
    try:
        action = json.loads(text)
        ids = action["movie_ids"]
        well_formed = isinstance(ids, list) and all(type(value) is int for value in ids)
    except (json.JSONDecodeError, KeyError, TypeError):
        well_formed = False
    if well_formed:
        counts, shown = Counter(ids), set(pool)
        result.update({
            "class": NEAR_MISS, "completion": rp.complete(text, pool, min_kept) is not None, "given": len(ids),
            "missing": sum(1 for movie_id in pool if movie_id not in counts),
            "repeated": sum(count - 1 for count in counts.values() if count > 1),
            "unshown": sum(1 for movie_id in counts if movie_id not in shown),
        })
    else:
        result["class"] = CUT_OFF_INCOMPLETE if (at_cap or rc._unclosed(text)) else NOT_PARSEABLE
    return result


def safety_checks(episode: dict, steps: list[dict]) -> dict:
    """Fallback episodes recommend exactly the B3 order; accepted rankings are the final list."""
    tel, trace, ranking = episode["telemetry"]["telemetry"], episode["trace"], episode["ranking"]
    if tel["termination_reason"] == "fallback":
        return {"kind": "fallback_is_exact_b3", "ok": ranking == trace["initial_candidate_movie_ids"][: len(ranking)]}
    accepted = [s for s in steps if s["task"] == RANK and s["recorded_valid"]]
    if accepted:
        return {"kind": "accepted_ranking_is_final", "ok": ranking == accepted[-1]["parsed"]["movie_ids"][: len(ranking)]}
    return {"kind": "other", "ok": True}


def grounding_results(episode: dict) -> dict[int, dict]:
    """The screen's result per explained movie (last attempt), for model-written explanations only."""
    tel = episode["telemetry"]["telemetry"]
    if tel["explanation_source"] != "model" or not tel["grounding"]:
        return {}
    return {result["movie_id"]: result for result in tel["grounding"][-1]["results"]}


def explanation_texts(episode: dict) -> list[dict]:
    explain = [e for e in episode["trace"]["events"] if e["action"] == EXPLAIN]
    return explain[-1]["explanations"] if explain else []


def reason_code(reason: str) -> str:
    """The trigger code in a fallback reason: ``invalid_action:<task>:<code>`` gives the code,
    ``model_error:<task>`` gives ``model_error``, anything else is returned as it is."""
    parts = reason.split(":")
    if parts[0] == "model_error":
        return "model_error"
    return parts[-1] if parts[0] == "invalid_action" and len(parts) == 3 else reason


def episode_tags(episode: dict, steps: list[dict], rank_class: str | None) -> list[str]:
    tel = episode["telemetry"]["telemetry"]
    tags = []
    if tel["clarifications_used"]:
        tags.append(f"clarifications:{tel['clarifications_used']}")
    if tel["retrievals_used"]:
        tags.append("wider_retrieval")
    if tel["termination_reason"] == "recommend":
        tags.append("model_ranking_accepted")
    elif tel["reason"]:
        tags.append(f"fallback:{reason_code(tel['reason'])}")
    if rank_class:
        tags.append(f"ranking:{rank_class}")
    tags.append(f"explanations:{tel['explanation_source']}")
    if tel["explanation_fallback_reason"]:
        tags.append(f"explanation_fallback:{reason_code(tel['explanation_fallback_reason'])}")
    if any(r["status"] == UNSUPPORTED for r in grounding_results(episode).values()):
        tags.append("grounding:unsupported")
    return tags


# --- examples -------------------------------------------------------------------------------

# (kind, checklist item, what it shows, predicate over the episode's tags)
EXAMPLE_KINDS = (
    ("model_ranking_accepted", "C1",
     "The model judged the profile and the pool sufficient, its ranking was accepted and it wrote the explanations.",
     lambda tags: "model_ranking_accepted" in tags and "explanations:model" in tags and not any(t.startswith("clarifications") for t in tags)),
    ("two_clarifications", "C1", "The model asked two different questions and the simulator answered both.",
     lambda tags: "clarifications:2" in tags),
    ("wider_retrieval", "C1", "The model judged the pool insufficient, wrote a search query, and the pool grew.",
     lambda tags: "wider_retrieval" in tags and "explanations:model" in tags),
    ("fallback_ranking_skipped_movies", "C2",
     "The ranking left out shown movies (unbound_ids); the exact B3 order was used.",
     lambda tags: "fallback:unbound_ids" in tags and f"ranking:{NEAR_MISS}" in tags),
    ("fallback_ranking_complete_then_kept_going", "C2",
     "The ranking listed every shown movie once, then kept writing to the token limit, so it was rejected; the "
     "exact B3 order was used. The proposed stop rule (A19) would have accepted it.",
     lambda tags: f"ranking:{COMPLETE_THEN_KEPT_GOING}" in tags),
    ("fallback_ranking_cut_off", "C2",
     "The ranking repeated movies until it was cut off before listing them all; the exact B3 order was used.",
     lambda tags: f"ranking:{CUT_OFF_INCOMPLETE}" in tags),
    ("fallback_repeated_question", "C2", "The second question repeated the first; the exact B3 order was used.",
     lambda tags: "fallback:repeated_question" in tags),
    ("fallback_model_timeout", "C2",
     "The ranking call timed out; the exact B3 order was used and the explanations came from catalog metadata.",
     lambda tags: "fallback:model_error" in tags),
    ("explanation_fallback_invalid_output", "C2",
     "The model's explanations did not cover the shown top ten; the ranking was kept and the explanations were "
     "written from catalog metadata.",
     lambda tags: "explanation_fallback:unbound_ids" in tags or "explanation_fallback:invalid_action" in tags),
    ("grounding_unsupported", "C4",
     "An explanation the screen flagged as unsupported, kept unchanged under the flag policy for the human audit.",
     lambda tags: "grounding:unsupported" in tags),
)


def _example(kind: str, item: str, why: str, label: str, episode: dict, checked: list[dict], diagnosis: dict | None) -> dict:
    tel, trace = episode["telemetry"]["telemetry"], episode["trace"]
    screen = grounding_results(episode)
    steps = []
    for step in checked:
        text = step["raw_text"]
        steps.append({
            "task": step["task"], "valid": step["recorded_valid"], "code": step["recorded_code"],
            "parser_agrees": step["agrees"], "latency_s": round(step["latency_ms"] / 1000, 1) if step["latency_ms"] else None,
            "output_tokens": step["output_tokens"], "call_error": step["call_error"], "raw_sha256": step["raw_sha256"],
            "model_output": None if text is None else text[:EXAMPLE_TEXT_CHARS],
            "model_output_truncated": bool(text and len(text) > EXAMPLE_TEXT_CHARS),
        })
    top_ten = []
    for position, item in enumerate(explanation_texts(episode), start=1):
        result = screen.get(item["movie_id"], {})
        top_ten.append({"position": position, "movie_id": item["movie_id"], "explanation": item["text"],
                        "screen_status": result.get("status"),
                        "problems": [p.get("code") for p in result.get("problems", [])]})
    return {
        "kind": kind, "checklist": item, "shows": why, "checkpoint": label, "user_id": episode["user_id"],
        "tags": episode_tags(episode, checked, diagnosis["class"] if diagnosis else None),
        "termination_reason": tel["termination_reason"], "fallback_reason": tel["reason"],
        "explanation_source": tel["explanation_source"], "explanation_fallback_reason": tel["explanation_fallback_reason"],
        "ranking_diagnosis": diagnosis, "model_steps": steps, "controller_events": trace["events"],
        "retrieval_log": tel["retrieval_log"], "recommended_top_ten": top_ten,
    }


def select_examples(reviewed: dict[str, dict]) -> list[dict]:
    """One episode per kind, from the run where the kind is most common (ties: first run given): the lowest
    user_id not already used for an earlier kind, so each example is a different episode where possible."""
    examples, used = [], set()
    for kind, item, why, wanted in EXAMPLE_KINDS:
        matches = {label: [u for u, ep in run["episodes"].items() if wanted(ep["tags"])] for label, run in reviewed.items()}
        best = max(matches, key=lambda label: len(matches[label]))
        if not matches[best]:
            continue
        fresh = [u for u in matches[best] if (best, u) not in used]
        user_id = min(fresh or matches[best])
        used.add((best, user_id))
        ep = reviewed[best]["episodes"][user_id]
        examples.append(_example(kind, item, why, best, ep["episode"], ep["checked"], ep["diagnosis"]))
    return examples


# --- one run --------------------------------------------------------------------------------


def _latency(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"n": len(ordered), "p50_s": round(rc._percentile(ordered, 0.5) / 1000, 1),
            "p90_s": round(rc._percentile(ordered, 0.9) / 1000, 1), "max_s": round(ordered[-1] / 1000, 1)}


def review_run(label: str, episodes: dict[int, dict], max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> dict:
    per_episode, flagged = {}, []
    disagreements, unsafe = [], []
    paths, decisions, fallbacks, expl, classes, calls_at_cap = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    near_miss_parts, grounding, problem_codes, call_errors = Counter(), Counter(), Counter(), Counter()
    latency, episode_ms, overlap = {}, [], Counter()
    checked_total = unchecked_total = 0
    for user_id, episode in episodes.items():
        tel = episode["telemetry"]["telemetry"]
        checked = recheck(episode, model_steps(episode))
        rank_steps = [s for s in checked if s["task"] == RANK]
        min_kept = min(EXPLAINED_MOVIES, tel["config"]["ranking_size"])
        diagnosis = (ranking_diagnosis(rank_steps[-1], episode["trace"]["final_candidate_movie_ids"], max_new_tokens, min_kept)
                     if rank_steps else None)
        tags = episode_tags(episode, checked, diagnosis["class"] if diagnosis else None)
        per_episode[user_id] = {"episode": episode, "checked": checked, "diagnosis": diagnosis, "tags": tags}

        for step in checked:
            if step["checked"]:
                checked_total += 1
                if not step["agrees"]:
                    disagreements.append({"user_id": user_id, "task": step["task"],
                                          "recorded": [step["recorded_valid"], step["recorded_code"]],
                                          "parser": [step["valid"], step["code"]]})
            else:
                unchecked_total += 1
            if step["call_error"]:
                call_errors[f"{step['task']}:{step['call_error'].split(':', 1)[0]}"] += 1
            if step["latency_ms"] is not None and step["raw_text"] is not None:
                latency.setdefault(step["task"], []).append(step["latency_ms"])
            if step["output_tokens"] and step["output_tokens"] >= max_new_tokens:
                calls_at_cap[step["task"]] += 1
            if step["recorded_valid"] and isinstance(step["parsed"], dict):
                for field in ("sufficient", "pool_sufficient"):
                    if field in step["parsed"]:
                        decisions[f"{step['task']}={str(step['parsed'][field]).lower()}"] += 1
        episode_ms.append(sum(c["latency_ms"] or 0 for c in episode["telemetry"]["model_call_audit"]))

        check = safety_checks(episode, checked)
        if not check["ok"]:
            unsafe.append({"user_id": user_id, "check": check["kind"]})
        paths[tel["termination_reason"]] += 1
        paths[f"clarifications_used={tel['clarifications_used']}"] += 1
        paths[f"retrievals_used={tel['retrievals_used']}"] += 1
        if tel["reason"]:
            fallbacks[tel["reason"]] += 1
        expl[tel["explanation_fallback_reason"] or f"none ({tel['explanation_source']})"] += 1
        if diagnosis:
            classes[diagnosis["class"]] += 1
            if diagnosis["class"] == NEAR_MISS:
                for part in ("missing", "repeated", "unshown"):
                    near_miss_parts[part] += bool(diagnosis[part])
            if diagnosis["class"] == ACCEPTED:
                accepted = next(s for s in reversed(rank_steps) if s["recorded_valid"])["parsed"]["movie_ids"]
                overlap[len(set(accepted[:10]) & set(episode["trace"]["initial_candidate_movie_ids"][:10]))] += 1

        screen = grounding_results(episode)
        for position, item in enumerate(explanation_texts(episode), start=1):
            result = screen.get(item["movie_id"])
            if result is None:
                continue
            grounding[result["status"]] += 1
            problem_codes.update(p.get("code") for p in result["problems"])
            if result["status"] != PASSED_SCREEN:
                flagged.append({"checkpoint": label, "user_id": user_id, "position": position, "movie_id": item["movie_id"],
                                "status": result["status"],
                                "problem_codes": ";".join(p.get("code", "") for p in result["problems"]),
                                "problem_details": " | ".join(p.get("detail", "") for p in result["problems"]),
                                "text": item["text"]})

    accepted_now = classes[ACCEPTED]
    with_stop = accepted_now + classes[COMPLETE_THEN_KEPT_GOING]
    completed = sum(1 for ep in per_episode.values() if ep["diagnosis"] and ep["diagnosis"]["completion"])
    summary = {
        "episodes": len(episodes),
        "parser_recheck": {"outputs_checked": checked_total, "calls_without_output": unchecked_total,
                           "disagreements": len(disagreements), "disagreement_examples": disagreements[:10]},
        "safe_failure_checks": {"violations": len(unsafe), "examples": unsafe[:10]},
        "paths": dict(sorted(paths.items())),
        "model_decisions": dict(sorted(decisions.items())),
        "fallback_reasons": dict(fallbacks.most_common()),
        "explanations": dict(expl.most_common()),
        "ranking_classes": {name: classes[name] for name in RANK_CLASSES if classes[name]},
        "near_miss_with": dict(near_miss_parts),
        "what_if_model_rankings": {
            "note": "What-if counts from the recorded outputs, not results: neither rule is adopted (A18, A19).",
            "now": accepted_now, "with_stop_rule": with_stop, "with_stop_rule_and_completion": with_stop + completed},
        "accepted_top10_shared_with_b3_top10": dict(sorted(overlap.items())),
        "grounding_model_explanations": dict(grounding.most_common()),
        "grounding_problem_codes": dict(problem_codes.most_common()),
        "latency_by_task": {task: _latency(values) for task, values in sorted(latency.items())},
        "calls_at_token_cap": dict(calls_at_cap),
        "model_call_errors": dict(call_errors),
        "episode_model_time_s": {"mean": round(statistics.mean(episode_ms) / 1000, 1),
                                 "max": round(max(episode_ms) / 1000, 1)} if episode_ms else None,
    }
    return {"summary": summary, "episodes": per_episode, "flagged": flagged}


# --- report ---------------------------------------------------------------------------------


def _labelled_dirs(values: list[str]) -> list[tuple[str, Path]]:
    pairs = []
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not label or not path:
            raise rc.InputError(f"--run expects LABEL=DIR, got {value!r}")
        pairs.append((label, Path(path)))
    if len({label for label, _ in pairs}) != len(pairs):
        raise rc.InputError("each --run label must be unique")
    return pairs


def what_if_predictions(reviewed_run: dict, policy: str) -> tuple[list[dict], list[dict]]:
    """The prediction records a run would have written with ``ranking_repair=policy``, and the users whose ranking
    changed. Uses the controller's repair code on each recorded ranking the strict parser rejected; everything else
    is copied unchanged. Scores follow the controller's rank surrogate (1.0, falling linearly)."""
    records, changes = [], []
    for user_id, ep in reviewed_run["episodes"].items():
        episode = ep["episode"]
        record = episode["prediction"]
        rank_steps = [s for s in ep["checked"] if s["task"] == RANK]
        step = rank_steps[-1] if rank_steps else None
        if step is not None and not step["recorded_valid"] and step["raw_text"] is not None:
            config = episode["telemetry"]["telemetry"]["config"]
            size = config["ranking_size"]
            repaired = rp.repair_ranking(step["raw_text"], episode["trace"]["final_candidate_movie_ids"], policy,
                                         min(EXPLAINED_MOVIES, size))
            if repaired is not None:
                ranked = repaired[0][:size]
                record = {**record, "recommendations": [
                    {"movie_id": movie_id, "rank": index + 1, "score": round(1.0 - index / len(ranked), 6)}
                    for index, movie_id in enumerate(ranked)]}
                changes.append({"user_id": user_id, "repair": repaired[1]})
        records.append(record)
    return records, changes


def write_what_if(reviewed: dict[str, dict], directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, result in reviewed.items():
        for policy in WHAT_IF_POLICIES:
            records, changes = what_if_predictions(result, policy)
            path = directory / f"{label}.{policy}.p2.jsonl"
            path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
            files[path.name] = {**rc._file_identity(path), "run": label, "ranking_repair": policy,
                                "changed_users": len(changes), "by_repair": dict(Counter(c["repair"] for c in changes)),
                                "changed_user_ids": [c["user_id"] for c in changes]}
    summary = {"schema_version": f"{SCHEMA_VERSION}/what-if",
               "note": ("WHAT-IF, NOT AN EXPORT: rankings the controller would have used with ranking_repair switched on, "
                        "from the recorded outputs of provisional runs. Explanations and traces were not regenerated. "
                        "Neither repair is adopted (A19, A18)."),
               "files": files}
    _write_json(directory / "what_if_summary.json", summary)
    return summary


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(runs: list[tuple[str, Path]], output_dir: Path, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        what_if_dir: Path | None = None) -> dict:
    reviewed, inputs = {}, {}
    for label, directory in runs:
        episodes, inputs[label] = load_run(directory)
        reviewed[label] = review_run(label, episodes, max_new_tokens)
    examples = select_examples(reviewed)
    report = {
        "schema_version": SCHEMA_VERSION,
        "note": ("Review of provisional Service B runs with the controller's parser. Screen statuses are triage "
                 "annotations, not human grounding judgments. What-if counts are not results."),
        "max_new_tokens": max_new_tokens,
        "inputs": inputs,
        "runs": {label: result["summary"] for label, result in reviewed.items()},
        "examples": [{"kind": e["kind"], "checklist": e["checklist"], "checkpoint": e["checkpoint"], "user_id": e["user_id"]}
                     for e in examples],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "run_review_summary.json", report)
    with (output_dir / "trace_examples.jsonl").open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n")
    with (output_dir / "flagged_explanations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FLAGGED_COLUMNS)
        writer.writeheader()
        for result in reviewed.values():
            writer.writerows(result["flagged"])
    if what_if_dir is not None:
        write_what_if(reviewed, what_if_dir)
    return report


def render_text(report: dict) -> str:
    lines = []
    for label, s in report["runs"].items():
        what_if = s["what_if_model_rankings"]
        lines += [
            f"== {label}: {s['episodes']} episodes",
            f"  parser re-check: {s['parser_recheck']['outputs_checked']} outputs, "
            f"{s['parser_recheck']['disagreements']} disagreements; safe-failure violations: {s['safe_failure_checks']['violations']}",
            f"  ranking classes: {s['ranking_classes']}",
            f"  model rankings now {what_if['now']}, with stop rule {what_if['with_stop_rule']}, "
            f"with stop rule + completion {what_if['with_stop_rule_and_completion']} (what-if)",
            f"  fallback reasons: {s['fallback_reasons']}",
            f"  grounding: {s['grounding_model_explanations']}",
        ]
    lines.append("examples: " + ", ".join(f"{e['kind']}={e['checkpoint']}/{e['user_id']}" for e in report["examples"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review Service B offline runs with the controller's parser.")
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIR",
                        help="a run folder with telemetry.jsonl, p2_trace.jsonl and p2.jsonl (repeatable)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help="the run's output-token limit, to recognise outputs that hit it")
    parser.add_argument("--what-if-dir", type=Path,
                        help="also write the prediction files each ranking repair would have produced (what-if only)")
    args = parser.parse_args(argv)
    try:
        report = run(_labelled_dirs(args.run), args.output_dir, args.max_new_tokens, args.what_if_dir)
    except rc.InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(render_text(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
