"""Evidence for Member 2's acceptance checklist (C1, C2, C4) from a checkpoint's real raw outputs.

Two commands, both offline and model-free: they reuse outputs a checkpoint already generated (Member 6's
``src.reranking.run_p2_generation`` files) and never invent model text.

``grounding``
    Screens every explanation set a checkpoint wrote with the controller's own grounding screen and the
    evidence its prompt showed, one CSV row per explanation, plus the same screen on the training answers
    as a baseline. The statuses are triage annotations (Member 2, 2026-11-30), not human judgments.

``replay``
    Replays Member 1's dev episodes through the real controller. Each model step is answered with the
    checkpoint's real raw output for the identical prompt; each question with the simulator answer the
    training episode recorded for the same question; each search with the movies the training episode's
    search returned. The replay stops, and says why, as soon as the controller needs something no recorded
    output covers (the model chose a path the training episode did not take, or the explanation step shows
    a different top ten). Two substitutions are labelled in every record: search results are replayed, not
    live, and the ranking step shows the training pool, which includes the injected held-out movies (A6).

Usage::

    python3 -m src.agent.evidence grounding --raw step750=raw_750.jsonl [--raw ...] \\
        --samples p2_samples_dev.jsonl --catalog movie_documents.jsonl --output-dir DIR
    python3 -m src.agent.evidence replay --raw step750=raw_750.jsonl [--raw ...] \\
        --samples p2_samples_dev.jsonl --episodes p2_episodes_dev.jsonl --catalog movie_documents.jsonl --output-dir DIR
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from src.agent import controller as ctl
from src.agent import raw_output_check as rc
from src.agent.actions import AgentActionError, normalize_question, parse_model_output
from src.agent.config import AgentConfig
from src.agent.grounding import UNSUPPORTED, Evidence, check_explanations
from src.agent.manifest import explanation_policy_version

EXPLAIN = "explain_recommendations"
RANK = "rank_candidates"
REPLAY_ANSWER_SOURCE = "training_episode_replay"
REPLAY_INDEX_VERSION = "replayed-from-training-episode"
GROUNDING_COLUMNS = ("checkpoint", "sample_id", "user_id", "position", "movie_id", "title", "status",
                     "problem_codes", "problem_details", "text")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _labelled(values: list[str]) -> list[tuple[str, Path]]:
    pairs = []
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not label or not path:
            raise rc.InputError(f"--raw expects LABEL=PATH, got {value!r}")
        pairs.append((label, Path(path)))
    if len({label for label, _ in pairs}) != len(pairs):
        raise rc.InputError("each --raw label must be unique")
    return pairs


def _all_rows(path: Path) -> list[dict]:
    return [row for _, row in rc._jsonl(path)]


# --- grounding --------------------------------------------------------------------------------


def screen_set(explanations: list[dict], sample: dict, catalog: dict) -> list[dict]:
    """The controller's screen on one explanation set, with the evidence the explain prompt showed."""
    state = sample["state"]
    ids = [item["movie_id"] for item in explanations]
    absent = [movie_id for movie_id in ids if movie_id not in catalog]
    if absent:
        raise rc.InputError(f"catalog has no entry for movies {absent[:5]} (sample {sample['sample_id']!r})")
    evidence = Evidence(state["profile_text"], tuple(turn["answer"] for turn in state.get("clarifications") or []),
                        {movie_id: catalog[movie_id] for movie_id in ids})
    return check_explanations(explanations, evidence)


def grounding_rows(label: str, raw_rows: list[dict], samples: dict, catalog: dict) -> tuple[list[dict], dict]:
    rows, invalid = [], Counter()
    for raw in raw_rows:
        if raw["task"] != EXPLAIN:
            continue
        sample = samples[raw["sample_id"]]
        try:
            action = parse_model_output(raw["raw_output"], EXPLAIN, **rc.sample_context(sample))
        except AgentActionError as error:
            invalid[error.code] += 1
            continue
        for position, (item, result) in enumerate(zip(action["explanations"], screen_set(action["explanations"], sample,
                                                                                       catalog)), start=1):
            rows.append({"checkpoint": label, "sample_id": raw["sample_id"], "user_id": sample.get("user_id"),
                         "position": position, "movie_id": item["movie_id"],
                         "title": catalog[item["movie_id"]]["title"], "status": result["status"],
                         "problem_codes": "; ".join(p["code"] for p in result["problems"]),
                         "problem_details": "; ".join(p["detail"] for p in result["problems"]), "text": item["text"]})
    return rows, dict(invalid)


def summarize_grounding(rows: list[dict], invalid: dict) -> dict:
    sets: dict[str, list[dict]] = {}
    for row in rows:
        sets.setdefault(row["sample_id"], []).append(row)
    return {"explanation_sets_screened": len(sets), "explanation_sets_not_screened_invalid": invalid,
            "explanations": len(rows),
            "statuses": dict(sorted(Counter(row["status"] for row in rows).items())),
            "sets_with_unsupported": sum(any(r["status"] == UNSUPPORTED for r in group) for group in sets.values()),
            "problem_codes": dict(sorted(Counter(code for row in rows for code in row["problem_codes"].split("; ")
                                                 if code).items()))}


def baseline_grounding(samples: list[dict], catalog: dict) -> dict:
    """The same screen on the training answers (Member 1's explanations), as the reference point."""
    statuses, sets, flagged = Counter(), 0, 0
    for sample in samples:
        if sample["task"] != EXPLAIN:
            continue
        results = screen_set(sample["target"]["explanations"], sample, catalog)
        statuses.update(result["status"] for result in results)
        sets += 1
        flagged += any(result["status"] == UNSUPPORTED for result in results)
    return {"explanation_sets": sets, "explanations": sum(statuses.values()),
            "statuses": dict(sorted(statuses.items())), "sets_with_unsupported": flagged}


def run_grounding(raws: list[tuple[str, Path]], samples_path: Path, catalog_path: Path, output_dir: Path) -> dict:
    all_samples = _all_rows(samples_path)
    samples = {row["sample_id"]: row for row in all_samples}
    catalog = rc.load_catalog(catalog_path)
    all_rows, by_checkpoint, inputs = [], {}, {}
    for label, path in raws:
        raw_rows = rc.load_raw_outputs(path)
        unknown = [row["sample_id"] for row in raw_rows if row["sample_id"] not in samples]
        if unknown:
            raise rc.InputError(f"{len(unknown)} sample_id(s) in {path.name} are not in {samples_path.name}")
        rows, invalid = grounding_rows(label, raw_rows, samples, catalog)
        by_checkpoint[label] = summarize_grounding(rows, invalid)
        all_rows.extend(rows)
        inputs[label] = rc._file_identity(path)
    summary = {"schema_version": "p2-grounding-evidence-v1",
               "screen": explanation_policy_version(AgentConfig()),
               "note": "Screen statuses are triage annotations, not human grounding judgments (Member 2, 2026-11-30).",
               "inputs": {"raw_outputs": inputs, "samples": rc._file_identity(samples_path),
                          "catalog": rc._file_identity(catalog_path)},
               "by_checkpoint": by_checkpoint,
               "training_answers_baseline": baseline_grounding(all_samples, catalog)}
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "grounding_explanations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GROUNDING_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)
    _write_json(output_dir / "grounding_summary.json", summary)
    return summary


# --- replay -----------------------------------------------------------------------------------


def _step_record(kind: str, **fields) -> dict:
    return {"kind": kind, **fields}


def replay_episode(episode: dict, samples: dict, prompt_index: dict, raw_by_id: dict, catalog: dict,
                   config: AgentConfig) -> dict:
    """Run one training episode through the controller on recorded outputs, until something is missing."""
    events = episode["events"]
    asked = [event for event in events if event["action"] == "ask_clarification"]
    searches = [event for event in events if event["action"] == "retrieve_candidates"]
    rank_ids = [sid for sid in episode["sample_ids"] if sid.endswith(RANK)]
    history = list(episode.get("visible_movie_ids") or [])
    notes, steps, stop = [], [], None
    state = ctl.start_episode(episode["profile_text"], episode["initial_candidate_movie_ids"], history,
                              config=config, user_id=int(episode["user_id"]), split=episode.get("split"))
    while stop is None:
        step = ctl.next_step(state)
        if step.kind == "done":
            break
        if step.kind == "answer":
            match = [e for e in asked if normalize_question(e["question"]) == normalize_question(step.question)]
            if not match:
                stop = {"at": "answer", "reason": "the model asked a question the training episode did not ask, "
                                                  "so no recorded simulator answer exists"}
                break
            state = ctl.apply_answer(state, match[0]["answer"], REPLAY_ANSWER_SOURCE)
            steps.append(_step_record("answer", question=step.question, answer=match[0]["answer"],
                                      note="simulator answer recorded in the training episode"))
            continue
        if step.kind == "retrieval":
            if len(searches) <= state.retrievals:
                stop = {"at": "retrieval", "reason": "the training episode made no further search"}
                break
            added = searches[state.retrievals]["added_movie_ids"]
            state = ctl.apply_retrieval(state, list(added), REPLAY_INDEX_VERSION)
            steps.append(_step_record("retrieval", query=step.query, returned=len(added),
                                      note="results replayed from the training episode's search, not a live search"))
            continue
        if step.task == RANK and rank_ids:
            shown = samples[rank_ids[0]]["state"]["candidate_movie_ids"]
            extra = [movie_id for movie_id in shown if movie_id not in set(state.pool)]
            # Only the injected held-out movies may be added: anything else means the model took a different path.
            if (set(state.pool) <= set(shown) and state.pool != shown
                    and set(extra) <= set(episode.get("injected_movie_ids") or [])):
                state = state.copy()
                state.pool = list(shown)
                notes.append(f"ranking step shows the training pool: {len(extra)} injected held-out movie(s) added "
                             f"and the pool reordered as in the training prompt (A6)")
        prompt = ctl.build_prompt(state, catalog)
        sample_id = prompt_index.get(_sha(prompt))
        if sample_id is None:
            why = ("the explanation step shows a different top ten than any recorded explanation prompt"
                   if step.task == EXPLAIN else
                   "no recorded sample has this prompt: the model's earlier choices differ from the training episode")
            stop = {"at": step.task, "reason": why}
            break
        if sample_id not in raw_by_id:
            stop = {"at": step.task, "reason": f"the checkpoint has no output for {sample_id}"}
            break
        raw = raw_by_id[sample_id]["raw_output"]
        before = len(state.decisions)
        state = ctl.apply_model_output(state, raw, catalog=catalog)
        decision = state.decisions[before]
        target = samples[sample_id]["target"]
        record = {"task": step.task, "sample_id": sample_id, "raw_sha256": decision["raw_sha256"],
                  "raw_chars": len(raw) if isinstance(raw, str) else None, "valid": decision["valid"],
                  "error": decision["error"]}
        if decision["valid"] and step.task != RANK:
            record["parsed"] = decision["parsed"]
            record["training_answer"] = target
        if step.task == RANK and decision["valid"]:
            record["first_ten"] = decision["parsed"]["movie_ids"][:10]
        steps.append(_step_record("model", **record))
    return {
        "episode_id": episode["episode_id"], "user_id": int(episode["user_id"]),
        "training_path": [event["action"] for event in events],
        "steps": steps, "stopped": stop, "notes": notes,
        "termination_reason": state.termination_reason, "fallback_reason": state.reason
        if state.termination_reason == "fallback" else None,
        "ranking_used_first_ten": None if state.ranked is None else state.ranked[:10],
        "controller_events": state.events, "control_events": state.control_events,
        "failures": state.failures,
    }


def classify(record: dict) -> list[str]:
    """Which acceptance-checklist situations a replayed episode shows."""
    tags = []
    model = [s for s in record["steps"] if s["kind"] == "model" and s["valid"]]
    if any(s["task"] == "ask_clarification" for s in model):
        tags.append("clarification")
    if any(s["task"] == "evaluate_candidates" and s["parsed"]["pool_sufficient"] is False for s in model) and any(
            s["kind"] == "retrieval" for s in record["steps"]):
        tags.append("wider_retrieval")
    if not any(s["task"] == "ask_clarification" for s in model) and any(
            s.get("task") == RANK for s in record["steps"]):
        tags.append("direct_to_ranking")
    if any(s["task"] == RANK for s in model):
        tags.append("model_ranking_accepted")
    if record["termination_reason"] == "fallback":
        tags.append("fallback:" + (record["fallback_reason"] or "").split(":")[-1])
    for s in model:
        field = {"assess_sufficiency": "sufficient", "evaluate_candidates": "pool_sufficient"}.get(s["task"])
        if field and s["parsed"][field] != s["training_answer"][field]:
            tags.append(f"decision_differs_from_training:{s['task']}")
    return tags


def run_replay(raws: list[tuple[str, Path]], samples_path: Path, episodes_path: Path, catalog_path: Path,
               output_dir: Path, config: AgentConfig | None = None) -> dict:
    config = config or AgentConfig()
    all_samples = _all_rows(samples_path)
    samples = {row["sample_id"]: row for row in all_samples}
    prompt_index = {_sha(row["prompt"]): row["sample_id"] for row in all_samples}
    episodes = {row["episode_id"]: row for row in _all_rows(episodes_path)}
    catalog = rc.load_catalog(catalog_path)
    records, summary = [], {}
    for label, path in raws:
        raw_by_id = {row["sample_id"]: row for row in rc.load_raw_outputs(path)}
        touched = sorted({sid.rsplit(":", 2)[0] for sid in raw_by_id if sid.rsplit(":", 2)[0] in episodes})
        complete = [eid for eid in touched if all(sid in raw_by_id for sid in episodes[eid]["sample_ids"])]
        stops, tags = Counter(), Counter()
        for eid in complete:
            record = {"checkpoint": label, **replay_episode(episodes[eid], samples, prompt_index, raw_by_id, catalog,
                                                            config)}
            record["shows"] = classify(record)
            records.append(record)
            stops[record["stopped"]["at"] if record["stopped"] else "finished"] += 1
            tags.update(record["shows"])
        summary[label] = {"episodes_with_every_step_generated": len(complete), "stopped_at": dict(sorted(stops.items())),
                          "shows": dict(sorted(tags.items())), "raw_outputs": rc._file_identity(path)}
    result = {"schema_version": "p2-replay-evidence-v1", "config": config.to_dict(),
              "substitutions": ["simulator answers and search results are replayed from Member 1's training episodes",
                                "the ranking step shows the training pool, which includes injected held-out movies (A6)",
                                "no model call is made; a step without a recorded output for its exact prompt ends the "
                                "replay"],
              "inputs": {"samples": rc._file_identity(samples_path), "episodes": rc._file_identity(episodes_path),
                         "catalog": rc._file_identity(catalog_path)},
              "by_checkpoint": summary}
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "replay_episodes.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    _write_json(output_dir / "replay_summary.json", result)
    return result


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acceptance evidence from a checkpoint's real raw outputs.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("grounding", "replay"):
        command = sub.add_parser(name)
        command.add_argument("--raw", required=True, action="append", help="LABEL=PATH of a raw-output JSONL")
        command.add_argument("--samples", required=True, type=Path)
        command.add_argument("--catalog", required=True, type=Path)
        command.add_argument("--output-dir", required=True, type=Path, help="a new directory")
        if name == "replay":
            command.add_argument("--episodes", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        print(f"error: {args.output_dir} already exists", file=sys.stderr)
        return 2
    try:
        raws = _labelled(args.raw)
        if args.command == "grounding":
            result = run_grounding(raws, args.samples, args.catalog, args.output_dir)
        else:
            result = run_replay(raws, args.samples, args.episodes, args.catalog, args.output_dir)
    except (rc.InputError, OSError, ctl.TransitionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result["by_checkpoint"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
