"""Check a checkpoint's raw P2 outputs with the agent's own parser, before any real run.

Member 6's ``src.reranking.run_p2_generation`` writes one JSON line per generated action
(``sample_id``, ``task``, ``raw_output`` and, when present, ``valid``, ``latency_ms`` and
``prompt_tokens``). Each line is checked against the saved P2 sample it was generated from, with
exactly the checks the controller applies at inference (:func:`src.agent.actions.parse_model_output`):
the strict shared grammar, the requested action, ID binding to the shown pool or top ten, and
repeated questions. Nothing here repairs an output the controller would reject.

Two diagnostics sit beside the strict result and never change it:

* ``format``: for output rejected as ``invalid_action``, whether it is a usable action wrapped in a
  markdown fence or surrounded by other text (what relaxing the parser, decision A9, would recover),
  or looks cut off (JSON opened and never closed).
* ``grounding``: with ``--catalog``, the explanation screen's statuses for valid explanation sets,
  the population Member 2's human audit would sample from (A15).

Member 6's own ``valid`` flag checks the grammar and the action name only, so it is expected to
disagree where IDs are not bound to the pool or a question repeats; any other disagreement means
the two parsers differ.

Usage::

    python3 -m src.agent.raw_output_check --raw p2_raw_outputs.jsonl \\
        --samples p2_samples_dev.jsonl [--catalog movie_documents.jsonl] --output report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from src.agent.actions import INVALID_ACTION, UNBOUND_IDS, AgentActionError, parse_model_output
from src.agent.config import AgentConfig
from src.agent.grounding import UNSUPPORTED, Evidence, check_explanations
from src.profiles.agent_text import ACTIONS, display_tags

SCHEMA_VERSION = "p2-raw-output-check-v1"
BOOLEAN_FIELD = {"assess_sufficiency": "sufficient", "evaluate_candidates": "pool_sufficient"}
FORMAT_KINDS = ("fenced", "surrounding_text", "looks_cut_off")
PREVIEW_CHARS = 200
MESSAGE_CHARS = 300
LISTED_IDS = 10

_FENCE = re.compile(r"\A\s*```[A-Za-z]*[ \t]*\n(?P<body>.*?)\n?[ \t]*```\s*\Z", re.DOTALL)


class InputError(ValueError):
    """The raw outputs, samples or catalog cannot be checked as given."""


# --- inputs ---------------------------------------------------------------------------------


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise InputError(f"{path.name} line {number}: not JSON ({error.msg})") from error
            if not isinstance(row, dict):
                raise InputError(f"{path.name} line {number}: expected a JSON object")
            yield number, row


def load_raw_outputs(path: Path) -> list[dict]:
    rows, seen = [], set()
    for number, row in _jsonl(path):
        missing = [field for field in ("sample_id", "task", "raw_output") if field not in row]
        if missing:
            raise InputError(f"{path.name} line {number}: missing {missing}")
        if row["task"] not in ACTIONS:
            raise InputError(f"{path.name} line {number}: unknown task {row['task']!r}")
        if row["sample_id"] in seen:
            raise InputError(f"{path.name} line {number}: sample_id {row['sample_id']!r} appears twice")
        seen.add(row["sample_id"])
        rows.append(row)
    if not rows:
        raise InputError(f"{path.name} has no records")
    return rows


def load_samples(path: Path, wanted: set) -> dict:
    """The saved P2 samples the raw outputs were generated from, keyed by ``sample_id``."""
    samples = {}
    for _, row in _jsonl(path):
        if row.get("sample_id") in wanted:
            samples[row["sample_id"]] = row
    absent = sorted(wanted - samples.keys(), key=str)
    if absent:
        raise InputError(f"{len(absent)} sample_id(s) not in {path.name}, e.g. {absent[:3]}")
    return samples


def load_catalog(path: Path) -> dict:
    """Documents as the controller receives them: movie_id, title, genres and the displayed tags."""
    docs = {}
    for number, row in _jsonl(path):
        try:
            tags = row["tags"] if "tags" in row else display_tags(row["genome_tags"], row["user_tags"])
            docs[row["movie_id"]] = {"movie_id": row["movie_id"], "title": row["title"],
                                     "genres": list(row["genres"]), "tags": list(tags)}
        except KeyError as error:
            raise InputError(f"{path.name} line {number}: missing {error.args[0]!r}") from error
    return docs


def _file_identity(path: Path) -> dict:
    # The name only, not the full path, so a shared report does not carry a local directory.
    return {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


# --- one record -----------------------------------------------------------------------------


def sample_context(sample: dict) -> dict:
    """What the controller would know at this step: the shown pool or top ten, earlier questions."""
    state, task = sample["state"], sample["task"]
    shown = state.get("candidate_movie_ids")
    return {
        "pool_ids": shown if task == "rank_candidates" else None,
        "explain_ids": shown if task == "explain_recommendations" else None,
        "previous_questions": [turn["question"] for turn in state.get("clarifications") or []],
    }


def _unclosed(text: str) -> bool:
    """A JSON object or string opened and never closed: the usual sign of a length cut-off."""
    depth, in_string, escaped, opened = 0, False, False, False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth, opened = depth + 1, True
        elif char in "}]":
            depth -= 1
    return opened and (in_string or depth > 0)


def _embedded_object(text: str) -> tuple[str | None, str | None]:
    fence = _FENCE.match(text)
    if fence:
        return "fenced", fence.group("body")
    start = text.find("{")
    if start < 0:
        return None, None
    try:
        _, end = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError:
        return None, None
    if text[:start].strip() or text[end:].strip():
        return "surrounding_text", text[start:end]
    return None, None


def format_diagnostic(text: str, task: str, context: dict, reject_repeated_questions: bool) -> dict | None:
    """For a strict ``invalid_action``: would the output pass if its wrapping were removed?"""
    kind, candidate = _embedded_object(text)
    if kind is None:
        return {"kind": "looks_cut_off", "recovered_valid": False, "recovered_code": None} if _unclosed(text) else None
    try:
        parse_model_output(candidate, task, reject_repeated_questions=reject_repeated_questions, **context)
    except AgentActionError as error:
        return {"kind": kind, "recovered_valid": False, "recovered_code": error.code}
    return {"kind": kind, "recovered_valid": True, "recovered_code": None}


def id_difference(text: str, task: str, context: dict) -> dict:
    """For ``unbound_ids``: which shown movies are missing, which are extra, or only the order is off."""
    action = json.loads(text)
    if task == "rank_candidates":
        shown, given = context["pool_ids"], action["movie_ids"]
    else:
        shown, given = context["explain_ids"], [item["movie_id"] for item in action["explanations"]]
    shown_set, given_set = set(shown), set(given)
    missing = [movie_id for movie_id in shown if movie_id not in given_set]
    extra = [movie_id for movie_id in given if movie_id not in shown_set]
    return {"shown": len(shown), "given": len(given), "missing": len(missing), "extra": len(extra),
            "missing_ids": missing[:LISTED_IDS], "extra_ids": extra[:LISTED_IDS],
            "order_only": not missing and not extra and len(given) == len(shown)}


def grounding_result(action: dict, sample: dict, catalog: dict) -> dict:
    """The controller's explanation screen, with the evidence the explain prompt showed."""
    ids = [item["movie_id"] for item in action["explanations"]]
    absent = [movie_id for movie_id in ids if movie_id not in catalog]
    if absent:
        raise InputError(f"catalog has no entry for movies {absent[:5]} (sample {sample['sample_id']!r})")
    state = sample["state"]
    evidence = Evidence(state["profile_text"], tuple(turn["answer"] for turn in state.get("clarifications") or []),
                        {movie_id: catalog[movie_id] for movie_id in ids})
    results = check_explanations(action["explanations"], evidence)
    return {"statuses": dict(sorted(Counter(result["status"] for result in results).items())),
            "unsupported": sum(result["status"] == UNSUPPORTED for result in results),
            "problem_codes": dict(sorted(Counter(p["code"] for r in results for p in r["problems"]).items()))}


def check_record(raw: dict, sample: dict, catalog: dict | None, reject_repeated_questions: bool) -> dict:
    task, text = raw["task"], raw["raw_output"]
    if sample["task"] != task:
        raise InputError(f"sample {raw['sample_id']!r} is {sample['task']!r}, but the raw output says {task!r}")
    context = sample_context(sample)
    is_text = isinstance(text, str)
    row = {"sample_id": raw["sample_id"], "user_id": raw.get("user_id", sample.get("user_id")), "task": task,
           "valid": True, "code": None, "message": None,
           "raw_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest() if is_text else None,
           "raw_chars": len(text) if is_text else None,
           "member6_valid": raw.get("valid") if isinstance(raw.get("valid"), bool) else None,
           "latency_ms": raw.get("latency_ms"), "prompt_tokens": raw.get("prompt_tokens")}
    try:
        action = parse_model_output(text, task, reject_repeated_questions=reject_repeated_questions, **context)
    except AgentActionError as error:
        row.update(valid=False, code=error.code, message=error.message[:MESSAGE_CHARS],
                   raw_preview=text[:PREVIEW_CHARS] if is_text else repr(text)[:PREVIEW_CHARS])
        if error.code == INVALID_ACTION and is_text:
            row["format"] = format_diagnostic(text, task, context, reject_repeated_questions)
        elif error.code == UNBOUND_IDS:
            row["id_difference"] = id_difference(text, task, context)
        return row
    if task in BOOLEAN_FIELD:
        field = BOOLEAN_FIELD[task]
        row["decision"] = action[field]
        row["matches_target"] = action[field] == sample["target"][field]
    if task == "explain_recommendations" and catalog is not None:
        row["grounding"] = grounding_result(action, sample, catalog)
    return row


# --- summaries ------------------------------------------------------------------------------


def _percentile(ordered: list[float], share: float) -> float:
    """Nearest-rank percentile of an already sorted list."""
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def summarize(rows: list[dict], *, per_task: bool = False) -> dict:
    invalid = [row for row in rows if not row["valid"]]
    formats = Counter(row["format"]["kind"] for row in invalid if row.get("format"))
    recoverable = sum(bool(row.get("format") and row["format"]["recovered_valid"]) for row in invalid)
    valid = len(rows) - len(invalid)
    summary = {
        "records": len(rows), "valid": valid, "valid_share": round(valid / len(rows), 4),
        "invalid_by_code": dict(sorted(Counter(row["code"] for row in invalid).items())),
        "format": {kind: formats.get(kind, 0) for kind in FORMAT_KINDS},
        "valid_if_format_relaxed": valid + recoverable,
    }
    flagged = [row for row in rows if row["member6_valid"] is not None]
    if flagged:
        summary["member6_flag"] = {"records": len(flagged),
                                   "disagreements": sum(row["member6_valid"] != row["valid"] for row in flagged)}
    latencies = sorted(row["latency_ms"] for row in rows if isinstance(row["latency_ms"], (int, float)))
    if latencies:
        summary["latency_ms"] = {"records": len(latencies), "p50": round(_percentile(latencies, 0.5), 1),
                                 "p95": round(_percentile(latencies, 0.95), 1), "max": round(latencies[-1], 1)}
    tokens = [row["prompt_tokens"] for row in rows if isinstance(row["prompt_tokens"], int)]
    if tokens:
        summary["prompt_tokens_max"] = max(tokens)
    if per_task:
        decided = [row for row in rows if "decision" in row]
        if decided:
            summary["decisions"] = {"true": sum(row["decision"] for row in decided),
                                    "false": sum(not row["decision"] for row in decided),
                                    "matches_target": sum(row["matches_target"] for row in decided)}
    screened = [row["grounding"] for row in rows if "grounding" in row]
    if screened:
        statuses = Counter()
        for result in screened:
            statuses.update(result["statuses"])
        summary["grounding"] = {"explanation_sets": len(screened),
                                "sets_with_unsupported": sum(result["unsupported"] > 0 for result in screened),
                                "statuses": dict(sorted(statuses.items()))}
    return summary


def check(raw_rows: list[dict], samples: dict, catalog: dict | None = None, *,
          reject_repeated_questions: bool | None = None) -> dict:
    if reject_repeated_questions is None:
        reject_repeated_questions = AgentConfig().reject_repeated_questions
    rows = [check_record(raw, samples[raw["sample_id"]], catalog, reject_repeated_questions) for raw in raw_rows]
    return {
        "parser": {"function": "src.agent.actions.parse_model_output",
                   "reject_repeated_questions": reject_repeated_questions},
        "prompt_versions": sorted({str(samples[raw["sample_id"]].get("prompt_version")) for raw in raw_rows}),
        "overall": summarize(rows),
        "by_task": {task: summarize([row for row in rows if row["task"] == task], per_task=True)
                    for task in ACTIONS if any(row["task"] == task for row in rows)},
        "records": rows,
    }


def build_report(raw_path: Path, samples_path: Path, catalog_path: Path | None = None) -> dict:
    raw_rows = load_raw_outputs(raw_path)
    samples = load_samples(samples_path, {row["sample_id"] for row in raw_rows})
    catalog = load_catalog(catalog_path) if catalog_path else None
    inputs = {"raw_outputs": _file_identity(raw_path), "samples": _file_identity(samples_path),
              "catalog": _file_identity(catalog_path) if catalog_path else None}
    return {"schema_version": SCHEMA_VERSION, "inputs": inputs, **check(raw_rows, samples, catalog)}


def render_text(report: dict) -> str:
    """A short table for the terminal or a group message; the JSON report has the detail."""
    header = f"{'task':<24}{'records':>8}{'valid':>7}{'share':>7}{'fenced':>8}{'around':>8}{'cut_off':>8}" \
             f"{'if_relaxed':>11}{'p95_ms':>9}"
    lines = [header]
    for name, summary in [*report["by_task"].items(), ("overall", report["overall"])]:
        p95 = summary.get("latency_ms", {}).get("p95")
        fmt = summary["format"]
        lines.append(f"{name:<24}{summary['records']:>8}{summary['valid']:>7}{summary['valid_share']:>7.3f}"
                     f"{fmt['fenced']:>8}{fmt['surrounding_text']:>8}{fmt['looks_cut_off']:>8}"
                     f"{summary['valid_if_format_relaxed']:>11}{'-' if p95 is None else f'{p95:.0f}':>9}")
    overall = report["overall"]
    if overall["invalid_by_code"]:
        lines.append("invalid by code: " + ", ".join(f"{code} {n}" for code, n in overall["invalid_by_code"].items()))
    for name, summary in report["by_task"].items():
        if "decisions" in summary:
            d = summary["decisions"]
            lines.append(f"{name}: true {d['true']}, false {d['false']}, same as training target "
                         f"{d['matches_target']}/{d['true'] + d['false']}")
    if "member6_flag" in overall:
        flag = overall["member6_flag"]
        lines.append(f"Member 6's valid flag disagrees on {flag['disagreements']} of {flag['records']} records "
                     "(expected only for unbound_ids and repeated_question)")
    if "grounding" in overall:
        g = overall["grounding"]
        lines.append(f"grounding screen: {g['sets_with_unsupported']} of {g['explanation_sets']} valid explanation "
                     f"sets have an unsupported claim; statuses {g['statuses']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check raw P2 checkpoint outputs with the agent's parser.")
    parser.add_argument("--raw", required=True, type=Path, help="raw outputs JSONL from run_p2_generation")
    parser.add_argument("--samples", required=True, type=Path, help="the P2 samples JSONL they were generated from")
    parser.add_argument("--catalog", type=Path, help="movie_documents.jsonl, to run the grounding screen")
    parser.add_argument("--output", required=True, type=Path, help="where to write the JSON report (must not exist)")
    args = parser.parse_args(argv)
    if args.output.exists():
        print(f"error: {args.output} already exists", file=sys.stderr)
        return 2
    try:
        report = build_report(args.raw, args.samples, args.catalog)
    except (InputError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(render_text(report))
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
