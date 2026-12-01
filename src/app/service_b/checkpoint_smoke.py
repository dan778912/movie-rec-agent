"""Run an auditable, non-evaluation GPU smoke test for a delivered P2 adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

from src.agent import controller as ctl
from src.agent.actions import AgentActionError, parse_model_output
from src.agent.config import AgentConfig
from src.app.service_b.model import ProcessModel


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _validation_kwargs(row: dict) -> dict:
    task = row["task"]
    state = row["state"]
    if task == "rank_candidates":
        return {"pool_ids": state["candidate_movie_ids"]}
    if task == "explain_recommendations":
        return {"explain_ids": state["candidate_movie_ids"]}
    if task == "ask_clarification":
        return {
            "previous_questions": [
                item["question"] for item in state.get("clarifications", [])
            ]
        }
    return {}


def _read_samples(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError("Smoke sample file is empty")
    if any(row.get("split") != "train" for row in rows):
        raise ValueError("Checkpoint smoke accepts training-split samples only")
    tasks = {row["task"] for row in rows}
    expected = {
        "assess_sufficiency",
        "ask_clarification",
        "evaluate_candidates",
        "retrieve_candidates",
        "rank_candidates",
        "explain_recommendations",
    }
    if tasks != expected:
        raise ValueError(f"Expected exactly the six action types, got {sorted(tasks)!r}")
    return rows


def _exercise_ranking_fallback(row: dict, raw: str, agent_settings: dict) -> dict:
    """Replay a real rank output through the controller's agreed scripted path."""
    pool = row["state"]["candidate_movie_ids"]
    state = ctl.start_episode(
        row["state"]["profile_text"], pool, [], config=AgentConfig(**agent_settings)
    )
    state = ctl.apply_model_output(
        state, json.dumps({"action": "assess_sufficiency", "sufficient": True})
    )
    state = ctl.apply_model_output(
        state, json.dumps({"action": "evaluate_candidates", "pool_sufficient": True})
    )
    state = ctl.apply_model_output(state, raw)
    return {
        "scope": "scripted_controller_path_using_real_model_rank_output",
        "termination_reason": state.termination_reason,
        "fallback_reason": state.reason,
        "ranking_is_exact_original_b3_order": state.ranked == pool[: state.config.ranking_size],
        "ranking_count": len(state.ranked),
        "invalid_decision_codes": [
            item["error"]["code"] for item in state.decisions if not item["valid"]
        ],
    }


def run(
    config_path: Path,
    samples_path: Path,
    output_dir: Path,
    *,
    tasks: set[str] | None = None,
    repeat: int = 1,
) -> int:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = _read_samples(samples_path)
    if tasks:
        unknown = tasks - {row["task"] for row in rows}
        if unknown:
            raise ValueError(f"Unknown requested tasks: {sorted(unknown)!r}")
        rows = [row for row in rows if row["task"] in tasks]
    rows = [row for row in rows for _ in range(repeat)]
    output_dir.mkdir(parents=True, exist_ok=True)
    calls_path = output_dir / "calls.jsonl"
    summary_path = output_dir / "summary.json"
    started = time.perf_counter()
    model = None
    records: list[dict] = []
    summary = {
        "kind": "member3_service_b_checkpoint_smoke",
        "official_evaluation": False,
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "samples_path": str(samples_path),
        "samples_sha256": hashlib.sha256(samples_path.read_bytes()).hexdigest(),
        "git_commit": _git_commit(),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "model_settings": config["model"],
        "agent_settings": config["agent"],
        "execution_scope": "direct_model_calls_no_controller_fallback",
        "fallback_invocations": 0,
        "calls": records,
    }
    try:
        load_started = time.perf_counter()
        model = ProcessModel(config["model"])
        summary["startup_latency_ms"] = (time.perf_counter() - load_started) * 1000
        summary["checkpoint_identity"] = model.identity
        summary["startup_runtime"] = model.runtime
        for index, row in enumerate(rows, 1):
            record = {
                "call": index,
                "sample_id": row["sample_id"],
                "split": row["split"],
                "task": row["task"],
                "prompt_sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(),
                "candidate_count": len(row["state"].get("candidate_movie_ids") or []),
            }
            call_started = time.perf_counter()
            try:
                raw = model.generate(row["prompt"])
                record.update(
                    parent_latency_ms=(time.perf_counter() - call_started) * 1000,
                    worker_metrics=model.last_call_metrics,
                    raw_text=raw,
                    raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                )
                try:
                    parsed = parse_model_output(raw, row["task"], **_validation_kwargs(row))
                    record.update(parse_ok=True, parsed_action=parsed)
                except AgentActionError as error:
                    record.update(
                        parse_ok=False,
                        parse_error_type=type(error).__name__,
                        parse_error_code=error.code,
                        parse_error_message=error.message,
                    )
                except Exception as error:
                    record.update(
                        parse_ok=False,
                        parse_error_type=type(error).__name__,
                        parse_error_message=str(error),
                    )
            except Exception as error:
                record.update(
                    parent_latency_ms=(time.perf_counter() - call_started) * 1000,
                    worker_metrics=model.last_call_metrics,
                    generation_error_type=type(error).__name__,
                    generation_error_message=str(error),
                )
            records.append(record)
            if row["task"] == "rank_candidates" and record.get("parse_ok") is False:
                summary["ranking_fallback_replay"] = _exercise_ranking_fallback(
                    row, record["raw_text"], config["agent"]
                )
            calls_path.write_text(
                "".join(json.dumps(item, sort_keys=True) + "\n" for item in records),
                encoding="utf-8",
                newline="\n",
            )
            if "generation_error_type" in record:
                break
    except Exception as error:
        summary.update(startup_error_type=type(error).__name__, startup_error_message=str(error))
    finally:
        if model is not None:
            model.close()
        summary["elapsed_ms"] = (time.perf_counter() - started) * 1000
        summary["completed_calls"] = len(records)
        summary["generation_failures"] = sum("generation_error_type" in row for row in records)
        summary["parse_failures"] = sum(row.get("parse_ok") is False for row in records)
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    return 1 if "startup_error_type" in summary or summary["generation_failures"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", help="Optional action types to run")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat <= 0:
        parser.error("--repeat must be positive")
    return run(
        args.config,
        args.samples,
        args.output_dir,
        tasks=set(args.tasks) if args.tasks else None,
        repeat=args.repeat,
    )


if __name__ == "__main__":
    raise SystemExit(main())
