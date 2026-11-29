"""Run one non-evaluation online episode and one offline episode on training text."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from src.app.service_b.main import create_app
from src.app.service_b.offline import run_episode
from src.app.service_b.runtime import load_resources


def _sample(path: Path) -> dict:
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("split") == "train" and row.get("task") == "assess_sufficiency":
            return row
    raise ValueError("No training assess_sufficiency sample found")


def _without_continuation(payload: dict) -> dict:
    return {key: value for key, value in payload.items() if key != "continuation"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    row = _sample(args.samples)
    report = {
        "kind": "member3_service_b_local_integration_benchmark",
        "official_evaluation": False,
        "source_split": "train",
        "sample_id": row["sample_id"],
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "samples_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest(),
        "online_scope": "in_process_HTTP_v1_requests",
        "offline_scope": "one_complete_training_profile_episode_excluding_human_wait",
    }
    load_started = time.perf_counter()
    resources = load_resources(args.config)
    report["resource_startup_ms"] = (time.perf_counter() - load_started) * 1000
    try:
        payload = {
            "profile_text": row["state"]["profile_text"],
            "history_movie_ids": [],
            "clarifications": [],
        }
        requests = []
        with TestClient(create_app(resources=resources, state_secret="local-smoke-only-32-byte-secret!!")) as client:
            endpoint = "/v1/decide"
            for answer in (None, "I enjoy comedy and friendship stories.", "I prefer upbeat character-driven films."):
                if answer is not None:
                    payload = {"continuation": continuation, "answer": answer}
                    endpoint = "/v1/resume"
                started = time.perf_counter()
                response = client.post(endpoint, json=payload)
                elapsed = (time.perf_counter() - started) * 1000
                body = response.json()
                requests.append(
                    {
                        "endpoint": endpoint,
                        "status_code": response.status_code,
                        "latency_ms": elapsed,
                        "response": _without_continuation(body),
                    }
                )
                if response.status_code != 200 or body.get("action") != "ask":
                    break
                continuation = body["continuation"]
        report["online_requests"] = requests

        if not resources.ready:
            recovery_started = time.perf_counter()
            report["worker_recovered_before_offline"] = resources.model.recover()
            report["worker_recovery_ms"] = (time.perf_counter() - recovery_started) * 1000
            report["worker_runtime_after_recovery"] = resources.model.runtime

        initial_started = time.perf_counter()
        pool = resources.retriever.initial_pool(
            profile_text=row["state"]["profile_text"], clarifications=[], history_movie_ids=[]
        )
        report["offline_initial_retrieval_ms"] = (time.perf_counter() - initial_started) * 1000
        try:
            prediction, trace, measurement, evidence = run_episode(
                resources,
                {"user_id": row["user_id"], "text": row["state"]["profile_text"],
                 "history_movie_ids": []},
                pool.movie_ids,
                {},
                "train",
            )
            report["offline_episode"] = {
                "status": "complete",
                "prediction": prediction,
                "trace": trace,
                "measurement": measurement,
                "evidence": evidence,
            }
        except Exception as error:
            report["offline_episode"] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error_message": str(error),
                "evidence": getattr(error, "evidence", None),
            }
    finally:
        resources.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
