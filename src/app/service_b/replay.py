"""Verified A19 replay. Reuse recorded actions; queue only changed explanation prompts.

This tool never scores labels, starts full episodes, or certifies team approval.
Replay provenance is separate from a measured fresh-run/official manifest.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
import uuid
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path, PurePosixPath

from src.agent import controller as ctl
from src.agent.config import AgentConfig
from src.agent.manifest import controller_counts
from src.agent.state import EpisodeState
from src.agent.trace import telemetry_record, to_trace_record
from src.app.service_b.model import ProcessModel
from src.app.service_b.offline import source_snapshot
from src.app.service_b.progress import atomic_write
from src.app.service_b.explanations import summarize_explanations
from src.app.service_b.runtime import Timed
from src.evaluation.validate import ValidationContext, validate_predictions
from src.retrieval.online import canonical, file_hash, load_catalog

SCHEMA = "p2-a19-replay-v1"
AGENT_COMMIT = "78b71487c7928e43309b60d6b0bde82555fff160"
B3_SHA = "c388c0fd10bb895c1e0710ec10fa96a7d87785939f2498a5bf23533d18d000a9"


class ReplayError(ValueError):
    pass


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relative_key(path, root):
    return Path(path).relative_to(root).as_posix()


def rows(path):
    result = {}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            uid = row["user_id"]
            if type(uid) is not int or uid in result:
                raise ReplayError(f"Invalid or duplicate user in {path}")
            result[uid] = row
    return result


def write_rows(path, values):
    Path(path).write_bytes(b"".join(canonical(v) for v in values))


def apply_call(state, call, catalog):
    if call.get("error_type"):
        return ctl.apply_model_error(state,
            f"{call['error_type']}: {call.get('error_message', '')}", catalog=catalog)
    raw = call.get("raw_text")
    if not isinstance(raw, str) or text_hash(raw) != call.get("raw_sha256"):
        raise ReplayError("Missing raw output or mismatched raw-output hash")
    return ctl.apply_model_output(state, raw, catalog=catalog)


def replay_episode(record, profile, pool, catalog, *, policy="stop_rule"):
    if policy not in ("off", "stop_rule"):
        raise ReplayError("Only strict baseline and A19-only replay are supported; A18 is excluded")
    original = record["evidence"]
    original_trace = record["trace"]
    if original_trace["initial_candidate_movie_ids"] != pool:
        raise ReplayError("Starting pool differs from original ordered B3 pool")
    config = replace(AgentConfig.from_dict(original["telemetry"]["config"]), ranking_repair=policy)
    state = ctl.start_episode(profile["text"], pool, profile["history_movie_ids"], config=config,
        initial_index_version=original["telemetry"]["initial_index_version"],
        user_id=record["user_id"], split="validation")
    calls = sorted(original["model_call_audit"], key=lambda c: c["call"])
    decisions = [d for d in original["telemetry"]["decisions"] if d["source"] == "model"]
    if len(calls) != len(decisions) or [c["call"] for c in calls] != list(range(1, len(calls) + 1)):
        raise ReplayError("Source model calls and decisions do not align")
    answers = original["answers"]
    questions = [e for e in original_trace["events"] if e["action"] == "ask_clarification"]
    retrievals = [e for e in original_trace["events"] if e["action"] == "retrieve_candidates"]
    logs = original["telemetry"]["retrieval_log"]
    i = answer_i = retrieval_i = 0
    reused = []
    for _ in range(100):
        step = ctl.next_step(state)
        if step.kind == "model":
            if i >= len(calls) or decisions[i]["task"] != step.task:
                raise ReplayError("Policy changes model action sequence; fresh episode inference is required")
            call, decision = calls[i], decisions[i]
            if decision.get("raw_sha256") != call.get("raw_sha256"):
                raise ReplayError("Source decision and raw output do not match")
            prompt = ctl.build_prompt(state, catalog)
            if text_hash(prompt) != call["prompt_sha256"]:
                if (policy != "stop_rule" or step.task != "explain_recommendations"
                        or i != len(calls) - 1 or answer_i != len(answers) or retrieval_i != len(retrievals)):
                    raise ReplayError("An earlier prompt/action differs; it cannot be reconstructed by replay")
                job = {"schema_version": SCHEMA, "user_id": state.user_id,
                       "expected_action": step.task, "prompt": prompt,
                       "prompt_sha256": text_hash(prompt), "movie_ids": state.ranked[:config.explain_count],
                       "original_prompt_sha256": call["prompt_sha256"], "source_call": call["call"]}
                return {"state": state.to_dict(), "source": copy.deepcopy(record),
                        "reused_calls": reused, "job": job}
            state = apply_call(state, call, catalog)
            latest = [d for d in state.decisions if d["source"] == "model"][-1]
            if (latest["valid"] != decision["valid"] or latest.get("error") != decision.get("error")):
                raise ReplayError("Strict parser verdict differs from source evidence")
            reused.append({**copy.deepcopy(call), "origin": "reused_original_call"})
            i += 1
        elif step.kind == "answer":
            if answer_i >= len(answers) or answer_i >= len(questions):
                raise ReplayError("Missing recorded clarification answer")
            event, answer = questions[answer_i], answers[answer_i]
            if step.question != event["question"] or event["answer"] != answer["answer"]:
                raise ReplayError("Clarification path differs from the recorded sequence")
            state = ctl.apply_answer(state, answer["answer"], event["answer_source"])
            answer_i += 1
        elif step.kind == "retrieval":
            if retrieval_i >= len(retrievals) or retrieval_i >= len(logs):
                raise ReplayError("Missing original retrieval response")
            event, log = retrievals[retrieval_i], logs[retrieval_i]
            added = event["added_movie_ids"]
            if (log["query"] != step.query or log["returned"] != len(added)
                    or any(v for k, v in log.items() if k.startswith("dropped_"))):
                raise ReplayError("Original raw retrieval response cannot be reconstructed safely")
            state = ctl.apply_retrieval(state, added, event["index_version"])
            if state.retrieval_log[-1] != log:
                raise ReplayError("Retrieval replay differs from recorded response")
            retrieval_i += 1
        else:
            if i != len(calls) or answer_i != len(answers) or retrieval_i != len(retrievals):
                raise ReplayError("Replay leaves unused source actions")
            trace = to_trace_record(state)
            if policy == "off" and trace != original_trace:
                raise ReplayError("Strict baseline replay does not reproduce the original trace")
            return {"state": state.to_dict(), "source": copy.deepcopy(record),
                    "reused_calls": reused, "job": None}
    raise ReplayError("Controller replay did not terminate")


def prepare(args):
    archive = Path(args.archive)
    if file_hash(archive) != args.archive_sha256:
        raise ReplayError("Source archive hash mismatch")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    source_dir = output / "original"
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names):
            raise ReplayError("Unsafe source archive paths")
        checksum_name = next(n for n in names if n.endswith("/SHA256SUMS.txt"))
        prefix = checksum_name.rsplit("/", 1)[0] + "/"
        for line in z.read(checksum_name).decode().splitlines():
            expected, name = line.split(maxsplit=1)
            if hashlib.sha256(z.read(prefix + name.lstrip('*'))).hexdigest() != expected:
                raise ReplayError(f"Source checksum mismatch: {name}")
        z.extractall(source_dir)
    source_dir = source_dir / prefix.rstrip("/")
    profiles, pools = rows(args.profiles), rows(args.b3)
    users = json.loads(Path(args.users).read_text(encoding="utf-8"))["user_ids"]
    if len(users) != 300 or set(pools) != set(users) or file_hash(args.b3) != B3_SHA:
        raise ReplayError("Expected the original frozen 300-user B3 validation inputs")
    catalog = load_catalog(args.documents)
    report = {"schema_version": SCHEMA, "official": False, "status": "prepared_pending_explanations_and_policy_acceptance",
              "source_archive_sha256": args.archive_sha256, "member4_agent_commit": AGENT_COMMIT,
              "ranking_repair": "stop_rule", "a18_enabled": False,
              "inputs": {k: file_hash(getattr(args, k)) for k in ("profiles", "b3", "users", "documents")},
              "candidates": {}}
    prepared_hashes = {}
    policy_without_label = None
    runtime_policy = None
    data_manifest_path = Path(args.profiles).parent / "manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    if data_manifest["file_sha256"][Path(args.documents).name] != report["inputs"]["documents"]:
        raise ReplayError("Movie documents differ from the original canonical manifest")
    report["implementation_sha256"] = source_snapshot()
    report["dataset_manifest_sha256"] = file_hash(data_manifest_path)
    for checkpoint in (750, 1000, 1250):
        source_run = source_dir / f"checkpoint-{checkpoint}"
        freeze = read_json(source_dir / f"freezes/checkpoint-{checkpoint}.json")
        if freeze["policy"]["source_sha256"]["dataset_manifest"] != report["dataset_manifest_sha256"]:
            raise ReplayError("Canonical manifest differs from the original freeze")
        runtime = json.loads((source_run / "progress_identity.json").read_text(encoding="utf-8"))["runtime"]
        if runtime_policy is None: runtime_policy = runtime
        if runtime != runtime_policy:
            raise ReplayError("Source candidates have different runtime policies")
        if freeze["policy"]["source_sha256"]["profiles"] != report["inputs"]["profiles"]:
            raise ReplayError("Profiles differ from original freeze")
        if freeze["policy"]["source_sha256"]["users"] != report["inputs"]["users"]:
            raise ReplayError("Frozen users differ")
        runs = {uid: read_json(source_run / f"progress/users/user-{uid}.json") for uid in users}
        directory = output / f"checkpoint-{checkpoint}"
        (directory / "prepared").mkdir(parents=True)
        jobs, counts = [], Counter()
        for uid in sorted(users):
            record = runs[uid]
            replay_episode(record, profiles[uid], [x["movie_id"] for x in pools[uid]["recommendations"]], catalog, policy="off")
            counts["baseline_traces_reproduced"] += 1
            prepared = replay_episode(record, profiles[uid], [x["movie_id"] for x in pools[uid]["recommendations"]], catalog)
            state = EpisodeState.from_dict(prepared["state"])
            cfg = state.config.to_dict(); cfg.pop("label")
            if policy_without_label is None: policy_without_label = cfg
            if cfg != policy_without_label:
                raise ReplayError("Candidates do not share the same agent policy")
            counts["a19_repaired_rankings"] += sum(d.get("repair") == "stop_rule" for d in state.decisions)
            counts["accepted_or_repaired_rankings"] += int(state.termination_reason != "fallback")
            prepared["checkpoint"] = checkpoint
            prepared["source_freeze"] = freeze
            if prepared["job"] is not None:
                job = prepared["job"]
                job["checkpoint"] = checkpoint
                job["checkpoint_files_sha256"] = digest(freeze["checkpoint_files"])
                job["required_model_settings"] = {
                    "device": "cuda", "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                    "base_revision": "775b11afaf83e0dc75bd5abaf90133e47b3ec082",
                    "max_input_tokens": 6144, "max_new_tokens": 1024,
                    "seed": freeze["policy"]["model"]["decoding"]["seed"],
                    "call_timeout_seconds": runtime["call_timeout_seconds"],
                    "startup_timeout_seconds": runtime["startup_timeout_seconds"],
                    "max_worker_restarts": runtime["max_worker_restarts"]}
                prefix_ms = max(0, record["episode"]["latency_ms"]["end_to_end"] - record["evidence"]["model_call_audit"][-1]["latency_ms"])
                job["remaining_episode_seconds"] = max(0, freeze["policy"]["agent"]["timeout_ms"] / 1000 - prefix_ms / 1000)
                job["job_sha256"] = digest(job)
                jobs.append(job)
                counts["new_explanation_calls_required"] += 1
            else:
                counts["complete_episodes_reused"] += 1
            path = directory / "prepared" / f"user-{uid}.json"
            atomic_write(path, prepared)
            prepared_hashes[relative_key(path, output)] = file_hash(path)
        write_rows(directory / "explanation_jobs.jsonl", jobs)
        counts["ranking_fallbacks"] = 300 - counts["accepted_or_repaired_rankings"]
        report["candidates"][str(checkpoint)] = dict(counts)
    report["agent_policy"] = policy_without_label
    report["source_runtime_policy"] = runtime_policy
    report["prepared_sha256"] = prepared_hashes
    atomic_write(output / "replay_plan.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "prepared_sha256"}, indent=2))


def verified_prepared(root, checkpoint):
    plan = json.loads((root / "replay_plan.json").read_text(encoding="utf-8"))
    if source_snapshot() != plan["implementation_sha256"]:
        raise ReplayError("Replay implementation changed; prepare a new replay plan")
    selected = []
    for name, expected in plan["prepared_sha256"].items():
        if name.startswith(f"checkpoint-{checkpoint}/"):
            if file_hash(root / name) != expected:
                raise ReplayError("Prepared replay state changed")
            selected.append(json.loads((root / name).read_text(encoding="utf-8")))
    return sorted(selected, key=lambda p:p['state']['user_id'])


def verify_response(job, response):
    if (response.get("schema_version") != SCHEMA or response.get("job_sha256") != job["job_sha256"]
            or response.get("checkpoint") != job["checkpoint"] or response.get("user_id") != job["user_id"]
            or response.get("checkpoint_files_sha256") != job["checkpoint_files_sha256"]):
        raise ReplayError("Explanation response identity mismatch")
    settings = response.get("model_settings", {})
    if any(settings.get(k, 2 if k == "max_worker_restarts" else None) != v for k,v in job["required_model_settings"].items()):
        raise ReplayError("Explanation response used different model settings")
    call = response.get("call", {})
    if call.get("prompt_sha256") != job["prompt_sha256"]:
        raise ReplayError("Explanation response prompt mismatch")
    if not call.get("error_type"):
        raw = call.get("raw_text")
        if not isinstance(raw, str) or text_hash(raw) != call.get("raw_sha256"):
            raise ReplayError("Explanation raw-output hash mismatch")


def journal(output, event):
    with (output / "attempts.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical({"timestamp":time.time(), **event}).decode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def generate_explanations(args):
    root = Path(args.prepared)
    prepared = verified_prepared(root, args.checkpoint)
    pending = [p for p in prepared if p["job"] is not None]
    output = root / f"checkpoint-{args.checkpoint}/responses"
    output.mkdir(exist_ok=True)
    settings = json.loads(Path(args.service_config).read_text(encoding="utf-8"))["model"]
    if (settings["device"] != "cuda" or settings["max_input_tokens"] != 6144
            or settings["max_new_tokens"] != 1024 or settings["call_timeout_seconds"] != 300
            or settings["startup_timeout_seconds"] != 300):
        raise ReplayError("Use the same CUDA/input/output/call/startup settings as the source runs")
    # Completed responses, including errors, are terminal; never silently retry them.
    jobs = []
    for item in pending:
        job = item["job"]; path = output / f"user-{job['user_id']}.json"
        if path.exists():
            response = json.loads(path.read_text(encoding="utf-8"))
            verify_response(job, response)
        else: jobs.append(item)
    if not jobs:
        print("All required explanation responses already exist."); return
    active_path = output / "active_attempt.json"
    if active_path.exists():
        previous = json.loads(active_path.read_text(encoding="utf-8"))
        if previous.get("status") == "started":
            prior_response = output / f"user-{previous['user_id']}.json"
            journal(output, {**previous, "status":"response_persisted_before_interruption" if prior_response.exists() else "interrupted"})
    model = ProcessModel(settings)
    try:
        for item in jobs:
            job = item["job"]
            if any(model.settings.get(k, 2 if k == "max_worker_restarts" else None) != v for k,v in job["required_model_settings"].items()):
                raise ReplayError("Local model settings differ from the frozen explanation job")
            if model.identity["files"] != item["source_freeze"]["checkpoint_files"]:
                raise ReplayError("Adapter/tokenizer differs from the original checkpoint")
            attempt = {"attempt_id":uuid.uuid4().hex,"user_id":job["user_id"],
                       "job_sha256":job["job_sha256"],"status":"started"}
            atomic_write(active_path, attempt)
            journal(output, attempt)
            audit = Timed(model, capture_raw=True)
            model.deadline = time.monotonic() + job["remaining_episode_seconds"]
            try:
                audit.generate(job["prompt"])
            except Exception as error:
                # The exact recorded failure will be passed to the existing fallback controller.
                if not audit.model_call_audit: raise
                call = audit.model_call_audit[-1]
                recovery = call.get("worker_recovery")
                if isinstance(recovery, dict) and recovery.get("status") == "failed":
                    stopped = {**attempt, "status": "batch_stopped_infrastructure",
                               "error_type": type(error).__name__, "error_message": str(error),
                               "worker_recovery": recovery}
                    journal(output, stopped)
                    atomic_write(active_path, stopped)
                    raise ReplayError(
                        "Inference worker recovery failed; remaining explanation jobs stay pending"
                    ) from error
            finally:
                model.deadline = None
            response = {"schema_version": SCHEMA, "job_sha256": job["job_sha256"],
                        "checkpoint": args.checkpoint, "user_id": job["user_id"],
                        "checkpoint_files_sha256": digest(model.identity["files"]),
                        "model_settings": model.settings, "runtime": model.runtime,
                        "call": audit.model_call_audit[-1]}
            response["generation_attempt_id"] = attempt["attempt_id"]
            verify_response(job, response)
            atomic_write(output / f"user-{job['user_id']}.json", response)
            completed = {**attempt,"status":"completed","error_type":response["call"].get("error_type")}
            journal(output, completed)
            atomic_write(active_path, completed)
            print(f"Saved explanation response for checkpoint {args.checkpoint}, user {job['user_id']}", flush=True)
    finally:
        model.close()


def finalize(args):
    root = Path(args.prepared)
    plan = json.loads((root / "replay_plan.json").read_text(encoding="utf-8"))
    catalog, profiles = load_catalog(args.documents), rows(args.profiles)
    if any(file_hash(getattr(args, key)) != plan["inputs"][key] for key in ("documents", "profiles", "b3")):
        raise ReplayError("Finalization inputs changed")
    # Check every required response before writing any complete export.
    all_prepared = {c:verified_prepared(root, c) for c in (750,1000,1250)}
    for c, values in all_prepared.items():
        for p in values:
            if p["job"]:
                response_path = root / f"checkpoint-{c}/responses/user-{p['job']['user_id']}.json"
                if not response_path.exists():
                    raise ReplayError("Explanation responses are still missing; no complete export was published")
                verify_response(p["job"], json.loads(response_path.read_text(encoding="utf-8")))
    output = Path(args.output);output.mkdir(parents=True, exist_ok=False)
    for checkpoint, values in all_prepared.items():
        directory = output / f"checkpoint-{checkpoint}";directory.mkdir()
        predictions, traces, telemetry, repairs, provenance = [], [], [], [], []
        for item in values:
            state = EpisodeState.from_dict(item["state"])
            calls = copy.deepcopy(item["reused_calls"])
            response = None
            if item["job"]:
                job=item["job"]
                response=read_json(root / f"checkpoint-{checkpoint}/responses/user-{state.user_id}.json")
                verify_response(job, response)
                state=apply_call(state,response["call"],catalog)
                calls.append({**response["call"],"call":len(calls)+1,"origin":"fresh_explanation"})
            trace=to_trace_record(state)
            prediction={"user_id":state.user_id,"split":"validation","method":"p2","recommendations":[
                {"movie_id":mid,"rank":i+1,"score":round(1-i/len(state.ranked),6)} for i,mid in enumerate(state.ranked)]}
            predictions.append(prediction);traces.append(trace)
            audit={"user_id":state.user_id,"telemetry":telemetry_record(state),"model_call_audit":calls,
                   "answers":item["source"]["evidence"]["answers"],"model_calls":len(calls),"search_calls":state.retrievals,
                   "replay":{"schema_version":SCHEMA,"original_episode_measurements":item["source"]["episode"],
                             "explanation_regenerated":response is not None,
                             "fresh_explanation_latency_ms":response["call"]["latency_ms"] if response else None}}
            telemetry.append(audit)
            provenance.append({"user_id":state.user_id,"controller_counts":controller_counts(state),
                               "source_freeze_sha256":digest(item["source_freeze"]),
                               "new_explanation_response":response})
            for decision in state.decisions:
                if decision.get("repair"):
                    original=next(c for c in calls if c.get("raw_sha256")==decision["raw_sha256"])
                    repairs.append({"user_id":state.user_id,"repair":decision["repair"],"strict_valid":False,
                                    "strict_error":decision["error"],"original_raw_text":original["raw_text"],
                                    "original_raw_sha256":decision["raw_sha256"],"repaired_action":decision["parsed"]})
        write_rows(directory/'p2.jsonl',predictions);write_rows(directory/'p2_trace.jsonl',traces)
        write_rows(directory/'telemetry.jsonl',telemetry);write_rows(directory/'ranking_repairs.jsonl',repairs)
        write_rows(directory/'provenance.jsonl',provenance)
        atomic_write(directory/'explanation_fallback_summary.json',
                     summarize_explanations(traces, {t['user_id']:t for t in telemetry}))
        context=ValidationContext(set(catalog),{p['user_id']:set(profiles[p['user_id']]['history_movie_ids']) for p in predictions},
                                  {p['user_id'] for p in predictions},'validation')
        validated=validate_predictions(directory/'p2.jsonl',context,method='p2',required_count=50,
            candidate_pool_path=Path(args.b3),trace_path=directory/'p2_trace.jsonl')
        if validated.report['error_count']:raise ReplayError(str(validated.report))
        atomic_write(directory/'validation.json',validated.report)
        atomic_write(directory/'replay_manifest.json',{
            'schema_version':SCHEMA,'official':False,'checkpoint':checkpoint,
            'status':'complete_replay_pending_team_acceptance','source_archive_sha256':plan['source_archive_sha256'],
            'ranking_repair':'stop_rule','a18_enabled':False,'member4_agent_commit':AGENT_COMMIT,
            'user_count':len(predictions),'output_sha256':{p.name:file_hash(p) for p in directory.iterdir() if p.is_file()},
            'timing_note':'Original observed episode timings and newly measured explanation timings are separate. '
                          'This is replay provenance, not a measured fresh-run or approved p2-run-manifest-v1.'})
    atomic_write(output/'status.json',{'schema_version':SCHEMA,'official':False,
        'status':'complete_replay_pending_team_acceptance','checkpoints':[750,1000,1250],
        'source_archive_sha256':plan['source_archive_sha256'],
        'note':'No held-out labels were read. Original measured timings remain separate from fresh explanation timings.'})
    print(f'Complete replay exports written to {output}; authoritative scoring/approval remains with Member 2.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('prepare')
    for name in ('archive','archive-sha256','profiles','documents','users','b3','output'):p.add_argument('--'+name,required=True)
    p.set_defaults(function=prepare)
    p=commands.add_parser('explain');p.add_argument('--prepared',required=True)
    p.add_argument('--checkpoint',type=int,choices=(750,1000,1250),required=True)
    p.add_argument('--service-config',required=True);p.set_defaults(function=generate_explanations)
    p=commands.add_parser('finalize')
    for name in ('prepared','profiles','documents','b3','output'):p.add_argument('--'+name,required=True)
    p.set_defaults(function=finalize)
    args=parser.parse_args();args.function(args)


if __name__=='__main__':main()
