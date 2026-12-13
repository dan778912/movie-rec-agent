# Member 3: A19 replay without rerunning recommendation episodes

This workflow preserves the original 900 provisional episodes. It uses Member 4's
`78b71487c7928e43309b60d6b0bde82555fff160` controller and ranking repair code.
The default remains `ranking_repair: off`. The explicit replay path uses only
`stop_rule` (A19), never A18 completion. It does not select a checkpoint or score
held-out targets. Approval of a final evaluation policy remains separate.

## What is verified

`python -m src.app.service_b.replay prepare` verifies the original ZIP and all
943 internal checksums, frozen user/profile identities, exact B3 pools, canonical
movie documents, original prompt/raw-output hashes, strict parser verdicts,
recorded clarification answers and retrieval responses, and model-action order.
It first reproduces each original trace under strict parsing. It then applies
A19 through the same controller. A changed control/retrieval path is rejected;
it is never silently invented. A18 is explicitly excluded.

A saved explanation is reused only when its full rendered prompt is identical.
Changed prompts are queued for one fresh explanation call, with the same adapter,
tokenizer, base model/revision, seed, token settings, and 300-second call limit.
The budget is the original 700-second episode limit less its observed prefix
work, without inventing faster historical ranking times. Recovery uses the
bounded next-call policy. Completed response files, including failed calls, are
terminal. An attempt journal preserves interrupted generation evidence.

## Verified December 11 preparation

| Checkpoint | Original traces reproduced | A19 accepted or repaired ranks | Complete episodes reused | New explanation calls |
|---|---:|---:|---:|---:|
| 750 | 300 | 10 | 298 | 2 |
| 1000 | 300 | 152 | 148 | 152 |
| 1250 | 300 | 190 | 160 | 140 |

These are replay/preparation counts, not recommendation-quality scores. No GPU
inference was performed during preparation. All 606 unaffected episodes are
reused in full; only 294 explanation calls are needed. No assessment, question,
retrieval or ranking model call needs to be regenerated for this A19-only replay.

## Commands

Prepare once with the original source archive hash, validation profiles,
canonical documents, saved users and exact B3 JSONL:

```text
python -m src.app.service_b.replay prepare --archive SOURCE.zip --archive-sha256 e9a24603615ceaf1b9869e29f2443c16231be76b07f8999cc57a4bb0b2c6d3ce --profiles data/processed/ml25m-global-v1/validation_profiles.jsonl --documents data/processed/ml25m-global-v1/movie_documents.jsonl --users configs/validation_users_300_v1.json --b3 outputs/predictions/incoming/member3-validation/b3.jsonl --output NEW_PREPARED_DIRECTORY
```

On the CUDA laptop, run only the queued explanations, one checkpoint at a time.
Use each existing ignored checkpoint-specific service configuration:

```text
python -m src.app.service_b.replay explain --prepared PREPARED_DIRECTORY --checkpoint 750 --service-config EXISTING_750_CONFIG.json
python -m src.app.service_b.replay explain --prepared PREPARED_DIRECTORY --checkpoint 1000 --service-config EXISTING_1000_CONFIG.json
python -m src.app.service_b.replay explain --prepared PREPARED_DIRECTORY --checkpoint 1250 --service-config EXISTING_1250_CONFIG.json
```

Repeating an explanation command reuses verified completed response files and
runs only jobs without one. It does not retry recorded failed explanation calls.
An interrupted in-flight attempt is journaled rather than counted as a completed
response. Do not mutate code or prepared state between these commands: the plan
binds the implementation, inputs, checkpoints and full prompts by SHA-256.

Finalize after every required response exists:

```text
python -m src.app.service_b.replay finalize --prepared PREPARED_DIRECTORY --profiles data/processed/ml25m-global-v1/validation_profiles.jsonl --documents data/processed/ml25m-global-v1/movie_documents.jsonl --b3 outputs/predictions/incoming/member3-validation/b3.jsonl --output NEW_EXPORT_DIRECTORY
```

Finalization refuses missing or mismatched responses, applies the ordinary
explanation validation/fallback, and runs Member 2's structural prediction/trace
validator without reading labels. It writes complete predictions, traces,
telemetry, separate original invalid outputs and A19 repairs, provenance,
validation and `p2-a19-replay-v1` manifests.

These manifests explicitly distinguish original measured episodes from fresh
explanation measurements. They are not disguised as measured new full episodes
or approved `p2-run-manifest-v1` receipts. Do not rewrite old runtime statistics,
retroactively claim early generation stopping, fabricate approval, or present
CPU replay time as GPU inference latency. Member 2 must review the replay
manifest/approval contract before declaring the exports official.
