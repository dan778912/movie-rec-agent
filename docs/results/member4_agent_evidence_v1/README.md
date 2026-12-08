# Member 4 agent evidence v1: grounding screen and replayed traces from real checkpoint outputs

**Status: interim evidence for acceptance items C1, C2 and C4 (Member 2's `docs/phase2_acceptance_checklist.md` on
`member2-phase2`).** Built 2026-11-30 by Member 4. No model was run: every model output here is one that Member 6's
checkpoints actually wrote. Complete live episodes (live search, and the model explaining the movies it actually
recommended) still have to come from Service B runs (Member 3's GPU smoke runs or the official 300-user runs).

## Inputs

| Input | Identity |
|---|---|
| Member 6's handoff `p2_member6_complete_handoff_v1.tar.gz` | SHA-256 `8738762aa10ede3c811cd86a01f99a14821a546dd449b20c03137d946a70d149` |
| Raw outputs, 20 per action on dev samples, steps 750 / 1000 / 1250 | SHA-256 `8dd03210…`, `9db2b47c…`, `2a7183eb…` (full values in the two summaries) |
| Member 1's v2 handoff ZIP (`member-1-samples-p2:data/processed/handoff/member1_p2_v2_handoff.zip`) | SHA-256 `18af124d1f42c1b57460db6ee0902c062aec17d5b7038c90f115553e08be32e2` |
| `p2_samples_dev.jsonl` and `p2_episodes_dev.jsonl` from that ZIP | samples `e471065c…` (the file Member 6 generated from) |
| `data/processed/ml25m-global-v1/movie_documents.jsonl` | `db9b7487…` |
| Agent code | `src/agent/` on `member4-p2-agent`; grounding screen `p2-grounding-screen-v1/flag` |

## Files

| File | What it holds |
|---|---|
| `grounding_explanations.csv` | One row per explanation the checkpoints wrote (600): checkpoint, sample, position, movie, screen status, problem codes and details, the model's text |
| `grounding_summary.json` | Counts per checkpoint, problem codes, and the same screen on Member 1's 4,000 training explanations |
| `replay_episodes.jsonl` | One record per checkpoint and replayed episode (42): each step with the real output's SHA-256, validity and error, the controller's events, where and why the replay stopped |
| `replay_summary.json` | Counts per checkpoint, the agent configuration, and the substitutions the replay makes |

## C4: grounding screen on real explanations

The screen's statuses are **triage annotations, not human grounding judgments** (Member 2 accepted them on that basis on
2026-11-30). Member 2's human audit on the fixed 30-user sample is separate and still to be done on real run traces.

| Explanations screened | passed_screen | needs_review | unsupported | Sets with an unsupported claim |
|---|---:|---:|---:|---:|
| Step 750 (20 sets, 200) | 176 | 18 | 6 | 3 |
| Step 1000 (20 sets, 200) | 191 | 9 | 0 | 0 |
| Step 1250 (20 sets, 200) | 186 | 14 | 0 | 0 |
| Member 1's training explanations (400 sets, 4,000) | 4,000 | 0 | 0 | 0 |

All 60 explanation sets were valid JSON for the shown top ten. What the flags are, with real examples:

* **`unsupported`, a tag shown nowhere** (step 750 only). Invented tags: *Patriot Games* "tagged … thunderbolt", *The
  Peacemaker* and *Speed* "tagged … arrest". Misquoted tags: *Twins* "funny movie" where the shown tag is "fun movie";
  *Steamboy* "visual stunning" for "visually stunning".
* **`needs_review`, a tag or genre shown for the user's own movies but not for this one.** For example *American History X*
  "tagged … oscar (best picture)", a tag that belonged to the user's history.
* **`passed_screen`.** For example *The Apostle*: "It is listed under Drama, but it shares no listed genre or tag with the
  movies you rated highly."

The screen checks titles, ratings, genres, tags and decades against what the prompt showed. It cannot judge a claim it
has no pattern for, which is why Member 2 reviews `passed_screen` rows too.

## C1 and C2: replayed traces with real model decisions

**How the replay works.** Member 6's outputs cover every step of 14 dev episodes per checkpoint. Each episode is run
through the real controller (`src.agent.controller`, default limits: 2 questions, 1 search, 100 movies, 8 control
events, no retries). Every model step is answered with the checkpoint's real output for the **byte-identical prompt**.
The replay stops, and records why, the moment the controller needs an output that was never generated.

**Substitutions, labelled in every record:** the simulator's answers and the search results are the ones the training
episode recorded (not a live search), and the ranking step shows the training pool, which includes up to five injected
held-out movies (decision A6), because that is the prompt the model's ranking was written for.

| Checkpoint | Reached the ranking step | Ranking accepted | Ranking rejected → B3 order | Stopped earlier: model's choice differs from training |
|---|---:|---:|---:|---:|
| 750 | 7 | 0 | 7 (`unbound_ids`) | 7 |
| 1000 | 5 | 0 | 5 (`invalid_action`) | 9 |
| 1250 | 7 | 2 | 5 (`invalid_action`) | 7 |

Every replay that reached the ranking step then stops at the explanation step, because that step shows a different
top ten (the model's own, or B3's) than any recorded explanation prompt.

**What this shows for C1 (model-driven controls).** Each `assess_sufficiency` and `evaluate_candidates` in the records
is the model's own output, with its SHA-256 and the training answer beside it. Guards and fallbacks are separate
records (`source: "fallback"` decisions and the `fallback_reason`). Examples:

* `step1250 / dev:1293:0`: model says sufficient → pool sufficient → **its ranking is accepted** (an exact ordering
  of the 53 movies shown).
* `step750 / dev:1136:0`: the model says **not sufficient** where the training episode went straight on; the
  controller asks for a question, and no recorded output exists for it.
* `step750 / dev:1142:0`: the training episode asked two questions; the model says **sufficient** at once.

Not shown here: a full clarification or a full `pool_sufficient: false` → search → ranking path. Before the ranking
step the model's decision differs from the training episode in 7, 9 and 7 of 14 episodes, and none of the episodes
that do follow the training path asks a question or searches. Those paths need live model calls.

**What this shows for C2 (safe failures).** Real rejected rankings take the frozen B3 order with the reason recorded:

* `step750 / dev:1293:0`: `invalid_action:rank_candidates:unbound_ids` (the ranking was not an exact ordering of the
  movies shown).
* `step1000 / dev:1293:0`: `invalid_action:rank_candidates:invalid_action` (duplicate movie IDs).

Timeouts, search errors, cap overrides and repeated questions are not in these 42 replays. Their controller behaviour
is pinned by the unit tests (`tests/test_agent_controller.py`, `tests/test_agent_decide.py`,
`tests/test_agent_explanation_fallback.py`); real examples should come from the Service B runs (Member 3's smoke run
already exercised an explanation deadline failure).

## Still needed for complete real traces

From Member 3's smoke outputs or the official runs: `p2_trace.jsonl`, `telemetry.jsonl` and
`explanation_fallback_summary.json`. Those carry complete episodes with a live search and the model's explanations
for the movies it recommended; the screen's results are in the telemetry, joined to Member 2's audit worksheet by user
and movie ID with the telemetry file's SHA-256.

**Update 2026-12-08:** Member 3's provisional 300-user runs supplied these. Complete real trace examples (clarification, search,
accepted ranking, every fallback, flagged explanations) are in [member4_run_review_v1](../member4_run_review_v1/README.md).

## Reproduce

```bash
python -m src.agent.evidence grounding --raw step750=raw_actions_checkpoint_750_20_per_task.jsonl --raw step1000=raw_actions_checkpoint_1000_20_per_task.jsonl --raw step1250=raw_actions_checkpoint_1250_20_per_task.jsonl --samples p2_samples_dev.jsonl --catalog data/processed/ml25m-global-v1/movie_documents.jsonl --output-dir OUT/grounding
```

```bash
python -m src.agent.evidence replay --raw step750=raw_actions_checkpoint_750_20_per_task.jsonl --raw step1000=raw_actions_checkpoint_1000_20_per_task.jsonl --raw step1250=raw_actions_checkpoint_1250_20_per_task.jsonl --samples p2_samples_dev.jsonl --episodes p2_episodes_dev.jsonl --catalog data/processed/ml25m-global-v1/movie_documents.jsonl --output-dir OUT/replay
```

The raw outputs are in Member 6's handoff under `evidence/parse-tests/`; the samples and episodes are in Member 1's v2
ZIP under `data/`.
