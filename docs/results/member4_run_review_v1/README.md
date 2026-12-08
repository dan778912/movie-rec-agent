# Member 4 run review v1: Member 3's provisional 300-user P2 runs

**Status: review of provisional runs, not an official evaluation.** Built 2026-12-08 by Member 4 at Member 3's request
("action/parser review"). No model was run and nothing in the runs was changed. Quality scores (NDCG and so on) are Member 2's and
need the targets, which are not in the handoff.

## Inputs

| Input | Identity |
|---|---|
| Member 3's handoff `member3-p2-provisional-validation-handoff-v1.zip` | SHA-256 `e9a24603615ceaf1b9869e29f2443c16231be76b07f8999cc57a4bb0b2c6d3ce`; all 943 inner checksums verified |
| Run code | `member-3-service-b-retrieval` at `1dc5a5e`; its frozen `src/agent/` files match `member4-p2-agent` at `211a274` byte for byte |
| Runs | `checkpoint-750/`, `checkpoint-1000/`, `checkpoint-1250/` from the ZIP: `telemetry.jsonl`, `p2_trace.jsonl`, `p2.jsonl` (SHA-256 of each in `run_review_summary.json`) |
| Settings (from the handoff) | RTX 3060 laptop GPU, 300 s per model call, 700 s per episode, 1,024 output tokens, greedy, one user at a time, 50-movie B3 pools (100 after a search) |
| Review code | `src/agent/run_review.py` on `member4-p2-agent` |

## Files

| File | What it holds |
|---|---|
| `run_review_summary.json` | Per checkpoint: parser re-check, safe-failure checks, paths, model decisions, fallback reasons, ranking classes, what-if counts, grounding counts, latency per action, calls at the token cap |
| `trace_examples.jsonl` | Ten complete real episodes, one per path in Member 2's acceptance checklist (below): every model output with its verdict, timing and SHA-256, the controller's events, the search log, and the recommended top ten with each explanation and its screen status |
| `flagged_explanations.csv` | Every model-written explanation the grounding screen did not pass (1,132 rows): checkpoint, user, position, movie, status, problems, text |

## 1. The agent did what it was designed to do

| Check | Step 750 | Step 1000 | Step 1250 |
|---|---:|---:|---:|
| Model outputs parsed again: same verdict and reason code | 1,304 of 1,304 | 2,060 of 2,060 | 1,389 of 1,389 |
| Calls with no output (timeout, then worker unavailable) | 0 | 0 | 8 |
| Fallback episodes that recommend exactly the B3 order | 292 of 292 | 300 of 300 | 250 of 250 |
| Accepted rankings that are the final list | 8 of 8 | none | 50 of 50 |
| Failed users | 0 | 0 | 0 |

## 2. Why rankings were rejected

| Ranking outcome | Step 750 | Step 1000 | Step 1250 |
|---|---:|---:|---:|
| Accepted | 8 | 0 | 50 |
| **Complete, then kept going**: every shown movie listed once, then more IDs (usually until the 1,024-token cap) | 2 | **152** | **140** |
| Near miss: a closed list with movies missing, repeated or not shown | **171** | 1 | 45 |
| Cut off before the list was complete (loops) | 14 | 147 | 57 |
| Not parseable / no output (timeout) | 1 / 0 | 0 / 0 | 3 / 4 |
| Did not reach ranking (repeated question) | 104 | 0 | 1 |

**What two proposed rules would do** (what-if counts from these outputs, not results; neither rule is adopted):

| Model rankings out of 300 | Step 750 | Step 1000 | Step 1250 |
|---|---:|---:|---:|
| Now | 8 | 0 | 50 |
| With the stop rule (A19): read the list only until every shown movie is listed once | 10 | 152 | 190 |
| With the stop rule and ranking completion (A18): also fill near misses in B3 order | 181 | 153 | 235 |

The stop rule changes no movie the model chose. Whether these rankings beat B3 is unknown until Member 2 scores them. Accepted rankings
at step 1250 share a median 8 of their top 10 movies with B3's top 10, so they change the top of the list a little.

**Both rules are now built and switched off** (`AgentConfig.ranking_repair`, default `off`; `src/agent/ranking_repair.py`,
2026-12-08). A run turns one on only if Member 2 accepts it. The counts above come from the same code the controller would use.

### What-if ranking files (not in git)

`--what-if-dir` writes, per checkpoint, the prediction file each setting would have produced from these recorded outputs:
the controller's own repair applied to each rejected ranking, every other user copied unchanged. **They are what-if files for
comparison, not an export:** explanations and traces were not regenerated, and neither rule is adopted. Each has 300 users with 50
distinct movies from that user's final pool; no changed user ends up with B3's top 10.

| File | Users changed | SHA-256 |
|---|---:|---|
| `step750.stop_rule.p2.jsonl` | 2 | `6e2b53a21a8fffee6df653a1dc8741d2b46e42f5e16d3aff574bdd5a64d13486` |
| `step750.stop_rule_and_completion.p2.jsonl` | 173 | `dfa93797112e3ec61600d5d271402e6cf6e1346944b63502f0ac5edcaa6f4946` |
| `step1000.stop_rule.p2.jsonl` | 152 | `1e42c5583ec86f43f4676437ba132a6c87e24d48487f5f04f4d0fe3259d7f73a` |
| `step1000.stop_rule_and_completion.p2.jsonl` | 153 | `ca8384790c2c35bc9f6fe3f4bf79b60b76dec8fc15d5930f8b09eac975a02ac8` |
| `step1250.stop_rule.p2.jsonl` | 140 | `5beec50d4c36a6c29561d86a9a43b781e000ebadfa890cd32c40aae40b1b05db` |
| `step1250.stop_rule_and_completion.p2.jsonl` | 185 | `8be21d23fa1b28217cd278f8da9642da784bf5d4ad1c83c607534958f4a3c056` |

Like Member 3's run outputs they stay outside git (about 0.7 MB each); the command below recreates them byte for byte from the ZIP.
Member 2 can score them beside the as-run `p2.jsonl` to see what each rule would change before deciding.

## 3. Real trace examples (checklist C1, C2, C4)

Each example is the lowest user ID with that path, from the checkpoint where the path is most common.

| Kind | Checklist | Checkpoint / user | What happens |
|---|---|---|---|
| `model_ranking_accepted` | C1 | 1250 / 1991 | Model: enough information → pool is fine → ranking accepted (65 s) → its own ten explanations (105 s) |
| `two_clarifications` | C1 | 1000 / 935 | Model asks two different questions; the simulator answers both (themes: "animation", "parody"; "spoof", "super hero") |
| `wider_retrieval` | C1 | 1250 / 4845 | Two questions, then the model judges the 50 movies not enough and writes a search query; 50 movies are added |
| `fallback_ranking_skipped_movies` | C2 | 750 / 1991 | Ranking lists 48 of 50 movies → `unbound_ids` → exact B3 order |
| `fallback_ranking_complete_then_kept_going` | C2 | 1000 / 2444 | Ranking lists all 50, then keeps writing (151 IDs, token cap) → `invalid_action` → exact B3 order. The stop rule would accept it |
| `fallback_ranking_cut_off` | C2 | 1000 / 1991 | Ranking loops before the list is complete, cut off at 1,024 tokens → exact B3 order |
| `fallback_repeated_question` | C2 | 750 / 4845 | Second question repeats the first → `repeated_question` → exact B3 order |
| `fallback_model_timeout` | C2 | 1250 / 39861 | Ranking call times out at 301 s → exact B3 order; the explanation call finds the worker restarting → catalog-metadata explanations |
| `explanation_fallback_invalid_output` | C2 | 1250 / 15373 | The model's explanations do not cover the shown top ten → ranking kept, explanations from catalog metadata |
| `grounding_unsupported` | C4 | 750 / 4838 | An explanation cites a tag shown nowhere; kept unchanged and flagged (policy `flag`) |

Not covered by any real episode: a clarification or a search that ends in an accepted model ranking. All 33 episodes at step 1250 with
questions or a search ended in the B3 order, so these runs cannot show whether clarification or wider retrieval helps.

## 4. Explanations (checklist C4)

Model-written explanations only; the screen's statuses are triage annotations, not human judgments (Member 2, 2026-11-30).

| | Step 750 | Step 1000 | Step 1250 |
|---|---:|---:|---:|
| Screened | 2,920 | 2,960 | 2,860 |
| `passed_screen` | 2,435 | 2,605 | 2,568 |
| `needs_review` | 335 | 288 | 225 |
| `unsupported` | 148 (5.1%) | 64 (2.2%) | 64 (2.2%) |
| Catalog-metadata explanations instead (model output unusable or model unavailable) | 8 users | 4 users | 14 users |

The commonest flags: a tag or genre that was shown for the user's own movies but not for this movie (`needs_review`), a tag shown
nowhere (`unsupported`), and "you said" with no answer given (`answer_reference_without_answer`).

## 5. Timings on the RTX 3060 (median / slowest)

| Action | Step 750 | Step 1000 | Step 1250 |
|---|---|---|---|
| Ranking | 79 s / 251 s | 222 s / 246 s | 205 s / 286 s |
| Explanations | 130 s / 208 s | 105 s / 177 s | 106 s / 194 s |
| Whole episode, model time (mean / slowest) | 201 s / 441 s | 347 s / 432 s | 286 s / 504 s |

Four step-1250 rankings hit the 300 s call limit. Under the proposed 1.5× rule these runs suggest about 430 s per call and 760 s per
episode on this GPU. The stop rule would also make ranking calls shorter. Member 3 agreed (2026-12-08) that Service B will wait for a
restarted model worker before the explanation call.

## Reproduce

```bash
python -m src.agent.run_review --run step750=checkpoint-750 --run step1000=checkpoint-1000 --run step1250=checkpoint-1250 --output-dir OUT --what-if-dir WHAT_IF
```

Run it from the repository root with the three run folders from the extracted ZIP.
