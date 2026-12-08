# Member 4 agent module — open decisions and how the code handles them

**Status: working draft by Member 4. Nothing here is team-approved.** It records where the sources
disagree or say nothing, what `src/agent/` does in the meantime, and which setting changes the
behaviour. It follows the format of [member1_p2_team_decisions.md](member1_p2_team_decisions.md).

Written 2026-11-19 against these exact sources; re-check them before relying on this page:

| Source | Ref |
|---|---|
| This branch's base (Member 1's samples, shared prompt text and action grammar) | `member-1-samples-p2` at `321c28443bca3e502ebcf393a079ba6527109027` |
| Proposed interface contract, protocol, evaluator | `origin/member2-phase2` at `9032fd13c62b7b18d3c53a2e3c685c53f4f49b55` (`docs/phase2_interface_contract.md`: "proposed v1") |
| Service A and its provisional `/decide` client | `origin/member5-service-a` at `853512100a7d4175ac8b3eff49f794d2a6e277db` |
| Submitted midterm report, section on limits | "Invalid actions or exhausted budgets fall back to ranking available candidates." |

**What "default" means below:** the value the code uses if nobody decides. Each default is a
proposal taken from a named source, chosen to be easy to change. It is not a recommendation to the
team and not an approved setting. Configuration lives in `AgentConfig` (`src/agent/config.py`) and
every trace carries the configuration it ran with (`label: "unratified-defaults"`).

## Register

| ID | Question | What the sources say | What the code does now | Setting | Who needs to decide |
|---|---|---|---|---|---|
| **A1** | What happens when a budget runs out and the latest judgment is still "no"? | **Conflict**, see below. | Both rules implemented. Default `fallback_b3_order`. Member 2 (2026-11-24) fixed the B3 order for the first validation run; ranking the pool on exhaustion would be a separately versioned contract change. | `exhaustion_policy` | Members 2 and 1, then the whole team (the final report must describe what runs) |
| A2 | Operational limits: questions, retrievals, pool size, event cap | Member 1 trained at 2 questions, 1 retrieval, 50 → at most 100. The proposed trace allows 8 control events. These agree: 8 is exactly the worst case of 2 + 1 (3 assessments + 2 questions + 2 pool checks + 1 retrieval). The protocol assigns the online loop cap and timeouts to Member 4. None is ratified. | 2 / 1 / 100 / 8. A question or retrieval is refused when its follow-up events would not fit under the cap. | `max_clarifications`, `max_retrievals`, `max_pool_size`, `max_control_events` | Members 1, 2, 3, 4. Freeze on validation data before any test inference. |
| A3 | A model output that cannot be used, or a failed model call | The contract allows the frozen fallback for it but ratifies no numeric validity threshold. With greedy decoding a retry repeats the same prompt. Timeouts belong to whoever owns the model client. | No retry; the first unusable output, or an exception from the model call, at a step triggers the B3 fallback (any policy). The raw output's SHA-256 (none for an exception) and the reason are recorded. | `max_invalid_actions_per_step` | Members 2, 4, 6 (after seeing real checkpoint output) |
| A4 | What to do with an explanation the grounding screen marks `unsupported`, or with no usable explanation at all | No rule. The contract requires explanations in every episode, including fallbacks, and says the manifest states the explanation policy. The audit rubric is human. | `grounding_policy`: `flag` (default: keep the text, record the problems), `repair` (replace only that explanation with a text built from the movie's own displayed fields), `reject` (treat as unusable: retries, then `failed`), `off`. Unusable explanations end the episode `failed`: the ranking is kept, no text is invented, no trace is produced, and the caller returns an explicit error. Member 2 specified a labelled catalog-metadata fallback for the first real validation run (2026-11-24). `explanation_failure_policy="template"` implements it with their exact event fields; it stays off unless a run's config sets it ([details](#template-explanation-fallback-built-2026-11-24-off-by-default), [their reply](#member-2s-reply-2026-11-24-member2-phase2-at-bab49dc)). | `grounding_policy`, `explanation_failure_policy` | Decided for the first run by Member 2; Member 3 sets it in the run config |
| A5 | Ranking length | The prompt asks the model to rank the whole pool (50–100). The contract's rank event is the 50 prediction IDs. | The model's output must be a permutation of the pool shown; the top `ranking_size` are kept. The full ranking's digest is in telemetry. Explained movies are `min(10, ranking_size)` because the shared validator requires exactly that. | `ranking_size` | Member 2 to confirm |
| A6 | Rank step: does training on pools with injected held-out items transfer to retriever-only pools at inference? | Member 1's report documents the injection as deliberate supervision (up to 3 held-out positives and 2 dislikes added to the final pool; the committed example has 105 candidates where the retriever returned 100, and all 3 injected positives land in the explained top ten). At inference no such movies exist. Member 6 has replied (relayed 2026-11-19): inference compatibility is intended and will be tested before checkpoint selection; Member 1 confirmed on 2026-11-23 that nearly all ranking examples carry the injected items ([group updates](#group-updates-2026-11-23); [details](#a6-in-detail-what-is-known-after-member-6s-reply)). Whether the mismatch costs anything is still unmeasured. | Strict: a ranking must be a permutation of the pool shown, and `injected_movie_ids` is never emitted. A test replays Member 1's example and pins this. A question, not a defect claim. | none | Member 6 (testing on plain 100-movie pools); see [member4_team_review_note.md](member4_team_review_note.md) |
| A7 | Retrieval interface and ownership | The model emits a free-text `query`. Member 3's interface does not exist yet. Unspecified: who removes duplicates, watched movies and over-cap results, and who updates the dynamic profile from clarification answers. | The caller receives `query` and `max_new`. The controller filters defensively (pool members, watched, duplicates, over-cap) and logs counts per retrieval. Answers go into the prompt's Clarifications block; `profile_text` is never edited. | none | Members 3 and 4 |
| A8 | Repeated questions | The prompt says not to repeat. The protocol assigns the handling to Member 4. **But Member 1's training targets repeat the first question word for word in 210 of 1,112 second questions (dev: 21 of 93)**, found 2026-11-27 ([details](#raw-output-checker-built-2026-11-27)). In Member 3's 300-user runs (2026-12-07) step 750 asks one fixed question text, so all 104 users who reached a second question repeated it and got the B3 order; steps 1000 and 1250 alternate two texts (1 repeat in 900 episodes) ([review](#member-3s-provisional-300-user-runs-2026-12-07)). | A question matching an earlier one (ignoring case, punctuation, spacing) is an unusable output. | `reject_repeated_questions` | Member 4 proposes after seeing real outputs; Members 1 and 2 to acknowledge |
| A9 | Strict versus lenient JSON | Training completions are one bare JSON object. No real P2 checkpoint output has been seen. | Strict (Member 1's `parse_action`): no code fences, no prose. Nothing is repaired silently. `python3 -m src.agent.raw_output_check` measures, per action, how many rejected outputs only needed a fence or surrounding text removed. | none | Revisit with the measured invalid-output rate from the real checkpoint |
| A10 | Live pause and resume | Service B is stateless. Service A resends `clarifications` (`{question, answer}`) on every call. The contract proposes envelope fields (`contract_version`, `request_id`, `decision_trace`) but names no error codes. | Two ways to continue are offered. `decide` rebuilds the state from the replayed clarifications: each counts as 2 control events against the cap, so the budget is not reset, and earlier events are not invented (replayed answers get `answer_source: "client_supplied"`). `resume` continues from a stored state and keeps its full event history. Both give the same recommendations in the example. A live trace is assembled across calls by Service A. | none | Members 3, 5, 2 |
| A11 | Prompt length for 50–105 candidates (Member 1's D2) | About 4.6k tokens versus P1's 1,024. Options: longer training length, chunking, shorter lines. | Renders the full pool with the shared `p2-prompt-v1`. No chunking. Measured on the real 300 validation pools: see [the rehearsal](#real-data-rehearsal-stand-in-model). | none in this module: Service B's model client rejects an over-length prompt and `decide` records that as `model_error` ([details](#a11-in-detail-the-5120-token-proposal)) | Settled by measurement on 2026-11-24: Member 6's real-tokenizer audit verifies training at 6,656 and recommends serving at 6,144 in / 1,024 out, the same as Member 3's config ([tokenizer audit](#member-6s-tokenizer-audit-2026-11-24)); Members 4 and 6 for a changed renderer (it needs a new `PROMPT_VERSION` and regenerated samples) |
| A12 | Who writes the offline runner (loops over the saved users, calls the controller and the answer simulator, writes prediction/trace/manifest files)? | Member 1 suggested it is Member 4's. The October work split does not list it. On 2026-11-23 Member 3's branch turned out to contain one ([group updates](#group-updates-2026-11-23)). | Not written here. The online `decide` entry point is a different thing and is included. | n/a | Member 3 wrote it and said on 2026-11-23 it owns the 300-user inference/export run with this controller; Member 2 keeps authoritative scoring and comparisons |
| A13 | Termination labels outside the contract | The proposed contract defines only `recommend` and `fallback`. | `budget_exhausted_rank` (under `rank_available_pool`) and `failed` are this module's own labels. See the A1 evidence. | n/a | Member 2, if A1 picks rank-available |
| A14 | Validator coverage | Member 2's trace validator is on an unmerged branch. | The in-repo oracle is Member 1's `validate_episode`. A one-off cross-check against Member 2's validator at `9032fd1` is recorded below and was re-run after the grounding work with the same result. | n/a | Add a permanent test once the branches merge |
| A15 | Which claims and evidence count as grounded? | The work split names a "grounding check" without criteria. Member 2 has a human audit rubric; Member 1 has a checker for its own template explanations. | A deterministic screen, `src/agent/grounding.py`, of what is mechanically checkable (see below). It never says "supported": that is the human audit's word. | `grounding_policy` | **Settled 2026-11-30:** Member 2 accepts the screen's statuses as triage annotations, not human judgments ([update](#member-2s-update-2026-11-30-member2-phase2-at-f4576a3)) |
| A16 | Adapter shapes between the controller and Service B | Member 3's branch `member-3-service-b-retrieval` now implements these interfaces ([group updates](#group-updates-2026-11-23)). | `ModelClient.generate(prompt)`, `Retriever.initial_pool(...)` / `search(...)`, a `catalog` mapping, and `decide` / `resume` returning a Service-A-shaped response plus the explicit state. Proposed in `src/agent/decide.py` and shown running in `src/agent/example.py`. Timeouts belong to the client. | n/a | Member 3 implemented them unchanged; no change requested |
| A17 | Which fallback trigger codes do we declare, and what do the controller-derived manifest counts mean? | Member 2's proposed `p2-run-manifest-v1` wants per-user counts and a fallback trigger taken from a list the producer freezes. It does not say which codes. Its test fixture uses three examples: `timeout`, `invalid_action`, `loop_cap`. | `src/agent/manifest.py` proposes 11 codes, definitions of `invalid_action_count` and `loop_cap_hit`, and parser and explanation-policy version strings. Latency, cost, timeouts and answerability come from the caller. Details below. | constants in `manifest.py` | **Settled 2026-11-30:** Member 2 accepts the 11 codes exactly and the count definitions ([update](#member-2s-update-2026-11-30-member2-phase2-at-f4576a3)) |
| **A18** | A ranking that is almost, but not exactly, the pool shown | **New, 2026-11-28.** Member 6's three shortlisted checkpoints almost never return an exact permutation: under the controller's rules 0/20 (step 750), 0/20 (1000) and 3/20 (1250) dev rankings are usable. Step 750 skips a few movies and closes the list early, step 1250 lists one twice or adds one at the end, step 1000 writes every movie and then does not stop ([root cause](#ranking-root-cause-2026-11-30)). In 33 of the 34 parseable rankings the top 10 are shown, distinct movies ([details](#member-6s-checkpoints-through-the-checker-2026-11-28)). | Strict by default: any ranking that is not an exact permutation is rejected and the user gets the B3 order. **Built 2026-12-08, off by default:** `ranking_repair="stop_rule_and_completion"` keeps the model's order, drops repeats and unshown movies and adds the missing ones in the order shown, when the model supplied at least the ten explained movies ([details](#ranking-repair-built-2026-12-08-off-by-default)). In Member 3's 300-user runs it would add 171, 1 and 45 model rankings on top of the stop rule (A19) ([review](#member-3s-provisional-300-user-runs-2026-12-07)). | `ranking_repair` | Member 2 (contract), with Members 4 and 6, **before the 300-user run** |
| **A19** | A ranking that lists every shown movie once and then keeps going | **New, 2026-12-07**, from Member 3's 300-user runs: the commonest ranking failure at steps 1000 and 1250. The first 50 (or 100) IDs are an exact ordering of the pool, then the model writes more IDs, usually until the 1,024-token cap: 2, 152 and 140 of 300 rankings ([review](#member-3s-provisional-300-user-runs-2026-12-07)). | Strict by default: the output is rejected (`invalid_action` when cut off, `unbound_ids` when closed with extra IDs) and the user gets the B3 order. **Built 2026-12-08, off by default:** `ranking_repair="stop_rule"` ([details](#ranking-repair-built-2026-12-08-off-by-default)). | `ranking_repair`. Proposal: a **stop rule**, read a ranking only up to the point where every shown movie has been listed once (or, the same thing in generation, close the list there). No movie choice changes. Labelled and counted separately. | Member 2 (contract); Members 3 and 6 if done in generation |

## A1 in detail: the two fallback rules

| | Midterm report (submitted) and Member 1's reading | Proposed v1 contract (Member 2) |
|---|---|---|
| Trigger | "Invalid actions or exhausted budgets" | A `false` judgment the loop cannot resolve, or a model/retrieval error. The producer "may" use the fallback. |
| What is ranked | The available candidates. Member 1 reads this as the model ranking the current pool: "proceed to ranking the available candidates". | The frozen B3 order, exactly, even if the trace recorded an earlier expansion. |
| Trace label | Not specified | `termination_reason: "fallback"` plus `fallback_reason` and `fallback_source: "frozen_b3_order"` |
| A `recommend` trace | Not specified | Requires the latest sufficiency and pool judgments to be `true` |
| Explanations | Not specified | Still required for the top ten |

The two are not obviously the same thing. For an *invalid action* they can agree if "available
candidates" means the B3 candidates, and the controller handles that case the contract's way. They
disagree for an *exhausted budget*: ranking the current pool by the model versus returning B3's
order. Under the contract's way, users whose budget runs out get B3's performance by construction.

**What the code does.** `exhaustion_policy` selects the rule for exhausted budgets only:

* `fallback_b3_order` (default): the contract's rule.
* `rank_available_pool`: the model ranks the pool it has, and the trace is labelled
  `budget_exhausted_rank`.

Errors (a retrieval failure) and unusable outputs always use the contract fallback under either
setting, because "rank what you have" needs a working model and a trusted pool.

**Evidence, so the choice is informed.** Two checks, both on scripted test doubles (they exercise
the controller, not a model):

1. *Member 1's `validate_episode`* accepts both kinds of trace only in its lenient mode
   (`allow_fallback=True`) and rejects both in strict mode. It cannot tell the rules apart. Pinned
   by `ConflictingExhaustionRulesTest`.
2. *Member 2's real validator* (`src/evaluation/validate.py` at `9032fd1`, run from an extracted
   copy outside this repository on 2026-11-19). 515 scripted users: every one of the 512 yes/no
   paths through the two judgments, plus an unusable first output, an empty retrieval and a
   retrieval error. Results:
   * `fallback_b3_order`: **all 515 users accepted** (336 `recommend`, 179 `fallback`).
   * `rank_available_pool`: **177 users rejected, and exactly those**: the ones labelled
     `budget_exhausted_rank`, with the message "termination_reason must be 'recommend' or
     'fallback'". The other 338 were accepted.

   So choosing rank-available needs Member 2 to extend the evaluator. This cross-check is not a test
   in the repository because it needs code from another unmerged branch (A14).

**Questions for the decision.** Is Member 2's evaluator the authority, so the report is reworded to
match the contract? Or is the submitted wording the intent, so the contract and evaluator change?
Under the contract, exhausted-budget users are scored on B3's order; under rank-available they are
scored on the model's. That affects what P2's headline numbers mean, so it should be decided before
validation runs, not after seeing results.

## A6 in detail: what is known after Member 6's reply

**Member 6's reply** (relayed by Priyanka on 2026-11-19; not independently confirmed by me): the P2
checkpoint should be compatible with retriever-only pools at inference. The injected held-out items are
understood as a training-only way to give the ranking step useful supervision, not an inference
requirement. Member 6's code will not assume exactly 105 candidates, and the checkpoint will be tested on
ordinary 100-item retriever-only pools before it is selected. Member 6 also asked Member 1 to confirm that
(a) injected items come only from training-period data, (b) the model input does not mark which
candidates were injected, and (c) the training or validation handoff includes some retriever-only
examples, so the mismatch can be measured directly.

**What the repository shows on those three points.** This is my reading of Member 1's code at `321c284`,
offered as evidence for Member 1 to check, not as Member 1's confirmation.

| Point | What I found | Where |
|---|---|---|
| (a) provenance | Users are drawn from `train_ratings.csv` (training-period data), excluding the frozen validation and test user lists. Injected movies are that user's own later ratings (positives rated 4 or more, dislikes rated 2.5 or less) after the episode's anchor, and the shared checks require each one to be a held-out rating. | `src/data/p2_samples.py` (user draw, `positives`/`negatives`, injection), `src/data/p2_checks.py` (`injection` check), `configs/p2_samples_v1.json` (`exclude_user_lists`) |
| (b) marking | In the one committed rank example (`train:9:1`), the ids appear only in `provenance.label_basis.injected_movie_ids`, not in the `prompt`, `completion`, `state` or `target`. The five injected movies use the same line format as the rest and sit at scattered prompt positions (lines 14, 19, 63, 92, 115 of 120), consistent with random insertion. I checked one example, not the full training file, which is not in the repository. | `docs/p2_sample_examples.jsonl` record 9 |
| (c) retriever-only examples | Not present as far as I can see. The `inject_*` settings are global and `build()` applies them whatever the split, so dev rank samples would also contain injected items. If so, a dev run would not by itself measure the retriever-only case. Member 1 should confirm this. | `src/data/p2_samples.py` (no split condition around the injection), `configs/p2_samples_v1.json` |

**What this means for the controller.** Nothing changes. The controller already requires a ranking to be
a permutation of the pool it showed, and it never assumes a pool size. That matches Member 6's
description of inference. If the held-out items are not marked in the prompt, there is no marker the
model could rely on at training time that disappears at inference. A subtler cue is still possible, for
example injected movies being less similar to the profile than retrieved ones. That is a hypothesis, not a
finding, and it is exactly what a retriever-only comparison would test.

**Still open:** Member 1's confirmation of (a) to (c); whether retriever-only examples will be added to the
dev handoff; the result of Member 6's retriever-only test. I have not changed the A6 setting: there is none,
and the controller stays strict.

## A15 in detail: the grounding screen

The explain prompt says "cite only titles, ratings, genres, tags, and answers shown above". The screen
checks that mechanically against exactly what the model saw (the profile text, the clarification
answers, and the catalog lines of the ten movies listed). Its statuses reuse the audit rubric's words
where one exists, so the results line up with the human review in
[phase2_grounding_audit.md](https://github.com/dan778912/movie-rec-agent/blob/member2-phase2/docs/phase2_grounding_audit.md).

| Status | Meaning | Examples |
|---|---|---|
| `unsupported` | A title, rating, genre, tag, decade or reference to a clarification that was never shown, or that contradicts the profile | a title not in the profile, answers or listed movies; `rated 5/5` where the profile says 4/5; a genre or tag shown nowhere; "you said ..." when nothing was asked; another recommendation presented as the user's history |
| `insufficient_evidence` | A claim about a field the catalog data does not have | "directed by ...", cast, plot, box office (unless the displayed tags use the word) |
| `needs_review` | Possible misattribution | a genre or tag shown for the user's history but not for this movie |
| `no_checkable_claim` | Nothing in the text can be checked | "A great pick you will love!" |
| `passed_screen` | Nothing detectable beyond the evidence. **Not** "supported" | Member 1's template explanations |

`grounding_policy` acts on `unsupported` only. The other statuses are recorded for the audit and never
change the text. Every result is stored in the state (`grounding`) and in telemetry, never in the
contract trace, which keeps only the displayed text. Under `repair` the trace holds the repaired
text, so the trace and what a user sees agree, and the model's own output stays in `decisions`.

**What this does not do**, deliberately: it cannot tell whether prose is true or sensible, whether a
simulated answer used only pre-cutoff history, or whether decisions were autonomous. Titles in
free-text answers are matched leniently (a trailing run of words plus the year), so a partial title can
pass; a test pins that limit. Words inside a cited title (the "Mystery" in "Mystery Men (1999)", or
quotation marks in a title) are names, not claims, so cited titles are left out of the genre and tag
scans; a title written without its "(YYYY)" is not recognised as a title. The positive control is that all ten of
Member 1's committed template explanations pass; the negative controls are the fabrications in the table above.

## A17 in detail: what the controller supplies for the run manifest

`src/agent/manifest.py` computes the manifest values that the controller's state can show and takes the
rest as explicit arguments. It is not the offline runner (A12): no I/O, no loop over users, no files.

| Manifest value | Supplied by | How |
|---|---|---|
| `policy.agent` object | the controller (`agent_policy`) | parser and explanation-policy version strings, the event caps from the config, `frozen_b3_order`, the trigger list. `timeout_ms` is the caller's. |
| `fallback_reason` | the controller | the exact trace text (`state.reason`) |
| `fallback_trigger` | the controller (`fallback_trigger`) | a stable code derived from that text; unknown text raises |
| `model_call_count` | the controller | model attempts in the state, including failed calls |
| `invalid_action_count` | the controller | outputs that were parsed and rejected; a failed model call is not one |
| `retrieval_call_count` | the controller | calls made, including ones that failed or added nothing |
| `loop_cap_hit` | the controller | a question, retrieval, pool-size or event limit stopped a "no" judgment |
| `timed_out`, `latency_ms`, `cost_usd` | the caller | only the caller can time or price a call |
| informative and noninformative answer counts | the caller | the controller cannot judge an answer; the two must add up to the clarification events |

**Proposed trigger codes (11):** `invalid_action`, `unexpected_action`, `unbound_ids`, `repeated_question`
(an unusable model output); `model_error` (the call failed, timeouts included); `retrieval_error`,
`retrieval_returned_no_new_candidates`; `clarification_budget_exhausted`, `retrieval_budget_exhausted`,
`pool_size_cap_reached`, `control_event_cap_reached` (a limit stopped a "no" judgment).

**Evidence (one-off, scripts not committed).** I ran 526 scripted episodes (190 fallbacks, 336 recommendations;
all 11 triggers occur) through the episode checks of Member 2's validator at `9032fd1`, and all were accepted.
The same run rejected five deliberate corruptions: a trigger missing from the frozen list, a fallback reason
that differs from the trace, answerability counts off by one, a retrieval count below the successful
retrievals, and a recommendation with no model call. Separately, my `policy.agent` block passed that
validator's full manifest check and failed when `max_control_events` was changed to 9, when `parser_version`
was removed, and when a trigger was listed twice. That shows the shapes agree, not that the definitions are
the right ones.

**Questions for Member 2.** (1) Do you want a coarse list like your fixture's `timeout`, `invalid_action`,
`loop_cap`, or these finer codes? Timeouts are currently `model_error`, because the controller sees only that
the call failed. (2) Should `invalid_action_count` exclude failed model calls, as proposed? (3) Is the
`loop_cap_hit` definition what you meant by the loop cap?

**Limit.** Counts come from the state. A state rebuilt from replayed clarifications (`decide`) does not know
about model calls made while earlier turns were served, so whole-episode counts need a state carried through
`resume`, or sums across calls.

## A11 in detail: the 5,120-token proposal

**Update 2026-11-23: the real tokenizer showed 5,120 is too short and my estimates below were too optimistic; see [the group updates](#group-updates-2026-11-23). The text below is kept as the record of what was known on 2026-11-20.**

Member 6 replied (2026-11-20, relayed in private chat) that P1's 1,024-token limit is not enough for the P2 ranking prompts and
proposed a **5,120-token maximum sequence length for both LoRA training and Service B inference**. Member 6 will confirm after
measuring the final training-data token lengths and running a GPU memory smoke test, does not want training or serving code to
truncate candidates silently, and will say so before the policy is frozen if 5,120 does not fit, so that chunking can be added.
Member 3 has been asked whether Service B can use the same limit; no answer yet. Nothing here is ratified.

My own check of whether 5,120 leaves room (scratch script, not committed; **no tokenizer is installed, so every number is an
estimate**):

* **Output is small.** The longest valid rank completion is 50 six-digit ids, 444 characters, so at most about 450 tokens even if
  every character were a token. Member 1's longest explanation sample is 1,512 characters, but that prompt is only about 950
  tokens, so the explain step is not the constraint.
* **The prompt is the constraint, and it depends on the tokenizer.** The earlier figure of 3,636 median and 4,022 maximum for
  100 candidates used a flat 3.9 characters per token. These prompts are full of movie ids, years and ratings, and Qwen-family
  tokenizers are believed to split numbers into single digits (an assumption, not checked here), so a flat ratio may understate.
  On all 300 validation users with 50 arbitrary movies added to each pool:

| Estimate for the rank prompt at 100 candidates | Median | 95th percentile | Max | Prompts leaving under 444 tokens of room (of 300) |
|---|---|---|---|---|
| flat 3.9 characters per token | 3,660 | 3,915 | 4,045 | 0 |
| digits one token each, other text 4.0 per token | 4,233 | 4,477 | 4,601 | 0 |
| digits one token each, other text 3.5 per token | 4,711 | 4,988 | 5,130 | 166 |

  So 5,120 fits under the first two estimates and does not under the third. **Superseded:** the real count is close to the third or worse.
  The margin is real but thin. The deciding number is the real tokenizer's count of the real rank prompts, which Member 6 is
  already planning to measure; this document should not be read as saying 5,120 is safe.
* **Serving never exceeds training.** The controller caps the pool at `max_pool_size=100`, while Member 1's samples have up to
  105 candidates, so a prompt Service B builds is never longer than the longest training prompt.
* **Length guard (superseded: not needed here).** I had planned, once the number was frozen, an
  optional `max_input_tokens` and a `count_tokens` callable passed to `decide`, so that an over-length prompt is a loud
  `model_error`-style failure (B3-order fallback under the default policy) rather than silent truncation. Member 3 would
  supply the callable, since the service owns the tokenizer. Chunking stays out unless Member 6 reports that 5,120 does not fit.
  Update: Member 3's model client already raises on an over-length prompt with truncation disabled, and `decide` records any exception from
  `generate` as a `model_error`, so nothing is added here.

## Group updates (2026-11-23)

Relayed from the group chat and read against the branches on origin (fetched 2026-11-23). Nothing here is ratified.

* **Real token counts replace my estimates (A11).** Member 1's v2 handoff ZIP (SHA-256 `18af124d...be32e2`, checked here against every
  file in its `SHA256SUMS.txt`) states, from the pinned Qwen tokenizer counting prompt + completion + `<|im_end|>`: the longest record is a
  `rank_candidates` sample of 6,458 tokens (dev 6,242), and 898 train and 75 dev records exceed 5,120, so Member 6's length check would stop
  the run. Member 1 proposes `max_length` 6,656 for training with no truncation, and 6,144 input / 1,024 output for serving.
  Member 3's provisional serving limits were 6,144 input / 2,048 output (changed to 1,024 output later the same day, see the update below).
* **How far off my estimates were.** Measured against those two facts on Member 1's training file, these prompts run about 2.9 to 3.1
  characters per token: the longest record is 18,995 characters for 6,458 tokens (2.94), and the 898th-longest is 15,771 characters
  for about 5,120 (3.08). I had assumed 3.9 (and 3.5 to 4.0 with digits split). Re-reading my rehearsal sizes at 2.9 to 3.1: the
  100-candidate rank prompt is about 4.6k to 4.8k tokens at the median and 5.1k to 5.3k at the maximum (not 3.7k and 4.0k); the
  50-candidate evaluate and rank prompts are about 2.6k to 2.7k and at most about 3.2k. These are still estimates from a character ratio, not a
  tokenizer run, and the ratio varies by record.
* **Do the proposed serving limits fit?** Training pools reach 105 candidates (the injected items), but this controller caps a pool at
  100. Scaling the longest training prompt (18,290 characters, 105 candidates) to 100 gives roughly 5.7k to 5.9k tokens, under 6,144 by a
  thin margin. Output is the other risk: the longest training explanation completion is 3,311 characters, roughly 0.9k to 1.1k tokens, so a
  1,024-token output limit could cut it off and the strict parser would reject the truncated JSON. The 2,048 in Member 3's example is safe,
  because generation stops at the end-of-sequence token and the limit is only a cap. Rank completions are at most 779 characters.
  **Corrected in the update below:** I overstated this. Across the whole training file almost nothing is that long, so 1,024 is probably enough.
* **Ranking data (A6, confirmed by Member 1).** 3,971 of 3,974 train and all 400 dev ranking examples add up to 3 liked and 2 disliked
  movies from the user's later training-period ratings (no validation or test data; the input does not mark them), so pools are 101 to 105
  long. Only 3 train examples are retriever-only. Consequence: dev loss cannot show how a checkpoint behaves on a plain pool, so the
  300-user end-to-end run (retriever-only pools starting from B3) is the real test. Member 6 has been asked to test on plain 100-movie
  pools; Member 1 offered to regenerate with more retriever-only examples. Explanations use only movie information and the visible profile.
* **Budget exhaustion (A1).** Member 1 prefers the midterm wording: when a budget runs out the model ranks the pool it has, labelled
  separately, and the B3 fallback is only for errors; the argument is that training teaches the model to stop at the budget, so it should
  be rare. That is this module's `rank_available_pool` setting, and it needs Member 2's evaluator to accept the label
  (`budget_exhausted_rank`, currently rejected). Member 3's handoff says the same thing about the contract. Member 2 has not answered in
  anything I have seen. The default stays `fallback_b3_order`. Member 1 also confirmed that 2 questions plus 1 retrieval is exactly 8
  control events.
* **An offline producer exists (A12).** `member-3-service-b-retrieval` (tip `f66d683`, 2026-11-20) has `src/app/service_b/offline.py`:
  `prepare` builds a freeze bundle, `run` loops saved users from the original ordered B3 top 50 with the pre-cutoff simulator and this
  module, and the output goes through Member 2's validator in Member 3's tests (208 pass). Nothing official has run: no P2 weights, no
  original B3 files and no GPU on that machine. Its copy of `src/agent/` and `tests/test_agent_*.py` is byte-identical to this branch's.
* **Service B integration (A16).** `OnlineRetriever.initial_pool` / `search` match this module's `Retriever`; the model client is
  `generate(prompt) -> str` on raw `p2-prompt-v1` text with no chat template, greedy decoding, a subprocess with a call timeout, and a
  `ValueError` for a prompt over the token budget. `/decide` keeps Service A's `ask` / `recommend` shape, `{"action": "error"}` becomes
  HTTP 503, and `/v1/decide` + `/v1/resume` carry a signed continuation built on this module's resume state. Its handoff asks Members 4 and 6
  to confirm the 6,144 / 2,048 limits against P2 training and the longest 100-candidate prompt (the point above is my part of that answer).
* **Prompt text and grammar unchanged.** Member 1's v2 changes `agent_text.py` only by extracting a `clarification_lines` helper, and
  adds `p2-score-prompt-v1` (the P1 template) for a per-movie scoring sample set. Rendering of the six tasks is byte-for-byte as before,
  `p2_actions.py` is untouched, and the ZIP README calls the scoring samples an optional backup ("the team ranks listwise"), so this
  controller's `rank_candidates` step is unaffected.
* **`main` has moved.** `main` is at `737f83d` (Member 5's pull requests 3 and 4, merged 2026-11-21). This branch and Member 1's still
  sit on the older `main`. The PR base question is unchanged and the PR stays on hold.

## Later on 2026-11-23: Member 3's reply, Member 6's generator

Member 3's reply to my confirmation request (relayed from the group chat), read against the branches fetched afterwards
(`member-3-service-b-retrieval` at `d21180f`, `member-6-p2-training` at `5fa403f`). Nothing here is ratified.

* **Interface (A16).** Member 3 says `decide()` fits Service B and is integrated, and that Service B uses both `decide()` and `resume()`.
  `src/agent/` on `d21180f` is still byte-identical to this branch's.
* **Runner ownership (A12).** Member 3 will own the 300-user inference/export runner using this controller. Its handoff says Member 2
  keeps the protocol, authoritative scoring and comparisons. Not written or run here. The original ordered B3 file for the validation
  users is now staged and validated on Member 3's side, and Member 3 reproduced all 22,802 train and 2,178 dev action prompts
  byte-for-byte with the current renderer, so the prompt text this controller builds matches what the model was trained on.
* **Serving limits.** Member 3's example config is now 6,144 input / 1,024 output tokens (it was 2,048), following Member 1's recommendation,
  and Member 6's confirmation was still pending (confirmed on 2026-11-24, see the tokenizer audit below). Member 6's `P2ActionGenerator`
  defaults to the same two numbers.
* **Training length.** Member 6's branch raised `max_length` from 5,120 to 6,656 (Member 1's proposal). That settles the 5,120 question above.
* **Member 6's generator.** `src/reranking/p2_generator.py` has `generate(prompt) -> str`, the shape this module's `ModelClient` expects: raw
  prompt text with no chat template, greedy decoding, no input truncation (an over-length prompt raises, which `decide` records as
  `model_error`), and it stops as soon as the output begins with one complete JSON object. `run_p2_generation` writes raw outputs and a strict
  parse result per record (20 per action gives 120). No checkpoint exists yet, so no outputs have been seen. One consequence for A9: because
  generation stops at the first complete object, text after it can never appear, so a measured invalid-output rate will not show that
  failure mode. The strict parser here still rejects it, which only matters for a different model client.
* **Is a 1,024-token output cap enough?** Completion lengths in Member 1's v2 training file (characters; dev is shorter):

| Task | Examples | Median | 99th percentile | Longest |
|---|---|---|---|---|
| `explain_recommendations` | 3,974 | 1,575 | 2,427 | 3,311 |
| `rank_candidates` | 3,974 | 379 | 734 | 779 (105 ids) |
| `retrieve_candidates` | 752 | 282 | 371 | 413 |
| the three short actions (assess, evaluate, ask) | 14,102 | 52 to 97 | 53 to 132 | 132 |

  Rank: even at one token per character the longest is 779 tokens, so it fits whatever the tokenizer does. Explanations are English text
  (about 280 characters each, ten per completion), so the ratio is probably higher than the 2.9 to 3.1 I measured on the id-heavy prompts.
  The longest, 3,311 characters, is about 950 tokens at 3.5 characters per token and about 1,070 to 1,140 at 2.9 to 3.1. At the pessimistic
  ratio 1 of 3,974 training examples (3.1) or 2 (2.9) would not fit, and none of the 400 dev examples. So 1,024 is probably enough and
  my earlier advice to ask for 2,048 was too strong. It is an estimate: Member 6's tokenizer settles it in one line (longest completion in
  tokens, per task).
  If an explanation is cut off, the JSON is invalid, and under A4 the episode ends `failed` (not a B3 fallback), so that user would have no
  prediction. That would affect at most a user or two in 300, but a `failed` episode would show in the manifest. A cap of 1,536 would remove
  the question at no cost other than worst-case latency of a runaway output; that choice belongs to Members 3 and 6.
  **Settled on 2026-11-24:** Member 6's tokenizer audit found a longest training completion of 905 tokens, so 1,024 covers it; see below.

## Member 3's pre-run questions (2026-11-24)

Member 3 asked the group (Member 2 and me) to confirm seven things before the 300-user run. Member 2's own handoff
(`phase2_checkpoint_selection_handoff.md` on `member2-phase2`) lists the same items, says no numeric threshold is ratified, and asks Members 1, 2,
3, 4 and 6 to review them before final-test inference. The positions below are proposals, not decisions.

| Question | What this module does today | Proposed position | Decides |
|---|---|---|---|
| Budgets (2 questions, 1 retrieval, 100 candidates, 8 control events) | These are the defaults. Eight is exactly the worst case (3 assessments + 2 questions + 2 pool evaluations + 1 retrieval). The ranking keeps 50. | Confirm. | Member 2 ratifies |
| Budget exhaustion | `fallback_b3_order`. `rank_available_pool` needs the evaluator to accept `budget_exhausted_rank` (A1). | Keep `fallback_b3_order` unless Member 2 confirms the new label before the run. Whichever is chosen, fix it before reading results. | Member 2 (evaluator), team (report wording) |
| Invalid outputs, zero retries | 0 extra attempts (greedy decoding repeats the same output). B3-order fallback for assess, ask, evaluate, retrieve and rank. **No fallback for the explanation step: the episode ends `failed`** (A4). | Keep 0 retries. The explanation step needs a rule (consequence 1 below). | Member 2 |
| Grounding | `flag`: keep the text, record the problems. | `flag` for the official run: the human audit then sees what the model really wrote. `repair` replaces text the audit should judge. `reject` turns each flagged explanation into a `failed` episode. | Member 2 (audit) |
| Timeouts | None here; the module has no clock. Member 3's client: 20 s per call, 25 s per request. | Measure on the GPU first, then freeze (consequence 2 below). Member 2's protocol assigns timeouts and a terminal response on failure to Member 4; the terminal response is `{"action": "error", ...}`. | Members 3 and 4, with Member 6's GPU timings |
| Checkpoint selection | n/a | No objection from the agent side. Dev loss cannot show plain-pool behaviour (A6), which supports deciding on the 300-user run; the 500 test users stay untouched. A run with a `failed` episode is not structurally valid, so it cannot be selected. | Members 1, 2, 6 |
| Numeric thresholds | n/a | Report latency and invalid-action rates by action type without pass/fail for the validation run: no measurement exists yet. Set any numeric gate after the first measured run, on dev data, and freeze it before the test run. | Member 2, team |

**Consequence 1: one `failed` episode makes the whole run incomplete.** On `d21180f`, `offline.py` raises `EpisodeFailed` when the response is
`{"action": "error"}`, writes `failures.jsonl`, sets `status: incomplete` and publishes no manifest; Member 2's protocol says never to drop a user.
An explanation that is invalid (including cut off at the output cap), an explanation-step timeout, or a flagged explanation under `reject` each
produce `failed` (after Member 6's audit below, a cut-off at 1,024 is unlikely; invalid JSON from the model and a timeout remain possible, at unknown
rates). This corrects the earlier note above that a cut-off explanation "would show in the manifest": it blocks the official run. A rerun
with greedy decoding repeats the same output, so the options are (a) leave it strict and treat any failure as a reason to change the setting and rerun,
or (b) for the explanation step only, fall back to a deterministic explanation built from the movie's displayed fields, labelled and counted in
the trace. (b) is now built here and off by default ([details](#template-explanation-fallback-built-2026-11-24-off-by-default)); Member 2 still has
to confirm that the audit and the manifest handling accept it.

**Consequence 2: the 25 s limit is cumulative per episode offline.** As I read `run_episode`, the model deadline is `request_timeout_seconds` minus the
time already spent in earlier calls of the same episode, so the offline run gives a whole episode (up to ten model calls) 25 s, while online the
same number applies per request. Nobody has GPU timings. Rough arithmetic only, at an assumed 30 to 60 generated tokens per second: a median rank
completion is about 380 tokens and a median explanation about 500, which is about 14 to 30 s for those two calls alone. A timeout on a non-explanation step
becomes a B3 fallback (muddying what is measured); on the explanation step it becomes `failed`. Proposal: run a smoke on the real checkpoint, set the
call and episode deadlines from the measured worst case with headroom for the offline run, and keep the 25 s figure for the online path under Service A's
30 s.

## Member 6's tokenizer audit (2026-11-24)

Relayed from the group chat; the numbers are Member 6's, from the pinned Qwen tokenizer on Member 1's complete v2 handoff. No new commit on
`member-6-p2-training` carries them (still `5fa403f`). Nothing here is ratified.

| Measure | Member 6 (real tokenizer) | What I had estimated |
|---|---|---|
| Longest training prompt | 5,735 tokens | 5.7k to 5.9k, scaled to 100 candidates from the 105-candidate prompt (so about 5% high) |
| Longest training completion | 905 tokens | about 950 at 3.5 characters per token, 1,070 to 1,140 at 2.9 to 3.1 |
| Longest training sequence | 6,458 tokens | 6,458 (Member 1's figure) |
| Longest dev prompt / completion | 5,577 / 773 tokens | none |
| Records over 6,656 | 0 | none |

* **Verdict on my numbers.** The 905-token completion can only be an explanation (the longest rank completion is 779 characters), so
  3,311 characters took about 905 tokens: roughly 3.7 characters per token. That matches my optimistic case, not the 2.9 to 3.1 I measured on
  prompts, so my worry about a cut-off at 1,024 was unfounded. The headroom is 119 tokens (13%) over the worst training completion. The longest
  prompt is about 3.2 characters per token if it is the 18,290-character one, so my prompt estimates were close and slightly high.
* **Serving limits.** Member 6 recommends 6,144 in / 1,024 out, greedy decoding, no truncation, no chat template, exactly one JSON action using
  `p2-prompt-v1`: what Member 3's config and Member 6's generator already use. The 6,144 input covers the measured maximum prompt with 409 tokens to
  spare at 105 candidates, and this controller caps a pool at 100. Validation users' prompts have not been tokenized, so the real guard is the
  model client rejecting an over-length prompt (recorded as `model_error`, a B3 fallback at the rank or evaluate step).
* **What it means here.** Nothing to change in this module for A11. A cut-off explanation stops being a likely cause of a `failed` episode; the
  explanation-failure question above still stands for model-written invalid JSON and for timeouts, at rates nobody can know until real outputs exist.
* **Still no model outputs.** The A40 smoke test trained on the longest sample and saved a 71 MB adapter (18,464,768 trainable parameters); it
  generated nothing. Member 6 will share the selected adapter's location, hashes and loading example after checkpoint selection, so the first real
  outputs through the strict parser will come from the shortlisted-checkpoint runs, not before.

## Template explanation fallback (built 2026-11-24, off by default)

`AgentConfig.explanation_failure_policy` has two values. `fail` (the default) is the behaviour described in A4 and consequence 1 above, unchanged.
`template` is the rule Member 2 then specified for the first real validation run ([their reply](#member-2s-reply-2026-11-24-member2-phase2-at-bab49dc)):
when the explain step has no usable model output (invalid or cut-off JSON, wrong movies, a model error such as a timeout, or every retry rejected
under `grounding_policy="reject"`), the controller keeps the model's ranking and writes the ten explanations itself with `repair_text`: "It is listed
under Drama and Comedy and is tagged ..." from that movie's own displayed genres and tags. The setting stays `fail` unless a run's config sets it.

* **What is recorded, so it is never quiet.** The failed model attempt stays in `decisions` and `failures`, with its error and the SHA-256 of the raw
  output (a timeout has none). A `fallback` decision for `explain_recommendations` (`fallback: "catalog_metadata_fallback"`, plus the `reason`) marks
  the substitution. Telemetry gains `explanation_source` (`"model"`, `"catalog_metadata_fallback"`, or null for a `failed` episode) and
  `explanation_fallback_reason`; both are derived from the decisions, so the stored state gains no field. The manifest's `explanation_policy_version`
  becomes `p2-grounding-screen-v1/<grounding policy>/catalog_metadata_fallback` when the setting is on and is unchanged when it is off.
* **What the trace looks like.** Member 2's rule for the first run: the `explain_recommendations` event carries `source`, `"catalog_metadata_fallback"` here
  and `"model"` on every event the model wrote, and for the fallback an `explanation_fallback_reason`: `model_error:explain_recommendations` or
  `invalid_action:explain_recommendations:<code>` (the same shape as a ranking `fallback_reason`). The termination label is unchanged (`recommend`, or
  `fallback` when the ranking itself was the B3 order). Member 2's manifest validator allows exactly the listed fields in an episode entry, so nothing is
  added there. Member 2's contract says the manifest and the human audit check the producer's provenance and counts, so the per-run count of
  fallback explanations is the number of users whose telemetry says `explanation_source: "catalog_metadata_fallback"`.
* **When it cannot apply.** `apply_model_error` and `apply_model_output` take the catalog (`decide` passes it). If it is missing or lacks a shown movie, the
  episode ends `failed` as before and `failures` gets a `template_unavailable` entry saying why.
* **Evidence.** 26 tests in `tests/test_agent_explanation_fallback.py` (219 in the suite) cover the default staying off, every failure kind, the record,
  Member 2's event fields and reason strings, the counting rule, the preserved evidence, flagged text left unmodified, retries first, grounding `reject`, the
  B3-fallback label, a missing catalog, and the whole path through `decide`. Breaking the model `source`, the fallback reason, the timeout reason or the
  model-call count each makes a test fail, as do disabling the template, the loader tolerance or the telemetry field. A one-off run (scratch script, not
  committed) put 300 real validation users with the real B3 pools through the controller, with the explain step timing out for 50 users, returning cut-off
  JSON for 50 and naming a movie that was not shown for 50, and 43 users forced onto the B3-order fallback: Member 2's validator at `bab49dc` returned
  `status: valid`, 300 of 300, with 150 catalog-metadata and 150 model-text explanation events and all 150 fallback events carrying a reason. 21 episodes
  had both labels at once (B3-order ranking and catalog text). The model there is a rule-based stand-in, so this shows structure only.
* **What it does not do.** It does not make the explanations model-written or grounded in the user's profile: they cite only genres and tags, so
  they carry little justification. The audit should report those rows separately; the `source` on the trace event is what lets Member 2's worksheet,
  which reads the trace text, tell them apart. Any ceiling on how many fallback explanations the official table tolerates is still Member 2's call;
  none has been set.
* **Effect on Member 3's runner.** Three changes arrive together on pull. `AgentConfig.to_dict()` has one more key, so a freeze bundle written before this
  change no longer matches the loaded configuration and `prepare` must be re-run. Every `explain_recommendations` trace event now carries `source`
  (`"model"` for the model's text, even under the default `fail`), because Member 2's rule asks for it on every event in the first run; their validator
  accepts the extra fields. Telemetry gains `explanation_source` and `explanation_fallback_reason`; its schema string is still the provisional
  `p2-agent-telemetry-v0`. `AgentConfig(**block)` loading keeps working (the field has a default), and a stored state or config without the field loads
  as `fail`.

## Member 2's reply (2026-11-24, `member2-phase2` at `bab49dc`)

Member 2 answered Member 3's seven questions and my fallback proposal in the group, and pushed three documentation and results commits
(`1859a90`, `8242f4d`, `bab49dc`). No evaluator or validator code changed since `9032fd1`; the contract
(`docs/phase2_interface_contract.md`), the protocol, the acceptance checklist and the checkpoint-selection handoff
(`docs/phase2_checkpoint_selection_handoff.md`, section "Member 2 evaluator policy for the first P2 validation run") did. Their headline for the group:
the untuned Qwen control scored NDCG@10 0.01977 against B3's 0.01458 on the 300 validation users, a paired difference of +0.00519 with a 95% interval
of [-0.00068, 0.01119], both runs 300 of 300 valid. The page labels the policy below as Member 2's confirmation for the first validation run and says the producer settings and the measured
timeout still need a shared freeze before inference. It is a decision for this run, not a frozen final-test policy.

| Member 3's question | Member 2's answer | What the module does |
|---|---|---|
| 1. Budgets | Two questions, one expansion, at most 100 candidates, eight control events, zero retries. | These are the defaults; nothing to change. |
| 2. Exhaustion | Exhausted budget, an unresolved decision, an invalid action before explanation, a retrieval error or an earlier model timeout all return the exact B3 order (`fallback`, `fallback_source: "frozen_b3_order"`, with a reason). Ranking the current pool instead would be a separately versioned contract change, not a different label for this run. | A1 is settled for this run: the default `fallback_b3_order` stays. `rank_available_pool` stays in the code but cannot be used for the run (the validator rejects `budget_exhausted_rank`). Member 1's preference for it is not adopted for now. |
| 3. Invalid outputs | Zero retries. If the ranking is valid but the explanation call fails, times out or is unusable, keep the ranking, write all ten explanations from the displayed catalog fields (no inferred user preference), mark the event `source: "catalog_metadata_fallback"` with `explanation_fallback_reason`, preserve the raw failed output or its SHA-256 and the parser error, count a rejected output in `invalid_action_count` and a timeout as a model call and a timeout only. | Built, with these exact fields (see the template section above). Still off unless the run's config sets `explanation_failure_policy="template"`. |
| 4. Grounding | Output the grounding screen flags is kept unmodified and flagged for the human audit, and must not be repaired or rejected silently. Report grounding failures separately from ranking quality. | `grounding_policy="flag"` is the default and does this. The first run must not use `repair` or `reject`. The screen's criteria (A15) are still mine to document and Member 2's audit to judge. |
| 5. Timeouts | The 25 s offline episode deadline is not approved. Measure real GPU calls and full episodes (including the two-question, one-expansion path), then record separate per-call and whole-episode limits with headroom before the 300-user export. | Nothing for the module: it has no clock. Members 3 and 4 do this once Member 6's checkpoint exists. One point to confirm with Member 2: the manifest's `policy.agent.timeout_ms` is a single field. They call the 25 s an "episode deadline", so my reading is that it holds the whole-episode limit and the per-call limit goes in the freeze bundle. |
| 6. Checkpoint selection | Confirmed: top three by 400-user dev loss, then highest macro NDCG@10 on the 300 validation users, an exact tie to the earlier step. | No module effect. |
| 7. Thresholds | No numeric pass or fail for validation. Report p50 and p95 latency, timeouts, the invalid-output rate, the fallback rate and approximate cost. The structural gate is 300 of 300 valid records. | `controller_counts` and `manifest_episode` supply the counts; latency and cost come from the runner. |

Also asked of Members 3 and 4: include the index version and evidence of the index's temporal boundary. The index version is already in every retrieval event and in telemetry
(`retrieval_log`, `initial_index_version`); the temporal boundary of the live index is Member 3's evidence to produce (Member 2's checklist item A3).

**What I changed to match.** Member 2's contract names two event fields, so the module now emits them and uses their label.

* Every `explain_recommendations` event carries `source`: `"model"` or `"catalog_metadata_fallback"`; the fallback also carries
  `explanation_fallback_reason`. I had called the fallback `template_fallback`; that name is gone from every trace, telemetry and manifest string.
* The reason strings reuse the ranking fallback's shape: `invalid_action:explain_recommendations:<code>` or `model_error:explain_recommendations`.
* Counting already matched their rule (`controller_counts`: the failed attempt is a model call; a rejected output is also an invalid action; a
  `model_error` is not). Tests now pin it.
* The setting is still named `template` and still defaults to `fail`. A run that wants Member 2's rule sets it; I did not flip the default.

**What stays open.** None of the following was answered:

* A17: the names of the fallback trigger codes. Member 2's fixtures use `timeout`, `invalid_action`, `loop_cap`; the module derives `model_error`, `invalid_action`,
  `unexpected_action`, `unbound_ids` and the limit reasons. The manifest validator accepts any codes the run's policy declares, so this is a naming choice, not a blocker.
* A15: whether Member 2's audit accepts the screen's categories as its sampling frame.
* The timeout values (Members 3 and 4, after GPU timings), and the whole-episode deadline's behaviour at the boundary: the module turns any exception from the
  model call into the step's fallback (B3 order at an earlier step, catalog text at the explanation step), so a deadline that the model client enforces
  reaches the right fallback; how Member 3's runner enforces the cumulative deadline is the code read in consequence 2 above, not yet run.
* The team's PR base, and Member 6's checkpoint, loader and first raw outputs.

## Raw-output checker (built 2026-11-27)

Member 3's team handoff (`member-3-service-b-retrieval` at `9bcdade`) lists one remaining Member 4 task: parser checks on raw P2
output once a checkpoint exists. `src/agent/raw_output_check.py` does that, so it is ready before Member 6's first outputs arrive.

```bash
python3 -m src.agent.raw_output_check --raw p2_raw_outputs.jsonl --samples p2_samples_dev.jsonl \
    --catalog data/processed/ml25m-global-v1/movie_documents.jsonl --output raw_check_report.json
```

* **Input.** The JSONL that Member 6's `src.reranking.run_p2_generation` writes (`sample_id`, `task`, `raw_output`, and when present
  `valid`, `latency_ms`, `prompt_tokens`), joined by `sample_id` to the P2 samples it was generated from. `--catalog` is optional and
  adds the grounding screen.
* **Verdict.** Each output gets exactly the controller's verdict: the same `parse_model_output`, with the pool or top ten and the earlier
  questions taken from the sample's state, and `reject_repeated_questions` from `AgentConfig`. Nothing is repaired.
* **Diagnostics, which never change the verdict.** For `invalid_action`: is it a usable action inside a markdown fence or surrounded by
  text (what relaxing A9 would recover), or JSON that was opened and never closed (a likely length cut-off). For `unbound_ids`: how many
  shown IDs are missing or extra, or whether only the order is wrong. For valid assess and evaluate outputs: the true/false split and
  agreement with the training target. With a catalog: the grounding screen's statuses for every valid explanation set (the population
  for Member 2's audit, A15).
* **Member 6's `valid` flag** checks the grammar and action name only, so it should disagree only on `unbound_ids` and
  `repeated_question`; the report counts disagreements.
* **Latency.** p50/p95/max of Member 6's per-call `latency_ms`. That is their generator on their hardware, not Service B's model
  process, so it is a first indication for the per-call timeout, not the measurement Member 2 asked for.
* **Output.** A JSON report (`p2-raw-output-check-v1`; inputs named by file name and SHA-256, no local paths; a 200-character preview
  of each rejected output) and a short table on the terminal.

**Rehearsal on Member 1's dev samples** (`p2_samples_dev.jsonl` from the v2 handoff, SHA-256 `e471065c…`; scratch only, no model):

* 120 records chosen the way `run_p2_generation` chooses them (the first 20 per action), half left as the training completion and half
  corrupted in known ways (fenced, prose around it, cut in half, wrong action, a dropped ranking ID, swapped explanations, a repeated
  question). The report reproduced every planted code and diagnostic.
* All 2,178 dev training completions: 2,157 valid. All 4,000 training explanations passed the grounding screen, so the screen raises
  no false alarm on the text the model was trained to imitate. **The other 21 are training targets that the controller rejects as
  `repeated_question`.**

**Finding for A8: the training data repeats questions.** Member 1's labelling may choose the same question intent twice (for example
two "a movie you liked" questions), and each question's wording is drawn from three templates
(`question_for(intent, rng.randrange(3))`), so about a third of such pairs are word for word the same. In `p2_samples_train.jsonl`
210 of the 1,112 second questions repeat the first (dev: 21 of 93, about 5% of the 400 dev episodes). Member 1's simulator answers the
repeat with a new fact, so in training a repeated question is an informative action, chosen because it scored best. At inference the
controller treats it as unusable and the user gets the B3 fallback.

Options, none taken yet: (a) keep the rule, so no user ever sees a repeated question and those episodes fall back; (b) set
`reject_repeated_questions: false` for the validation run, matching the training data, and declare it in the run's policy; (c) Member 1
varies the wording of a repeated intent, which means regenerating the samples and retraining. The default stays `true`. The checker
counts `repeated_question` per run, so the first real outputs will show whether the checkpoint learned it. I have not checked how
Member 3's runner passes earlier questions to the simulator.

## Member 6's checkpoints through the checker (2026-11-28)

Member 6's handoff `p2_member6_complete_handoff_v1.tar.gz` (SHA-256 `8738762a…0d149`, matches the group message; inner
`SHA256SUMS.txt` matches for every file extracted) contains, per shortlisted checkpoint (steps 750, 1000, 1250), 120 raw outputs on
Member 1's dev samples (20 per action; the samples file is `e471065c…`, the dev file in Member 1's v2 ZIP `18af124d…`) and 6 outputs on a
retriever-only 100-candidate example. Only the evidence archive was unpacked, into scratch; the adapters were not. The checker ran with
`--catalog` (`movie_documents.jsonl`) against those exact samples.

**Usable outputs under the controller's rules** (dev, 20 per action):

| Step | assess | ask | evaluate | retrieve | **rank** | explain | Member 6's strict count |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 750 | 20 | 19 | 20 | 20 | **0** | 20 | 116/120, ranking 16/20 |
| 1000 | 20 | 18 | 20 | 20 | **0** | 20 | 101/120, ranking 1/20 |
| 1250 | 20 | 20 | 20 | 20 | **3** | 20 | 106/120, ranking 6/20 |

My grammar check agrees with Member 6's flag on all 360 outputs; the difference is the pool check, which Member 6's check does not do.
On the 100-candidate example every checkpoint's ranking is unusable: step 750's (which Member 6 counted as valid) lists 97 movies, leaves
out 4 shown ones and adds 1 that was not shown; steps 1000 and 1250 repeat IDs until the 1,024-token limit.

**What the rankings get wrong** (dev): step 750 usually skips movies and closes the list early (1 to 18 of 53 to 105 missing; 16 of its
19 parseable rankings, none invents a movie; corrected 2026-11-30: the skipped movies come from anywhere in the shown list, not only its end);
step 1250 usually lists one movie twice (7) and otherwise misses one to five; step 1000 runs to the token limit (18). Fences or text around the
JSON never occur, so A9 does not matter for these checkpoints. **In 33 of the 34 parseable rankings the top 10 are shown, distinct movies**:
the model's order is usable where the evaluation looks, and the strict rule discards it because of mistakes further down.

**Consequence.** With zero retries and the B3 fallback (Member 2's first-run policy), the ranking step returns the B3 order for nearly every
user at every checkpoint. The 300-user run would then compare three checkpoints whose rankings are almost all B3, and NDCG@10 could not
separate them. This is A18, and it should be settled before that run. Options, none built:

* (a) keep the strict rule and report that the ranking step falls back for nearly everyone;
* (b) a labelled ranking completion, like the explanation fallback: keep the model's order, drop repeats and movies not shown, then append
  the shown movies it left out in B3 order; record the raw output, the counts dropped and appended, and a label, and count it separately from
  the B3 fallback. It would make 19/20 (step 750), 2/20 (1000) and 13/20 (1250) dev rankings usable, and step 750's 100-candidate ranking;
* (c) retrain or constrain decoding (Member 6), which takes time the schedule may not have.

Option (b) changes Member 2's first-run policy and needs their acceptance and a version label; it is my proposal, not built.

**Other results.**

* **Repeated questions (A8):** 1 (step 750), 2 (1000) and 0 (1250) of 20 questions repeat the earlier one word for word, as the training data
  predicted; each sends that user to the B3 fallback.
* **Decisions:** steps 750 and 1000 answered `pool_sufficient: true` 20 of 20 times (the training targets say false 4 times), so on these
  samples they never ask for wider retrieval; step 1250 asked 6 times.
* **Grounding (flag only, nothing changed):** step 750 has 6 unsupported explanations in 3 of 20 sets (tags shown nowhere); steps
  1000 and 1250 have none. `needs_review` (a genre or tag shown for the user's history but not for that movie) is 9 to 18 per 200.
* **Latency (Member 6's generator on an A40, per call):** ranking p50/p95/max 12.8/26.9/41.2 s (750), 35.1/35.5/35.8 s (1000),
  12.6/37.0/37.1 s (1250); explanation 22.1/26.2/27.4, 16.8/20.0/20.7, 17.9/21.3/21.5 s; every other action under 5 s. Ranking plus
  explanation alone is about 30 to 60 s, so Member 3's development values (20 s per call, 25 s per episode) would time out most episodes.
  These are not Service B's numbers; Member 3 still measures on their own GPU before anyone freezes deadlines.

## Member 2's update (2026-11-30, `member2-phase2` at `f4576a3`)

Member 2 pushed the protocol, contract, evaluator, acceptance plans and the 300-user B3/P1/untuned-Qwen comparison, and asked everyone to
review and freeze the protocol, simulator, action and fallback rules, measured timeouts and acceptance criteria before the final test.

**Answered (in `docs/phase2_run_manifest.md` and `docs/phase2_grounding_audit.md`):**

* **A17 settled.** The first validation run declares exactly the controller's 11 `fallback_triggers` codes. A new producer reason needs a
  new declared code and policy digest. `fallback_trigger` is null for a normal recommendation, including one whose explanation was replaced
  by catalog text. Their counting rules match `manifest.py`: a rejected model text is an invalid action (also when catalog text replaced
  it), a model-call failure or timeout is a model call only, `timed_out` is set when any call or the episode deadline expired, and
  `loop_cap_hit` when a limit stopped an unresolved decision.
* **A15 settled.** The screen's five statuses are accepted as triage annotations, not human judgments. The human audit keeps its fixed
  30-user sample (seed `20261002`) and reviews `passed_screen` rows too. Screen results live in telemetry and are joined to the worksheet by
  user and movie ID with the telemetry file's hash; a missing screen record is unknown, not a pass.
* **`policy.agent.timeout_ms` is the whole offline episode deadline** (excluding simulator wait), as I read it. The per-call deadline goes in
  the service configuration, whose SHA-256 is in the freeze bundle. The 20 s and 25 s development values are not approved.

**Asked of Member 4:** real trace examples covering clarification, wider retrieval, ranking, explanations and fallbacks, plus the
grounding-check evidence. The acceptance checklist names Member 4 on C1 (trace shows the model's own `assess_sufficiency` and
`evaluate_candidates` decisions apart from guards and fallbacks; a clarification, a direct recommendation, and `pool_sufficient: false` →
retrieval → ranking over the larger pool), C2 (caps and safe failures, every fallback with its reason) and C4 (grounding checks with the
human audit).

**What can be real today, and what cannot.** Member 6's outputs cover 14 complete dev episodes per checkpoint (direct, one or two questions,
and question plus wider retrieval). They can be replayed through the controller up to the ranking step with real model decisions, but not
through the explanation step: the explanation outputs were generated for the training answer's top ten, and the controller would ask about a
different top ten. Complete real episodes exist only from Member 3's RTX 3060 smoke runs, which are not committed (the branch ignores
`outputs/`). So complete real trace examples need those files, or the official runs, or running the model myself.

**Not yet answered by Member 2:** A18 (ranking completion), the timeout rule, and the repeated-question rule (A8). The current message to
the group puts all three forward for the freeze.

**Interim evidence, built 2026-11-30** ([docs/results/member4_agent_evidence_v1](results/member4_agent_evidence_v1/README.md),
`src/agent/evidence.py`). C4: the grounding screen on all 600 explanations the three checkpoints wrote: step 750 has 6 `unsupported`
(invented or misquoted tags) in 3 of 20 sets, steps 1000 and 1250 none; `needs_review` 18, 9 and 14; Member 1's 4,000 training
explanations all pass. C1/C2: 42 replays of fully generated dev episodes through the controller with the real outputs. They show the
model's own assess and evaluate decisions, two accepted rankings (step 1250), and twelve real rankings rejected with the B3 fallback and
its reason. No replay reaches a clarification or a search, because the model's decision differs from the training episode first (7, 9
and 7 of 14 episodes), and none reaches the explanation step. Complete live traces still need Service B runs.

## Ranking root cause (2026-11-30)

All 63 rank outputs (21 per checkpoint: 20 dev and 1 retriever-only), each compared with the pool its prompt showed and with Member 1's
training answer. Scratch analysis, no model run.

**One underlying failure: the model does not keep track of which movies it has already written, so it does not know when the list is
complete.** It shows up differently per checkpoint:

| Step | Ends too early, having skipped movies | Repeats or adds a movie | Writes every movie, then never stops | Collapses into a short loop early | Exact |
|---:|---:|---:|---:|---:|---:|
| 750 | 17 | 3 | 0 | 1 | 0 |
| 1000 | 1 | 1 | 16 | 3 | 0 |
| 1250 | 3 | 8 | 1 | 6 | 3 |

(Step 750's three repeats also miss 1 to 8 movies; steps 1000 and 1250's lists with a repeat or an added movie are otherwise complete.
"Never stops" means at most one shown movie is missing when the model runs on past the end and is cut off at 1,024 tokens: 13 of step
1000's 19 cut-offs contain every shown movie.)

What the analysis rules out or confirms:

* **Not look-alike IDs.** In the lists with a repeat, no repeated ID differs by one digit from (or is a reshuffle of) a missing one, so
  digit-by-digit confusion is not the cause.
* **Not only long lists.** 55-movie lists fail about as often as 105-movie ones; all three exact rankings are 53- or 54-movie lists.
* **Not the training answers.** All 400 dev and 3,974 train answers are exact permutations of their pools.
* **Where the error happens.** For step 1000 the first wrong ID is usually just past the last movie: the model fails to close the list.
  Step 1250 mixes that with single repeats and early loops. Step 750 closes the list after 37 to 54 movies when 53 to 55 were shown, and
  the skipped ones come from anywhere in it. Early loops (10 in all) start 4 to 25 IDs in and repeat a short cycle.
* **The training answers are close to the prompt's order.** Member 1's answers keep a median 91% of the movies in the order the prompt lists
  them (Kendall tau median 0.83 on dev); about a quarter are that order with 1 to 18 movies moved to the top. Their top 10 shares 6.3 of 10
  with the prompt's first 10, and the model's top 10 shares about the same (5.5 to 6.3). So the model has learned "copy the shown list,
  moving a few movies up": a long copying job of 50 to 105 IDs (about 300 to 700 tokens, since each ID is split into digits), where losing
  count is the typical small-model failure.

**Root fixes, from least to most change** (the controller's strict check stays as the safety net in every case):

1. **Constrained generation** (Members 6 and 3): at each step only allow an ID that was shown and not yet written, and only allow the list
   to close when every shown ID is written. Every ranking becomes an exact permutation by construction; no retraining. It fixes the
   counting failure, not the model's taste.
2. **Ask for less** (Members 1 and 6, retraining): since the answers are mostly the shown order with a few movies moved up, ask the model
   for its top 10 or 20 only, or for short candidate numbers instead of long IDs; the rest is filled in shown order. Shorter output means
   less counting and much faster calls. The prompt, training data and this parser change together.
3. **Score instead of list** (Members 1, 6 and 4): score each movie and sort in code, using Member 1's existing scoring samples; a sorted
   list cannot miss or repeat a movie. The rank step of the controller changes.
4. **Select checkpoints by usable rankings as well as dev loss**: dev loss improved from step 750 to 1250 while usable rankings did not.

The ranking completion (A18) remains the no-retraining repair for the runs already planned; option 1 is the root fix that needs no retraining.

## Member 3's GPU smoke (2026-11-28, `member-3-service-b-retrieval` at `7e684a3`)

Member 3 ran all three adapters through Service B on an RTX 3060 laptop GPU (6 GB) and posted the timings to the group; the branch
handoff records the details. `src/agent/` there is still identical to `211a274`.

* **The same ranking failure, seen independently.** Step 750's 100-candidate ranking failed the pool check; steps 1000 and 1250 hit the
  1,024-token cap. Each took the B3-order fallback, as the controller is meant to. All explanations were valid there.
* **Timings on the 3060.** Ranking about 135 to 231 s, explanations 112 to 137 s, one complete offline episode about 188 s, adapter
  start-up about 23 s. The 20 s call limit interrupted a real call. Member 3 estimates about 47 hours for the three 300-user runs on
  that GPU and asked for someone with a faster GPU to run them. Member 6's A40 numbers above are about five to ten times faster per call.
* **Service B now stops generation at the first complete JSON object**, matching Member 6's generator. The stop does not repair or accept
  anything; the raw text still goes to the strict parser.

**Timeouts (assigned to Member 4 by the protocol).** Real numbers now exist, and they depend almost entirely on the GPU, so a single
number cannot be frozen before the run machine is known. My proposed rule, for Member 2 to accept:

* per-call limit = 1.5 × the slowest call measured on the run GPU (in practice the ranking call);
* whole-episode limit = 1.5 × the slowest measured episode on the longest path (2 questions and 1 retrieval);
* both measured on the run GPU before the 300-user runs and recorded in the run config, so the manifest states them.

For illustration only: on Member 6's A40 the slowest call seen is about 41 s (a 60 s call limit); on the 3060 about 231 s (about 350 s).
A limit below the ranking time would make every episode a fallback, which wastes the run just as A18 does.

**Order of work this implies.** Settle A18 (ranking completion or not) and the timeouts before anyone starts the three 300-user runs:
as things stand, each run would spend hours generating rankings that the controller then discards for nearly every user.

## Member 3's provisional 300-user runs (2026-12-07)

Member 3 ran all three checkpoints on the 300 validation users (branch `member-3-service-b-retrieval` at `1dc5a5e`) and shared
`member3-p2-provisional-validation-handoff-v1.zip` (SHA-256 `e9a24603615ceaf1b9869e29f2443c16231be76b07f8999cc57a4bb0b2c6d3ce`; all 943
inner checksums verified). The runs are provisional, not official. Settings: RTX 3060 laptop GPU, 300 s per call, 700 s per episode,
1,024 output tokens, greedy, one user at a time, 50-movie B3 pools (100 after a search). The frozen `src/agent/` files match `211a274`
byte for byte. Member 3 asked Member 4 for an action and parser review; it was done with the new `python -m src.agent.run_review`
([results and trace examples](results/member4_run_review_v1/README.md)).

**What holds.** The parser, run again on every model output with the context the controller had, gives the recorded verdict and reason
code for all 4,753 outputs; 8 calls had no output (4 ranking timeouts, each followed by an explanation call that found the model worker
unavailable). All 842 fallback episodes recommend exactly the B3 order and all 58 accepted rankings are the final list. No user failed.

**Ranking outcomes** (one per episode that reached the ranking step):

| Step | Accepted | Complete, then kept going (A19) | Near miss (A18) | Cut off before complete | Other |
|---:|---:|---:|---:|---:|---:|
| 750 | 8 | 2 | 171 | 14 | 1 unparseable |
| 1000 | 0 | 152 | 1 | 147 | 0 |
| 1250 | 50 | 140 | 45 | 57 | 3 unparseable, 4 timeouts |

What-if model rankings out of 300 (counts from the recorded outputs, not results): now 8 / 0 / 50; with the stop rule (A19) 10 / 152 /
190; with the stop rule and ranking completion (A18) 181 / 153 / 235. The first count posted to the group (8 / 150 / 156 with the stop
rule) looked only at cut-off outputs; the tool also counts lists the model closed after writing extra IDs past a complete list.

**Other findings.**

* **Repeated questions (A8) matter only at step 750**, which has one question text: 104 users went to the B3 order before ranking.
* **No clarification or search led to a model ranking.** At step 1250, 33 users had questions and 32 searched; every one of those
  episodes ended in the B3 order (the 100-movie rankings looped or timed out). At step 1000, 215 users asked two questions; all rankings
  failed. So these runs cannot show whether clarification or wider retrieval helps.
* **Accepted rankings change the top ten a little.** At step 1250 they share a median 8 of 10 movies with the B3 top ten.
* **Grounding screen (model-written explanations only):** unsupported 148 of 2,920 (step 750), 64 of 2,960 (1000), 64 of 2,860
  (1250); the 1,132 non-passing rows are in `flagged_explanations.csv` for the audit. Statuses are triage annotations (A15).
* **Timeouts (A2), measured on the 3060.** Slowest finished call 286 s (a step-1250 ranking); 4 rankings hit the 300 s limit; slowest
  episode about 504 s of model time against the 700 s limit. Under the proposed 1.5× rule that is about 430 s per call and 760 s per
  episode on this GPU. The stop rule would also shorten ranking calls: a complete 50-movie list is about 330 tokens, against 1,024 when the
  model runs on (step 750's rankings, which close on their own, take a median 79 s; steps 1000 and 1250 about 205 to 222 s).
* **Model worker restart.** After a ranking timeout the worker was restarting, so the next call (the explanations) failed at once and the
  user got catalog-metadata explanations. On 2026-12-08 Member 3 agreed that Service B will wait until the restarted worker is ready
  before the explanation call, within the remaining episode deadline. That is Service B code; nothing changes in `src/agent/`. It is not a
  retry: the explanation request never reached a model the first time.

**Waiting on Member 2:** whether the stop rule (A19) and ranking completion (A18) are adopted, labelled and counted separately, before
checkpoint selection, or the runs are scored as they are.

## Ranking repair (built 2026-12-08, off by default)

Built without waiting for Member 2's answer, because building changes nothing: the default is `off`, and a run gets the old behaviour
unless its config says otherwise. Member 2 decides whether a run may switch it on.

* **Setting.** `AgentConfig.ranking_repair`: `off` (default), `stop_rule` (A19) or `stop_rule_and_completion` (A19 then A18). A config
  stored before the field existed loads as `off`. The code is `src/agent/ranking_repair.py`, used by both the controller and the run
  review, so the what-if counts and a live run cannot disagree.
* **Stop rule.** If the output starts as a ranking action and its first `len(pool)` IDs (each followed by a comma or the closing bracket,
  so a number cut off mid-way is not read) are exactly the shown pool, those IDs are the ranking. Nothing the model chose changes.
* **Completion.** For one well-formed ranking object (exactly `action` and `movie_ids`, integers only): the model's order without repeats
  or unshown movies, then the missing movies in the order the prompt showed. Only when the model's own list gives at least the ten
  explained movies, so the explained top ten is never B3 relabelled. The stop rule is tried first.
* **Recorded honestly.** The decision keeps `valid: false` and the strict error, adds `repair` and the repaired list; a failure entry
  says it was repaired; the rank event carries `ranking_repair`; telemetry has `ranking_repair`. `invalid_action_count` still counts the
  output; `controller_counts` adds `repaired_ranking_count` (not a manifest field). `parser_version` becomes
  `p2-agent-parser-v1/<setting>` when it is on. Member 2's trace validator ignores the extra event field (it checks the ranking's IDs and
  order); that was checked by reading `src/evaluation/validate.py` on `member2-phase2`, not by running it.
* **No retry.** The repair is applied at once; with greedy decoding a retry would write the same list.
* **Tested.** `tests/test_agent_ranking_repair.py` (13 tests) plus a run-review test that the what-if rankings equal what the controller
  produces with the setting on, for every scripted user. Eleven deliberate breakages of the repair code were all caught.
* **What-if files.** `python -m src.agent.run_review ... --what-if-dir DIR` writes the prediction file each setting would have produced
  for Member 3's runs ([checksums](results/member4_run_review_v1/README.md#what-if-ranking-files-not-in-git)), so Member 2 can score them
  beside the as-run files before deciding. Explanations are not regenerated for them; a real run with the setting on would explain the
  repaired top ten.
* **To use it in a run** (only after Member 2 agrees): Member 3 sets `ranking_repair` in the run's agent config and re-runs `prepare`, as
  with `explanation_failure_policy`.

## Real-data rehearsal (stand-in model)

On 2026-11-19, after Member 6 shared the original ordered B3 validation pool (`validation_candidates_300.jsonl`,
SHA-256 `c388c0fd10bb895c1e0710ec10fa96a7d87785939f2498a5bf23533d18d000a9`, the hash in Member 2's checkpoint-selection
handoff), I ran the controller on all 300 validation users with a rule-based **stand-in** model: the real B3 pools, the real
profiles and watched histories from `data/processed/ml25m-global-v1`, and catalog documents built from
`movie_documents.jsonl` with Member 1's `display_tags`. The stand-in judged every pool sufficient, asked one question for
a third of the users, widened the pool for a fifth (with arbitrary catalog movies, not a real index), ranked the pool in its
own order, and wrote an explanation from each movie's displayed fields. It says nothing about any model's quality.
The scripts are scratch and are not committed; this is not the offline runner (A12).

* **Structure.** All 300 pools started cleanly (none contains a watched movie, none repeats a movie) and every pool movie has a
  catalog document. All 300 episodes finished as `recommend`. Member 2's validate-only command
  (`python -m src.evaluation.validate`, branch `member2-phase2` at `9032fd1`) reported `status: valid`, 0 errors, 300 of 300
  users, with that exact B3 file as the candidate pool.
* **Catalog adapter.** The controller's catalog documents need `tags`, not the `genome_tags` and `user_tags` stored in
  `movie_documents.jsonl`. They must be joined with `display_tags` (three genome tags then two user tags), or the prompt
  will not match the training text. Whoever builds the service's catalog (Member 3) needs this (A16).
* **Prompt sizes (A11).** Measured on the first 60 users, in characters, with tokens estimated at 3.9 characters per
  token (the ratio implied by Member 1's "about 18k characters, about 4.6k tokens"; no tokenizer was run):

| Prompt | Median chars | Max chars | About tokens (median / max) |
|---|---|---|---|
| assess (no candidates) | 1,951 | 2,211 | 500 / 566 |
| evaluate, 50 candidates | 7,980 | 9,349 | 2,046 / 2,397 |
| rank, 50 candidates | 7,972 | 9,341 | 2,044 / 2,395 |
| rank, 100 candidates (simulated) | 14,183 | 15,687 | 3,636 / 4,022 |
| explain, top 10 | 3,285 | 3,688 | 842 / 945 |

  The 100-candidate row adds 50 arbitrary unwatched catalog movies to the B3 pool, so a real widened pool will differ a little.
  Even before any widening, the evaluate and rank prompts are about twice P1's 1,024-token limit. The flat 3.9 ratio is optimistic for
  digit-heavy text; see [A11 in detail](#a11-in-detail-the-5120-token-proposal) for a stricter estimate.

## Review fixes (2026-11-19)

A review pass of the branch found four correctness problems, all confirmed by running the code and fixed
with tests:

* **Genre words inside titles** were scanned as genre claims, so a correct explanation of "Mystery Men
  (1999)" came out `unsupported` (see A15). Cited titles are now excluded from the genre and tag scans.
* **Replayed turns past the event cap.** Six replayed clarifications used to start a normal episode with
  14 control events against a cap of 8. If the replayed turns leave no room for one assessment and one pool
  evaluation, `start_episode` now treats the episode as budget-exhausted before any model call: under the
  default policy that is the B3-order fallback with reason `control_event_cap_reached`. Three replayed turns
  (6 events used, 2 needed) still run normally (A10).
* **Request validation.** `decide` now rejects, as `RequestError`, a repeated history id, a `user_id` that is
  not a positive integer, an empty or non-string `split`, and a non-string `answer_source`. These used to
  surface as internal `TransitionError`s (A16).
* **First-retrieval failure.** An exception from `Retriever.initial_pool` now raises `InitialRetrievalError`
  (the original is `__cause__`) instead of escaping raw. There is no fallback, because the B3 order is what
  failed to arrive; the service should answer with its own error and tell it apart from a bad request (A16).

Three lower-severity findings were handled afterwards:

* **Resumed state** (fixed). `EpisodeState.from_dict` now checks that every counter agrees with the records behind it:
  `control_events` equals twice the replayed turns plus the control events recorded, the clarification list equals the
  replayed turns plus the question events, `retrievals` is not below the retrievals recorded, and `step_invalid_count`
  is within the retry allowance. It also checks the shape of events, decisions and failures. Editing one number to regain
  budget is now rejected, and 3,655 states reached by the controller (every yes/no path, invalid outputs, model and
  retrieval failures, replayed turns) all still load. **Limit:** someone who rewrites a counter and its records
  consistently is not caught. If a state leaves the service, signing it is the service's job.
* **Grounding speed** (measured, left alone). One set of ten explanations takes about 0.4 ms on real profiles, against
  seconds for a model call, so caching the evidence strings would add code for no visible gain.
* **Duplicated helpers** (left). `state.py` keeps its own copies of two small helpers that Member 1's `p2_actions.py` has;
  sharing them would mean editing another member's file.

## Things this increment deliberately does not do

* No model call, retrieval call, timeout or HTTP. The controller is a state machine that a caller
  drives; the real adapters wait on Members 3 and 6.
* No offline runner, no prompt chunking (A12, A11), and the grounding screen is only a screen (A15).
* It does not claim that any real model emits valid actions, or that clarification or retrieval
  improves recommendations. Nothing here measures either.
