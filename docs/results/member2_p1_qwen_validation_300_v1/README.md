# Member 2: P1, untuned Qwen, and B3 on 300 validation users

The original P1 prediction JSONL arrived from Member 6 on November 25, 2026.
Its SHA-256 matches the previously recorded P1 input hash. All three methods
were evaluated again with the same `eval-p2-draft-v1` config, 300 saved users,
canonical MovieLens data, and evaluator source. Each prediction file passed
structural validation for 300/300 users with zero errors. P1 and untuned Qwen
each permute the exact ordered B3 50-item candidate set.

| Method | NDCG@10 | Recall@10 | HitRate@10 | Recall@50 |
|---|---:|---:|---:|---:|
| B3 ordered pool | 0.014578 | 0.005026 | 0.110000 | 0.018921 |
| Untuned Qwen2.5-1.5B-Instruct | 0.019772 | 0.007733 | 0.150000 | 0.018921 |
| P1 LoRA reranker | 0.041927 | 0.012708 | 0.216667 | 0.018921 |

The authoritative [paired Qwen-minus-P1 comparison](qwen_base_vs_p1/comparison.json)
uses 10,000 paired-user percentile resamples, seed `20261002`, and 95%
confidence. The interval is descriptive; the evaluator makes no p-value or
significance decision.

| Metric | Qwen minus P1 | Paired 95% interval |
|---|---:|---|
| NDCG@10 | -0.022156 | [-0.030392, -0.014140] |
| Recall@10 | -0.004975 | [-0.008615, -0.001488] |
| HitRate@10 | -0.066667 | [-0.103333, -0.030000] |

For the same evaluator run, [P1 minus B3](p1_vs_b3/comparison.json) NDCG@10 is
`+0.027349` with 95% interval `[0.018656, 0.036476]`. The
[Qwen minus B3](qwen_base_vs_b3/comparison.json) NDCG@10 result is `+0.005194`
with interval `[-0.000675, 0.011195]`. Recall@50 is identical for all three
because their 50-item candidate sets are identical. These validation results
cannot be substituted for P2 outcomes or the final 500-user test comparison.

## Inputs and provenance

| Input | SHA-256 |
|---|---|
| Original P1 `p1_validation_predictions.jsonl` | `b70ccd8ea374695c3bed24cd908caee65bffdfe96de7e30b693de990091c3ad2` |
| Corrected untuned Qwen `qwen_base_validation_predictions_300_v1.jsonl` | `397d21f290bd688fb5bf3830518bf5f59be9654793ccac0809b471b30798087f` |
| Original ordered B3 `validation_candidates_300.jsonl` | `c388c0fd10bb895c1e0710ec10fa96a7d87785939f2498a5bf23533d18d000a9` |
| Scoring config `configs/evaluation_phase2_validation_draft_v1.json` | `8d61a89d16457b141579e28b6ba57b49ebd73ce3d9f27f2c849ada22eb44b9b7` |

Member 6's [P1 attachment](https://discord.com/channels/1544775300351660062/1544775300817092680/1575414471575478362)
matched the posted SHA-256. The P1 input, Qwen input, B3 input, and processed
MovieLens data are Git-ignored; only the scored reports are archived here.
Each `summary.json` and `comparison.json` records complete data and evaluator
source hashes. The evaluations ran from clean commit `bab49dc0f790d91d33d58743acb737537967a7e0`.
The report files preserve their original absolute source paths for auditability.
`SHA256SUMS.txt` covers every archived file other than itself.

The scoring config still has status `draft_for_phase2_team_review`. These are
controlled validation findings; the team has not frozen the final test config.

## Reproduce

Place the three exact raw prediction files at the paths below and build the
canonical `data/processed/ml25m-global-v1/` dataset. From the repository root:

```powershell
python -m src.evaluation.evaluate --config configs/evaluation_phase2_validation_draft_v1.json --predictions outputs/predictions/phase2_validation/validation_candidates_300.jsonl --method embedding --output-dir outputs/reports/phase2_validation/b3_current
python -m src.evaluation.evaluate --config configs/evaluation_phase2_validation_draft_v1.json --predictions outputs/predictions/phase2_validation/qwen_base_validation_predictions_300_v1.jsonl --method qwen_base --candidate-pool outputs/predictions/phase2_validation/validation_candidates_300.jsonl --output-dir outputs/reports/phase2_validation/qwen_base_current
python -m src.evaluation.evaluate --config configs/evaluation_phase2_validation_draft_v1.json --predictions outputs/predictions/phase2_validation/p1.jsonl --method p1 --candidate-pool outputs/predictions/phase2_validation/validation_candidates_300.jsonl --output-dir outputs/reports/phase2_validation/p1_current
python -m src.evaluation.bootstrap --baseline-dir outputs/reports/phase2_validation/p1_current --challenger-dir outputs/reports/phase2_validation/qwen_base_current --output-dir outputs/reports/phase2_validation/qwen_base_vs_p1_current
python -m src.evaluation.bootstrap --baseline-dir outputs/reports/phase2_validation/b3_current --challenger-dir outputs/reports/phase2_validation/p1_current --output-dir outputs/reports/phase2_validation/p1_vs_b3_current
python -m src.evaluation.bootstrap --baseline-dir outputs/reports/phase2_validation/b3_current --challenger-dir outputs/reports/phase2_validation/qwen_base_current --output-dir outputs/reports/phase2_validation/qwen_base_vs_b3_current
```
