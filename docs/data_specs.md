`data/benchmarks.jsonl` is the machine-readable benchmark catalog. It stores one
benchmark per row in a JSON object with the following fields:

```json
{
  "name": "benchmark-name",
  "link": "logistic"|"gamma"|"poisson",
  "scores": {"Model Name": 0.123},
  "sources": ["https://example.com/source"],
  "repo": "https://github.com/example/benchmark"
}
```

- `name`: canonical benchmark name used as the row key. It should match the 
slug of the benchmark's official GitHub/Hugging Face repo URL. 
- `link`: score-domain/link-function (in the sense of generalized linear models). 
  - `logistic` rows store real-valued scores in `[0, 1]` (e.g., accuracies reported as a fractions in `[0, 1]`).
  - `gamma` rows store positive real-valued scores (e.g., `vending-bench` or `yc-bench`).
- `scores`: object mapping normalized model labels/names to their scores 
- `sources`: list of source/model-report URLs that contributed kept scores or
  validated kept scores for this row. The official benchmark data/code repo is excluded here.
- `repo`: official benchmark data/code repo. It may be a GitHub repository URL, a Hugging Face dataset URL such as `https://huggingface.co/datasets/...`, another official benchmark-hosting URL, or `null`. when no official repo is confirmed.

## Score Normalization

When extracting scores from sources:

- Strip percent signs, commas, and simple footnote markers from scalar cells.
- Convert percentage-like benchmark scores to `[0, 1]`.
- Ignore missing cells such as `--`.
- Store JSON numbers only, not strings.

## Source Selection

`sources` is intentionally narrow. It is only the list of sources that contributed kept scores or
validated kept scores for that exact row.

Do not follow outbound leaderboards or secondary links during a backfill pass.
Use only the source pages that are already in scope for the row or audit.

## Cross-Source Backfill

A candidate source may be added to a row's `sources` only when it reports the
same benchmark and passes the overlap check against the row's existing scores.

The overlap check is:

- Map benchmark and model display names through the explicit aliases used for
  the extraction pass.
- Require at least one overlapping model already present in `scores`.
- Normalize candidate scores before comparison.
- For `logistic` rows, every overlapping normalized score must agree with the
  existing value within absolute tolerance `0.001`.
- For `gamma` rows, every overlapping normalized score must match exactly after
  numeric normalization.
- If any overlapping mapped model disagrees beyond tolerance, reject that source
  for the row.

When a candidate source is accepted:

- Keep existing scores unchanged.
- Import only additional non-conflicting model scores.
- Append the candidate URL to `sources`.

This rule is why a multi-source row means "validated score backfill happened,"
not simply "multiple pages mention the benchmark."

## Model Label Normalization

Model labels in `scores` are display labels, but normalization should use
explicit aliases for known spelling differences. Do not collapse materially
different model variants.

Historical collapse rules:

- `GLM 5.1 Thinking` and `GLM-5.1 744B-A40B` map to `GLM-5.1 Thinking`.
- `K2.6 Thinking` and `Kimi-K2.6 1T-A32B` map to `Kimi K2.6 Thinking`.
- `DeepSeek-V4-Pro Max`, `DS-V4-Pro Max`, and `DS-v4-Pro 1.6T-A49B` map to
  `DeepSeek V4 Pro` when they refer to the same Pro model line.
- `MiniMax-2.7 230B-A10B` maps to `MiniMax M2.7`.

Known distinct labels that must remain separate include:

- DeepSeek Pro vs DeepSeek Flash.
- Base vs non-base DeepSeek variants.
- `Claude Opus 4.7` vs `Opus-4.6 Max`.
- `Qwen3.7-Plus` vs `Qwen3.7-Max`.

For future normalization, prefer the most common existing in-file label as the
canonical label unless a newer explicit instruction changes that rule.

## Composite Metrics

The schema stores one scalar score per model per benchmark. Composite cells are
skipped unless an explicit scalar extraction rule exists.

Current explicit rules:

- `KernelBench-L3`: store the fraction of problems faster than `torch.compile`.
- `BabyVision`: skip.
- `CharXiv`: skip.

Any other unresolved multi-number cell should be skipped until a scalar policy
is chosen.

## Maintenance Checklist

Before finalizing a data edit:

- Parse every JSONL line.
- Verify every row has exactly `name`, `link`, `scores`, `sources`, and `repo`.
- Verify `sources` is a list of strings.
- Verify `repo` is `null` or a string, allowing GitHub, Hugging Face dataset,
  and other official benchmark artifact URLs.
- Verify `logistic` scores are in `[0, 1]`.
- Verify `gamma` scores are positive.
- Check that source URLs are well-formed.
- For source additions, record or test the overlap agreement rule before adding
  the URL to `sources`.
- For model-name rewrites, guard against collisions where two old score keys in
  the same row would map to the same canonical key.
