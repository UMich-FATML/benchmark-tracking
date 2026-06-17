`data/benchmarks.jsonl` is the machine-readable benchmark catalog. It stores one
benchmark per row in a JSON object with the following fields:

```json
{
  "name": "benchmark-name",
  "link": "logistic"|"gamma"|"poisson",
  "scores": {
    "model": openrouter model ID (e.g., `moonshotai/kimi-k2.7-code`),
    "harness": harness name (e.g. `Terminus-2`),
    "reasoning": high,
    "score": 0.123,
    "source": "https://example.com/source",
    },
  "leaderboard": "https://example.com/official-leaderboard"
}
```

- `name`: canonical benchmark name used as the row key. It should match the
benchmark's official display name or the slug of its official score authority
URL.
- `link`: score-domain/link-function (in the sense of generalized linear models). 
  - `logistic` rows store real-valued scores in `[0, 1]` (e.g., accuracies reported as a fractions in `[0, 1]`).
  - `gamma` rows store positive real-valued scores (e.g., `vending-bench` or `yc-bench`).
- `scores`: object mapping normalized model labels/names to their scores 
- `sources`: list of source/model-report URLs that contributed kept scores or
  validated kept scores for this row. The official benchmark score authority is excluded here.
- `official-leaderboard`: official benchmark score authority URL. It may be a
  GitHub repository URL, a Hugging Face dataset/model/space URL, an official
  benchmark website, an official hosted leaderboard, or another benchmark-owned
  artifact page. It must be a string URL, not `null`.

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

## Official Score Seeding

Seed `scores` from `official-leaderboard` before importing any non-official
source scores. Official scores may be extracted from:

- text tables in official README/docs pages
- official CSV, TSV, JSON, JSONL, or parquet score artifacts
- official Hugging Face datasets, model cards, or Spaces
- official benchmark websites or hosted leaderboard pages
- official benchmark-owned images or figures, using OCR when no scalar text
  table exists

When an official repo links to a separate official leaderboard that contains
the score table, store the linked leaderboard URL in `official-leaderboard`.
Rows without an official score authority should be omitted from
`data/benchmarks.jsonl`.

OCR-derived values must be clearly readable model/score pairs from official
benchmark-owned images or figures. Do not use OCR for third-party model-report
screenshots.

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
- Verify every row has exactly `name`, `link`, `scores`, `sources`, and
  `official-leaderboard`.
- Verify `sources` is a list of strings.
- Verify `official-leaderboard` is a non-empty string URL, allowing GitHub,
  Hugging Face, official benchmark sites, official leaderboards, and other
  official benchmark artifact URLs.
- Verify `logistic` scores are in `[0, 1]`.
- Verify `gamma` scores are positive.
- Check that source URLs are well-formed.
- For source additions, record or test the overlap agreement rule before adding
  the URL to `sources`.
- For model-name rewrites, guard against collisions where two old score keys in
  the same row would map to the same canonical key.
