`data/scores.jsonl` is generated from linked benchmark names in
`docs/benchmark-tracking.md`:

```json
{
  "name": "benchmark-name",
  "leaderboard": "https://example.com/official-leaderboard",
  "scores": [
    {
      "model": "openrouter/model-id", 
      "harness": null, 
      "effort": null, 
      "score": 0.123,
      "sources": ["https://example.com/source"]
    }
  ]
}
```

- `name` and `leaderboard` come directly from the benchmark-name markdown link (unlinked benchmarks are skipped).
- `scores` stores one object per extracted model score.
- `scores.model` stores an OpenRouter model ID. Score objects whose model label
  cannot be mapped to exactly one OpenRouter model are omitted.
- `scores.harness` is the extracted agent or harness name when available. It may
  come from source columns, `Model (Harness)`, `Harness (Model)`, `Harness
  model`, or `Harness w/ Model` labels.
- `scores.effort` is a canonical lowercase reasoning effort or mode when
  available, such as `low`, `medium`, `high`, `xhigh`, `max`, `thinking`, or
  `nonthinking`.
- `scores.sources` is a list of source URLs used to extract that score object.
- Percent scores are normalized to fractions; non-percent scalar metrics remain
  numeric scalars.

## Source overlap checks

When merging model-announcement or other secondary source scores into an
existing benchmark row:

1. Map source benchmark names to `data/scores.jsonl` row names and source model
   display names to canonical `scores[i].model` OpenRouter IDs.
2. Require at least one mapped model from the source to already exist in the
   target row.
3. Normalize candidate scores before comparison, using the same fraction vs.
   raw-scalar convention as the target row.
4. For fraction-valued rows, every overlapping normalized score must match the
   existing value within absolute tolerance `0.001`.
5. For raw-scalar rows, every overlapping normalized score must match exactly
   after numeric normalization.
6. Reject the source for that row if any overlapping mapped model disagrees
   beyond the row's comparison rule.

If a source passes the overlap check, append the source URL(s) to every
overlapping score object that matched, and add any non-overlapping mapped scores
from that source with only the source URL(s) that support them.

Regenerate with:

```bash
pixi run python scripts/build_scores_jsonl.py
```
