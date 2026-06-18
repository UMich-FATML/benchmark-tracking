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

Regenerate with:

```bash
pixi run python scripts/build_scores_jsonl.py
```
