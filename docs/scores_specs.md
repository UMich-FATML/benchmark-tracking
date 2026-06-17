`data/scores.jsonl` is generated from linked benchmark names in
`docs/benchmark-tracking.md`:

```json
{
  "name": "benchmark-name",
  "leaderboard": "https://example.com/official-leaderboard",
  "scores": [
    {
      "model": "model-name", 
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
- `scores.harness` and `scores.effort` are `null` when not explicitly extractable.
- `scores.sources` is a list of source URLs used to extract that score object.
- Percent scores are normalized to fractions; non-percent scalar metrics remain
  numeric scalars.

Regenerate with:

```bash
pixi run python scripts/build_scores_jsonl.py
```
