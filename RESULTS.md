# Benchmark Leaderboard Compression: Data, Completion, and Archetypes

This repository tracks public benchmark leaderboards for frontier model evaluation.
The immediate question is practical: if the benchmark table is sparse and
heterogeneous, which benchmarks explain most of the variation across models?

The current analysis gives a compact answer. After completing the sparse
leaderboard matrix and running an interpolative decomposition with pivoted QR,
the strict numerical rank of the fraction-valued benchmark matrix is 42. But the
useful elbow is much smaller: the first four pivots explain 99.56% of the QR
diagonal energy. In this run, those four archetypal benchmarks are:

1. MMLU-Pro
2. DiscoverPhysics
3. PinchBench v2
4. USAMO 2026

This does not mean the other benchmarks are unimportant, low quality, or
redundant for every purpose. It means that, under the current score table and
completion model, those four benchmark score profiles span most of the observed
model-to-model variation in the filled leaderboard.

## Data Collection Protocol

The benchmark inventory starts in `docs/benchmark-tracking.md`. Each linked
benchmark row points at an official or public leaderboard. The extraction layer
uses one script per benchmark, with shared utilities in `scripts/utils.py`, to
read the leaderboard source and emit normalized score records. The generated
table is stored as `data/scores.jsonl`.

Each line of `data/scores.jsonl` is one benchmark:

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

The protocol separates three ideas that are often mixed together on public
leaderboards:

- `model` is normalized to an OpenRouter model ID when the source label can be
  mapped unambiguously.
- `harness` records agent scaffolds or execution environments such as Codex CLI,
  Claude Code, OpenHands, or benchmark-specific harnesses.
- `effort` records canonical reasoning modes such as `low`, `medium`, `high`,
  `xhigh`, `max`, `thinking`, or `nonthinking`.

This preserves the original scored configuration while keeping the model label
machine-readable. For the decomposition analysis, however, we intentionally
collapsed columns to base model ID only. When the same base model had multiple
entries on a benchmark because of harness or effort variants, the matrix used
the best observed score for that benchmark/model cell. That policy matches a
leaderboard-style question: what is the best known performance for this model on
this benchmark?

The analysis only includes benchmarks whose observed scores are fractions in the
range `[0, 1]`. Two rows are excluded for now:

- SVG Bench, whose scores are raw ratings from 1236 to 1964.
- YC-Bench, whose scores include raw-unit values up to 1,510,772.

Those benchmarks should not be mixed with fraction-valued accuracy or pass-rate
scores without an explicit scaling policy. Rather than normalize them ad hoc,
this version leaves them out.

## Completing the Leaderboard

The raw leaderboard matrix has benchmark rows and base-model columns. In the
current artifacts, the fraction-valued matrix has:

- 42 benchmark rows
- 130 base-model columns
- 590 observed cells
- 4,870 missing cells
- 148 duplicate base-model cells resolved by the best-score policy

The sparse matrix is written to `data/irt/leaderboard_matrix.csv`. Missing cells
are blank in that file.

The completion step is implemented in `scripts/fitIRT.py`. Despite the filename,
the current implementation is a simple low-rank matrix completion procedure
rather than a full item-response model with a logistic response likelihood. It
uses the same modeling intuition: model score tables are assumed to have a
lower-dimensional latent structure, with benchmarks and models interacting
through a small number of factors.

The completion procedure is:

1. Build the benchmark-by-model matrix from `data/scores.jsonl`.
2. Initialize missing entries from row and column means.
3. Fit an iterative rank-4 approximation with singular value decomposition.
4. Replace only missing cells with the low-rank predictions.
5. Preserve all observed scores exactly.
6. Clip imputed scores to `[0, 1]`.

The filled matrix is written to `data/irt/filled_leaderboard_matrix.csv`.

This completed matrix is an analysis artifact, not ground truth. An imputed
score says what the low-rank model predicts given the rest of the leaderboard;
it does not replace running the model on that benchmark.

## Interpolative Decomposition Method

Once the matrix is complete, the goal is to identify benchmark rows that act as
archetypes. The method uses a pivoted QR factorization as an interpolative
decomposition proxy.

Let `A` be the filled benchmark-by-model matrix. We run QR with column pivoting
on `A.T`, the model-by-benchmark transpose:

```text
A.T[:, pivots] = Q R
```

Because the columns of `A.T` are the benchmark rows of `A`, the QR pivots order
benchmarks by how much independent variation they contribute. Early pivots are
benchmarks whose score profiles across models are hardest to reconstruct from
previously selected benchmarks.

This gives two useful outputs:

- a full pivot ordering over all benchmarks;
- a QR diagonal spectrum that shows how quickly new pivots stop adding
  independent information.

The decomposition metadata is written to
`data/irt/archetypal_benchmarks.json`.

The strict numerical rank is 42 at the current tolerance, so the matrix is not
exactly low-rank in a hard algebraic sense. The practical story comes from the
size of the QR diagonal entries. The first four entries dominate; the fifth is
much smaller:

```text
8.749055, 2.696285, 2.458792, 1.668772, 0.266392, ...
```

That drop from the fourth to fifth pivot is the elbow.

## Results

The top ten pivoted-QR benchmarks are:

| Rank | Benchmark | Cumulative QR energy |
|---:|---|---:|
| 1 | MMLU-Pro | 82.26% |
| 2 | DiscoverPhysics | 90.07% |
| 3 | PinchBench v2 | 96.57% |
| 4 | USAMO 2026 | 99.56% |
| 5 | DeepSWE | 99.64% |
| 6 | hle | 99.72% |
| 7 | MCP Atlas | 99.78% |
| 8 | Apex Agents | 99.80% |
| 9 | tau-bench-v3-banking | 99.83% |
| 10 | terminal-bench-2.0 | 99.86% |

The first pivot, MMLU-Pro, captures the dominant broad capability direction in
the filled leaderboard. DiscoverPhysics and PinchBench v2 add two large,
distinct directions. USAMO 2026 adds the fourth major direction, after which the
incremental gains become small.

For a minimal tracking panel, the current ID result points to four benchmarks:
MMLU-Pro, DiscoverPhysics, PinchBench v2, and USAMO 2026. Together they capture
nearly all of the QR diagonal energy in this completed matrix.

For a less aggressive panel, the first eight to ten pivots are a reasonable
expanded set. This adds DeepSWE, hle, MCP Atlas, Apex Agents,
tau-bench-v3-banking, and terminal-bench-2.0. These benchmarks contribute
smaller but still interpretable directions, especially for coding, agentic,
knowledge, and domain-specific task families.

## Caveats

This analysis is a compression of the current leaderboard, not a universal
ranking of benchmark importance.

First, the result depends on the current data collection snapshot. Adding more
models, more benchmarks, or corrected leaderboard extractions can change the
pivots.

Second, the completion model is deliberately simple. Low-rank completion is a
reasonable first pass for sparse score tables, but it can smooth over real
benchmark-specific behavior. The observed cells remain fixed, but the QR factor
selection runs on the filled matrix.

Third, collapsing harness and effort variants to base model IDs answers a
specific question about best known base-model performance. It does not answer
questions about which harness is best, how reasoning effort changes behavior, or
which deployment configuration should be preferred.

Fourth, non-fraction benchmarks are excluded rather than rescaled. SVG Bench and
YC-Bench may contain useful signal, but they need an explicit normalization
policy before they can be combined with pass-rate style benchmarks.

Finally, pivoted QR identifies representative variation. It does not judge
benchmark quality, robustness, contamination risk, construct validity, or
business relevance. Those remain separate evaluation questions.

## Takeaway

The filled leaderboard is much more compressible than the raw benchmark count
suggests. There are 42 fraction-valued benchmark rows in the current analysis,
and all 42 are numerically independent at a strict tolerance. But the practical
elbow appears after four benchmarks. For tracking broad variation across the
current model leaderboard, MMLU-Pro, DiscoverPhysics, PinchBench v2, and USAMO
2026 form the compact archetypal set.
