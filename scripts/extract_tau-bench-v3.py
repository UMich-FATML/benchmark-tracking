#!/usr/bin/env python
from __future__ import annotations

import utils as u

TAUBENCH_LEADERBOARD = "https://taubench.com/#leaderboard?benchmark=text"
TAUBENCH_DOMAINS = (
    ("tau-bench-v3-airline", "\u2708\ufe0f Airline"),
    ("tau-bench-v3-retail", "\U0001f6cd\ufe0f Retail"),
    ("tau-bench-v3-telecom", "\U0001f4f1 Telecom"),
    ("tau-bench-v3-banking", "\U0001f3e6 Banking"),
)


def extract_taubench(url: str, label: str | None) -> u.ScoreMap:
    clicks = [label] if label else []
    for df in u.rendered_tables(url, wait_ms=12_000, clicks=clicks):
        model_col = u.find_col(df, "Model")
        score_col = next((str(c) for c in df.columns if str(c).startswith("Pass^1")), None)
        if model_col and score_col:
            return u.table_scores(df, model_col, score_col)
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    for name, label in TAUBENCH_DOMAINS:
        u.emit_score_row(
            name,
            lambda url, label=label: extract_taubench(url, label),
            leaderboard=TAUBENCH_LEADERBOARD,
            extraction_url=TAUBENCH_LEADERBOARD,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
