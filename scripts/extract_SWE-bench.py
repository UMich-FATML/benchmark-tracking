#!/usr/bin/env python
from __future__ import annotations

import utils as u

SWE_BENCH_ROWS = (
    ("SWE-bench-verified", "https://www.swebench.com/"),
    ("SWE-bench-multilingual", "https://www.swebench.com/multilingual-leaderboard.html"),
)


def extract_swebench(url: str) -> u.ScoreMap:
    for df in u.rendered_tables(url, wait_ms=3000):
        cols = {str(c) for c in df.columns}
        if {"Model", "% Resolved"}.issubset(cols):
            return u.table_scores(df, "Model", "% Resolved")
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    for name, leaderboard in SWE_BENCH_ROWS:
        u.emit_score_row(name, extract_swebench, leaderboard=leaderboard, extraction_url=leaderboard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
