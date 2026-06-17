#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_swebench(url: str, label: str) -> u.ScoreMap:
    source_url = "https://www.swebench.com/multilingual-leaderboard.html" if label == "Multilingual" else "https://www.swebench.com/"
    for df in u.rendered_tables(source_url, wait_ms=3000):
        cols = {str(c) for c in df.columns}
        if {"Model", "% Resolved"}.issubset(cols):
            return u.table_scores(df, "Model", "% Resolved")
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("SWE-bench-multilingual", lambda url: extract_swebench(url, "Multilingual"))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
