#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_yc_bench(url: str) -> u.ScoreMap:
    df = u.first_table_with_columns(url, {"Model", "Net Worth"})
    scores = u.table_scores(df, "Model", "Net Worth", percent=False) if df is not None else u.OrderedDict()
    return u.ordered({model: score for model, score in scores.items() if score > 0})


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("YC-Bench", extract_yc_bench, extraction_url="https://collinear-ai.github.io/yc-bench/")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
