#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_livesqlbench(url: str) -> u.ScoreMap:
    df = u.first_table_with_columns(url, {"Model", "Success Rate"})
    return u.table_scores(df, "Model", "Success Rate") if df is not None else u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("LiveSQLBench", extract_livesqlbench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
