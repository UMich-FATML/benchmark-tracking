#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_cl_bench(url: str) -> u.ScoreMap:
    for df in u.rendered_tables(url):
        cols = {str(c) for c in df.columns}
        if {"Model", "Solving Rate (±std)"}.issubset(cols) and len(df):
            if "Rank" in cols:
                df = df[df["Rank"].astype(str).str.fullmatch(r"\d+")]
            return u.table_scores(df, "Model", "Solving Rate (±std)")
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("CL-Bench", extract_cl_bench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
