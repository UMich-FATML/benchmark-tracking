#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_skillsbench(url: str) -> u.ScoreMap:
    for df in u.rendered_tables("https://www.skillsbench.ai"):
        cols = {str(c) for c in df.columns}
        if {"Agent", "With Skills"}.issubset(cols):
            return u.table_scores(df, "Agent", "With Skills")
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("SkillsBench", extract_skillsbench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
