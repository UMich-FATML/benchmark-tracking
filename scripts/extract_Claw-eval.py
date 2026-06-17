#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_claw_eval(url: str) -> u.ScoreMap:
    for df in u.rendered_tables(url):
        cols = {str(c) for c in df.columns}
        if {"Model", "Avg Score"}.issubset(cols):
            scores = u.table_scores(df, "Model", "Avg Score")
            if "Mach-Mind-4-proLi" in scores:
                scores["Mach-Mind-4-pro"] = scores.pop("Mach-Mind-4-proLi")
                scores = u.ordered(dict(scores))
            return scores
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("Claw-eval", extract_claw_eval)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
