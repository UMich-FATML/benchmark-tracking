#!/usr/bin/env python
from __future__ import annotations



import utils as u

MMLU_PRO_LEADERBOARD = "https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro"
MMLU_PRO_SPACE_APP = "https://tiger-lab-mmlu-pro.hf.space"


def extract_mmlu_pro(url: str) -> u.ScoreMap:
    best: u.ScoreMap = u.OrderedDict()
    for df in u.rendered_tables(MMLU_PRO_SPACE_APP, wait_ms=10_000):
        cols = {str(c) for c in df.columns}
        if {"Models", "Overall"}.issubset(cols):
            scores = u.table_scores(df, "Models", "Overall", percent=False)
            if len(scores) > len(best):
                best = scores
    return best


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row(
        "MMLU-Pro",
        extract_mmlu_pro,
        leaderboard=MMLU_PRO_LEADERBOARD,
        sources=[MMLU_PRO_LEADERBOARD, MMLU_PRO_SPACE_APP],
    )
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
