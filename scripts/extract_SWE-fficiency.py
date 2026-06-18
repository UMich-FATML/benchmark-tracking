#!/usr/bin/env python
from __future__ import annotations



import utils as u

SWEFFICIENCY_LEADERBOARD_JSON = "https://raw.githubusercontent.com/swefficiency/swefficiency/HEAD/docs/assets/leaderboard.json"


def extract_swefficiency(url: str) -> u.ScoreMap:
    scores = {}
    for item in u.SESSION.get(SWEFFICIENCY_LEADERBOARD_JSON, timeout=30).json():
        score = u.parse_number(item.get("speedup_ratio"), percent=False)
        if score is not None:
            scores[u.clean_label(item.get("system"))] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("SWE-fficiency", extract_swefficiency, sources=[SWEFFICIENCY_LEADERBOARD_JSON])
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
