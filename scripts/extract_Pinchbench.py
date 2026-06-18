#!/usr/bin/env python
from __future__ import annotations

import json

import utils as u


PINCHBENCH_LEADERBOARD_API = "https://api.pinchbench.com/api/leaderboard?official=true&limit=500"


def extract_pinchbench(url: str) -> u.ScoreMap:
    payload = json.loads(u.fetch_text(PINCHBENCH_LEADERBOARD_API))

    scores: dict[str, tuple[float, bool]] = {}
    for entry in payload.get("leaderboard", []):
        model = u.clean_label(entry.get("model", ""))
        had_fast_suffix = model.endswith("-fast")
        if had_fast_suffix:
            model = model[: -len("-fast")]
        score = u.parse_number(entry.get("average_score_percentage"), percent=False)
        if not model or score is None:
            continue
        existing = scores.get(model)
        if existing is None or (existing[1] and not had_fast_suffix):
            scores[model] = (score, had_fast_suffix)
    return u.ordered({model: score for model, (score, _had_fast_suffix) in scores.items()})


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row(
        "PinchBench v2",
        extract_pinchbench,
        leaderboard="https://pinchbench.com/",
        sources=[PINCHBENCH_LEADERBOARD_API],
    )
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
