#!/usr/bin/env python
from __future__ import annotations

import json

import utils as u

GSO_LEADERBOARD = "https://gso-bench.github.io/"
GSO_LEADERBOARD_JSON = "https://gso-bench.github.io/assets/leaderboard.json"


def extract_livecodebench_gso(url: str, *, score_key: str) -> u.ScoreMap:
    data = json.loads(u.fetch_text(GSO_LEADERBOARD_JSON))
    scores: dict[str, float] = {}
    for item in data.get("models", []):
        if item.get("setting") != "Opt@1":
            continue
        model = u.clean_label(item.get("name"))
        score = u.normalize_score(item.get(score_key), percent=True)
        if not model or score is None:
            continue
        scaffold = str(item.get("scaffold") or "").strip()
        effort = str(item.get("reasoning_effort") or "").strip()
        label = f"{model} ({scaffold})" if scaffold else model
        if effort:
            label = f"{label} ({effort})"
        scores[label] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    sources = [GSO_LEADERBOARD, GSO_LEADERBOARD_JSON]
    u.emit_score_row("LiveCodeBench", lambda url: extract_livecodebench_gso(url, score_key="score"), leaderboard=GSO_LEADERBOARD, extraction_url=GSO_LEADERBOARD, sources=sources)
    u.emit_score_row("LiveCodeBench (hack-adjusted)", lambda url: extract_livecodebench_gso(url, score_key="score_hack_control"), leaderboard=GSO_LEADERBOARD, extraction_url=GSO_LEADERBOARD, sources=sources)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
