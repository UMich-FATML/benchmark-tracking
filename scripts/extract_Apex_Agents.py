#!/usr/bin/env python
from __future__ import annotations

import json
import re

import utils as u

def extract_apex_agents(url: str) -> u.ScoreMap:
    text = u.fetch_text(url)
    match = re.search(r'<script[^>]*id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>', text, re.S)
    if not match:
        return u.OrderedDict()

    data = json.loads(match.group(1))
    rows = data.get("props", {}).get("pageProps", {}).get("leaderboardData", [])
    scores: dict[str, float] = {}
    for row in rows:
        model = u.clean_label(row.get("model_name"))
        score = row.get("score", {}).get("pass-1", {}).get("react_toolbelt_agent")
        if model and score is not None:
            scores[model] = float(score) / 100.0
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("Apex Agents", extract_apex_agents)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
