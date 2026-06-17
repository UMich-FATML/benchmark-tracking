#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_jobbench(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=5000)
    scores: dict[str, float] = {}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    i = 0
    while i < len(lines) - 3:
        rank = lines[i].lstrip("0")
        if rank.isdigit() and re.fullmatch(r"\d+(?:\.\d+)?", lines[i + 2]):
            model = u.clean_label(lines[i + 1])
            score = u.normalize_score(lines[i + 2], percent=True)
            harness = u.clean_label(lines[i + 3])
            if model and score is not None:
                label = f"{model} ({harness})" if harness else model
                scores[label] = score
            i += 4
            continue
        i += 1
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("JobBench", extract_jobbench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
