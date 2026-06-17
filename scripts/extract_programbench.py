#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_programbench(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=5000)
    scores: dict[str, float] = {}
    pattern = re.compile(
        r"(?m)^\s*\d+\s+(.+?)\s+(mini-SWE-agent)\s+(\d+(?:\.\d+)?)%\s+\d+(?:\.\d+)?%"
    )
    for model, harness, score_text in pattern.findall(text):
        score = u.normalize_score(score_text + "%")
        if score is not None:
            scores[u.clean_label(f"{model} ({harness})")] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("programbench", extract_programbench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
