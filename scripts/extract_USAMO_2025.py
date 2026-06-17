#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_matharena_report(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=5000)
    scores: dict[str, float] = {}
    best = re.search(
        r"The best-performing model is ([^,]+), achieving a score of (\d+(?:\.\d+)?)%",
        text,
    )
    if best:
        scores[u.clean_label(best.group(1))] = u.normalize_score(best.group(2) + "%") or 0.0
    for model, score_text in re.findall(r"([A-Za-z0-9 .+\-()]+?) now scores (\d+(?:\.\d+)?)%", text):
        score = u.normalize_score(score_text + "%")
        if score is not None:
            scores[u.clean_label(model)] = score
    pattern = re.compile(r"(?m)^([A-Za-z][A-Za-z0-9 .+\-()]+)\s+(\d+(?:\.\d+)?)%")
    for model, score_text in pattern.findall(text):
        model = u.clean_label(model)
        score = u.normalize_score(score_text + "%")
        if model and score is not None and len(model) <= 80:
            scores[model] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("USAMO 2025", extract_matharena_report)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
