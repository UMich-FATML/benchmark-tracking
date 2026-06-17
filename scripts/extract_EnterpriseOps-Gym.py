#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_enterpriseops(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=5000)
    scores: dict[str, float] = {}
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("\t") if part.strip()]
        if len(parts) < 11 or not parts[0].isdigit():
            continue
        model = re.sub(r"(Closed|Open)$", "", u.clean_label(parts[1])).strip()
        score = u.normalize_score(parts[-1], percent=True)
        if model and score is not None:
            scores[model] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("EnterpriseOps-Gym", extract_enterpriseops)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
