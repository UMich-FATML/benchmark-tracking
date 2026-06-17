#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_pawbench(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=5000)
    scores: dict[str, float] = {}
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("\t") if part.strip()]
        if len(parts) < 8 or not parts[0].isdigit():
            continue
        model = u.clean_label(parts[1])
        harness = u.clean_label(parts[2])
        score = u.normalize_score(parts[3], percent=True)
        if model and harness and score is not None:
            scores[f"{model} ({harness})"] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("Pawbench", extract_pawbench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
