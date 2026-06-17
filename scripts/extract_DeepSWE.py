#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_deepswe(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=5000)
    scores: dict[str, float] = {}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for i, line in enumerate(lines[:-1]):
        if not re.fullmatch(r"\d+(?:\.\d+)?%±\d+(?:\.\d+)?%", lines[i + 1]):
            continue
        model = u.clean_label(line)
        effort: str | None = None
        effort_match = re.fullmatch(r"\[([^][]+)\]", line)
        if effort_match and i > 0:
            effort = effort_match.group(1).strip()
            model = u.clean_label(lines[i - 1])
        score = u.normalize_score(lines[i + 1].split("±", 1)[0] + "%")
        if model and score is not None:
            label = f"{model} (mini-SWE-agent)"
            if effort:
                label = f"{label} ({effort})"
            scores[label] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("DeepSWE", extract_deepswe)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
