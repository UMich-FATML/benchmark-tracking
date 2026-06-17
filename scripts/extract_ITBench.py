#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_artificial_analysis(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=7000)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    scores: dict[str, float] = {}
    for index, line in enumerate(lines):
        if not line.endswith("Benchmark Leaderboard: Score"):
            continue
        count_index = next(
            (
                next_index
                for next_index in range(index + 1, len(lines))
                if re.fullmatch(r"\d+ of \d+ models", lines[next_index])
            ),
            None,
        )
        if count_index is None:
            continue
        count = int(lines[count_index].split(" ", 1)[0])
        model_labels: list[str] = []
        next_index = count_index + 1
        while next_index < len(lines) and len(model_labels) < count:
            line = lines[next_index]
            if line == "Add model from specific provider":
                next_index += 1
                continue
            if u.normalize_score(line, percent=True) is not None and "%" in line:
                break
            model_labels.append(u.clean_label(line))
            next_index += 1
        score_values: list[float] = []
        while next_index < len(lines) and len(score_values) < count:
            score = u.normalize_score(lines[next_index], percent=True)
            if score is not None and "%" in lines[next_index]:
                score_values.append(score)
            next_index += 1
        if len(model_labels) == count and len(score_values) == count:
            scores.update(zip(model_labels, score_values, strict=True))
            break
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("ITBench", extract_artificial_analysis)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
