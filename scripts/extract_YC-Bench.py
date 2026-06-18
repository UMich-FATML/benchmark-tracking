#!/usr/bin/env python
from __future__ import annotations

from bs4 import BeautifulSoup



import utils as u

def extract_yc_bench(url: str) -> u.ScoreMap:
    text = BeautifulSoup(u.fetch_text(url), "html.parser").get_text("\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    try:
        start = next(i for i, line in enumerate(lines) if line == "MODEL" and i + 1 < len(lines) and lines[i + 1] == "SCORE")
    except StopIteration:
        return u.OrderedDict()
    end = next((i for i in range(start + 2, len(lines)) if lines[i] == "Dataset Viewer"), len(lines))

    scores = {}
    i = start + 2
    while i < end:
        line = lines[i]
        if line.isdigit() or line in {"*", "View evaluation results", "source"}:
            i += 1
            continue

        score = None
        next_index = i + 1
        for j in range(i + 1, end):
            score = u.parse_number(lines[j], percent=False)
            next_index = j + 1
            if score is not None:
                break
        if score is not None:
            scores[u.clean_label(line)] = score
        i = next_index
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("YC-Bench", extract_yc_bench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
