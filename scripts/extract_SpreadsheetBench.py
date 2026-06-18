#!/usr/bin/env python
from __future__ import annotations

from bs4 import BeautifulSoup

import utils as u

def extract_spreadsheetbench(url: str) -> u.ScoreMap:
    text = u.fetch_text(url)
    page_text = BeautifulSoup(text, "html.parser").get_text("\n", strip=True)
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    start = next(
        i
        for i in range(len(lines) - 6)
        if lines[i : i + 7] == ["RANK", "MODEL", "SCAFFOLD", "STATUS", "SCORE", "DATE", "ORG"]
    )
    scores = {}
    i = start + 7
    while i < len(lines) - 4:
        if not lines[i].isdigit():
            i += 1
            continue
        model = u.clean_label(lines[i + 1])
        scaffold = u.clean_label(lines[i + 2])
        score = u.parse_number(lines[i + 4], percent=True)
        if score is not None:
            scores[f"{model} ({scaffold})"] = score
        i += 5
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row(
        "SpreadsheetBench V2",
        extract_spreadsheetbench,
        leaderboard="https://spreadsheetbench.github.io/",
    )
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
