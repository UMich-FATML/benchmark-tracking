#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_svg_bench(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=8000)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    scores: dict[str, float] = {}
    try:
        start = lines.index("MODEL\tRATING\tCONFIDENCE\tCOVERAGE\tCONSISTENCY\tSPREAD\tAVG SCORE\tRECORD") + 1
    except ValueError:
        return u.OrderedDict()
    for index in range(start, len(lines) - 6):
        line = lines[index]
        if not line.isdigit():
            continue
        if not re.fullmatch(r"\d{1,3}(?:,\d{3})*", lines[index + 4]):
            continue
        if not lines[index + 5].startswith("RD "):
            continue
        rating = u.normalize_score(lines[index + 4], percent=False)
        model = re.sub(r"\s+", " ", lines[index + 1]).strip()
        if model and rating is not None:
            scores[model] = rating
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("SVG Bench", extract_svg_bench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
