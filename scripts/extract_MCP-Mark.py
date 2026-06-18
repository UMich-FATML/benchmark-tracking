#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_mcpmark(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=5000)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    header = [
        "Rank",
        "Model",
        "Pass@1 (avg ± std)",
        "Pass@4",
        "Pass^4",
        "Avg Time",
        "Cost per run",
        "Filesystem",
        "Github",
        "Notion",
        "Playwright",
        "Postgres",
    ]
    try:
        start = max(i for i in range(len(lines) - len(header)) if lines[i : i + len(header)] == header) + len(header)
    except ValueError:
        return u.OrderedDict()

    scores = {}
    i = start
    while i < len(lines) - 2:
        if re.fullmatch(r"#?\d+", lines[i]):
            i += 1
            continue
        model = u.clean_label(lines[i])
        score = u.parse_number(lines[i + 2], percent=True)
        if model and score is not None:
            scores[model] = score
            i += 12
        elif scores:
            break
        else:
            i += 1
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("MCP-Mark", extract_mcpmark)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
