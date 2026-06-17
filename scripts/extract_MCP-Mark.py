#!/usr/bin/env python
from __future__ import annotations

import re

import utils as u

def extract_mcpmark(url: str) -> u.ScoreMap:
    text = u.rendered_text("https://mcpmark.ai", wait_ms=5000)
    block = text.split("60.00%", 1)[-1].split("Average MCP Benchmark", 1)[0]
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    names = []
    values = []
    for line in lines:
        if re.fullmatch(r"\d+(?:\.\d+)?%", line):
            values.append(u.parse_number(line, percent=True))
        elif not values:
            names.append(u.clean_label(line))
    return u.ordered({name: value for name, value in zip(names, values) if value is not None})


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("MCP-Mark", extract_mcpmark)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
