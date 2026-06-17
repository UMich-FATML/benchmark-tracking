#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_vibe(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=3000, clicks=["SEE 52 MORE MODELS"])
    return u.parse_ranked_text_block(text, start="Systems (62)", end="Best Performing")


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("VIBE-v2", extract_vibe)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
