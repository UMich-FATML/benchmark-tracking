#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_qwen_claw(url: str) -> u.ScoreMap:
    text = u.rendered_text(url, wait_ms=3000)
    return u.parse_ranked_text_block(text, start="12 models", end="SORT")


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("QwenClawBench", extract_qwen_claw)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
