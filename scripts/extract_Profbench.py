#!/usr/bin/env python
from __future__ import annotations

import json

import utils as u

def extract_profbench(url: str) -> u.ScoreMap:
    artifact = "https://huggingface.co/spaces/nvidia/ProfBench/resolve/main/llm_judge_results.jsonl"
    scores = {}
    for line in u.fetch_text(artifact).splitlines():
        item = json.loads(line)
        score = u.parse_number(item.get("Overall"), percent=True)
        if score is not None:
            scores[u.clean_label(item.get("Model"))] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("Profbench", extract_profbench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
