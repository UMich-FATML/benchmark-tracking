#!/usr/bin/env python
from __future__ import annotations

import json

import utils as u

PROFBENCH_RESULTS = "https://huggingface.co/spaces/nvidia/ProfBench/resolve/main/llm_judge_results.jsonl"


def extract_profbench(url: str) -> u.ScoreMap:
    scores = {}
    for line in u.fetch_text(PROFBENCH_RESULTS).splitlines():
        item = json.loads(line)
        score = u.parse_number(item.get("Overall"), percent=True)
        if score is not None:
            scores[u.clean_label(item.get("Model"))] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row(
        "ProfBench",
        extract_profbench,
        leaderboard="https://huggingface.co/spaces/nvidia/ProfBench",
        sources=[PROFBENCH_RESULTS],
    )
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
