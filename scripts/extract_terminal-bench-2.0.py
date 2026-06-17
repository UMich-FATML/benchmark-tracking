#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_terminal_bench(url: str, label: str) -> u.ScoreMap:
    version = "2.1" if label == "2.1" else "2.0"
    tables = u.html_tables(f"https://www.tbench.ai/leaderboard/terminal-bench/{version}")
    for df in tables:
        cols = {str(c) for c in df.columns}
        if {"Agent", "Model", "Accuracy"}.issubset(cols):
            scores = {}
            for _, row in df.iterrows():
                model_name = u.clean_label(row.get("Model"))
                if model_name == "Multiple":
                    continue
                model = u.clean_label(f"{row.get('Agent')} ({model_name})")
                score = u.parse_number(row.get("Accuracy"), percent=True)
                if model and score is not None:
                    scores[model] = score
            return u.ordered(scores)
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("terminal-bench-2.0", lambda url: extract_terminal_bench(url, "2.0"))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
