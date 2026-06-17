#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_paperbench(url: str) -> u.ScoreMap:
    tables = u.html_tables(url)
    for df in tables:
        cols = {str(c) for c in df.columns}
        if {"Agent", "Score (%)"}.issubset(cols):
            scores: dict[str, float] = {}
            for _, row in df.iterrows():
                agent = u.clean_label(row.get("Agent"))
                score = u.normalize_score(row.get("Score (%)"), percent=True)
                if not agent or score is None:
                    continue
                for harness in ("BasicAgent", "IterativeAgent"):
                    prefix = f"{harness} "
                    if agent.startswith(prefix):
                        model = agent.removeprefix(prefix).strip()
                        if model:
                            scores[f"{model} ({harness})"] = score
                        break
            return u.ordered(scores)
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("PaperBench", extract_paperbench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
