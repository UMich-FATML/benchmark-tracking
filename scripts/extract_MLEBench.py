#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_mle_bench(url: str) -> u.ScoreMap:
    for df in u.html_tables(url):
        cols = {str(c) for c in df.columns}
        agent_col = "Agent" if "Agent" in cols else None
        llm_col = "LLM(s) used" if "LLM(s) used" in cols else "LLM" if "LLM" in cols else None
        score_col = "All (%)" if "All (%)" in cols else "Overall" if "Overall" in cols else None
        if agent_col and llm_col and score_col:
            scores: dict[str, float] = {}
            for _, row in df.iterrows():
                agent = u.clean_label(row.get(agent_col))
                llm = u.clean_label(row.get(llm_col))
                score = u.normalize_score(row.get(score_col), percent=True)
                if agent and llm and score is not None:
                    scores[f"{llm} ({agent})"] = score
            return u.ordered(scores)
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("MLEBench", extract_mle_bench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
