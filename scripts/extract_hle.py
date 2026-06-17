#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_hle(url: str) -> u.ScoreMap:
    if "labs.scale.com/leaderboard/humanitys_last_exam" in url:
        text = u.rendered_text(url, wait_ms=3000)
        if "PERFORMANCE COMPARISON" not in text:
            return u.OrderedDict()
        section = text.split("PERFORMANCE COMPARISON", 1)[1]
        if "LEGEND" in section:
            section = section.split("LEGEND", 1)[0]
        lines = [line.strip() for line in section.splitlines() if line.strip()]
        scores: dict[str, float] = {}
        i = 0
        while i < len(lines) - 2:
            if not lines[i].isdigit():
                i += 1
                continue
            model = u.clean_label(lines[i + 1])
            score_index = i + 2
            if score_index < len(lines) and lines[score_index] == "NEW":
                score_index += 1
            score = u.parse_number(lines[score_index], percent=True) if score_index < len(lines) else None
            if model and score is not None:
                scores[model] = score
                i = score_index + 1
            else:
                i += 1
        return u.ordered(scores)

    for df in u.html_tables(url):
        model_col = u.find_col(df, "Model")
        score_col = next((str(c) for c in df.columns if "Accuracy" in str(c)), None)
        if model_col and score_col:
            return u.table_scores(df, model_col, score_col)
    return u.OrderedDict()


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("hle", extract_hle)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
