#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_vitabench(url: str) -> u.ScoreMap:
    scores: dict[str, float] = {}
    for df in u.html_tables(url):
        flat_cols = [
            " ".join(str(part) for part in col if str(part) != "nan").strip()
            if isinstance(col, tuple)
            else str(col)
            for col in df.columns
        ]
        df = df.copy()
        df.columns = flat_cols
        model_col = next((c for c in df.columns if "Models" in c), None)
        score_col = next((c for c in df.columns if "Cross-Scenarios" in c and "Avg@4" in c), None)
        if not model_col or not score_col:
            continue
        for _, row in df.iterrows():
            model = u.clean_label(row.get(model_col))
            score = u.parse_number(row.get(score_col), percent=True)
            if model and model not in {"Models", "Thinking Models", "Non-Thinking Models"} and score is not None:
                scores[model] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("Vitabench", extract_vitabench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
