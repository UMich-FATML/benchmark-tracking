#!/usr/bin/env python
from __future__ import annotations



import utils as u

def extract_pinchbench(url: str) -> u.ScoreMap:
    df = u.first_table_with_columns(url, {"Model", "Avg %"})
    if df is None:
        return u.OrderedDict()

    scores: dict[str, tuple[float, bool]] = {}
    for _, row in df.iterrows():
        raw_model = str(row.get("Model", "")).split("👑", 1)[0]
        model = u.clean_label(raw_model)
        had_fast_suffix = model.endswith("-fast")
        if had_fast_suffix:
            model = model[: -len("-fast")]
        score = u.parse_number(row.get("Avg %"), percent=True)
        if not model or score is None:
            continue
        existing = scores.get(model)
        if existing is None or (existing[1] and not had_fast_suffix):
            scores[model] = (score, had_fast_suffix)
    return u.ordered({model: score for model, (score, _had_fast_suffix) in scores.items()})


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("Pinchbench", extract_pinchbench)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
