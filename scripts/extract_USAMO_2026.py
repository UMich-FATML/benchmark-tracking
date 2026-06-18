#!/usr/bin/env python
from __future__ import annotations

import json
from io import StringIO
from urllib.parse import parse_qs, urlparse

import pandas as pd

import utils as u


def _competition_id(url: str) -> str:
    parsed = urlparse(url)
    query_comp = parse_qs(parsed.query).get("comp", [None])[0]
    if query_comp:
        return query_comp
    return "usamo--usamo_2026"


def _clean_matharena_model(value: object) -> str:
    return u.clean_label(str(value).replace("⚠️", "").replace("⚠", ""))


def extract_matharena_report(url: str) -> u.ScoreMap:
    competition_id = _competition_id(url)
    payload = json.loads(u.fetch_text(f"https://matharena.ai/competition_tables/{competition_id}"))
    tables = pd.read_html(StringIO(payload["table"]))
    if not tables:
        return u.ordered({})

    df = tables[0]
    model_col = u.find_col(df, "Model Name")
    score_col = u.find_col(df, "Accuracy (± 95% CI)") or u.find_col(df, "Accuracy")
    if not model_col or not score_col:
        return u.ordered({})

    scores: dict[str, float] = {}
    for _, row in df.iterrows():
        model = _clean_matharena_model(row.get(model_col))
        score = u.normalize_score(row.get(score_col), percent=True)
        if model and score is not None:
            scores[model] = score
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("USAMO 2026", extract_matharena_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
