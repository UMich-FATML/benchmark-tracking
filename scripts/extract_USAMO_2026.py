#!/usr/bin/env python
from __future__ import annotations

import json
from io import StringIO
from urllib.parse import parse_qs, urlparse

import pandas as pd

import utils as u

MINIMAX_M3_BLOG = "https://www.minimax.io/blog/minimax-m3"
MINIMAX_M3_IMAGE = "https://filecdn.minimax.chat/public/img_v3_02128_b7726cd8-879a-4b7a-a9da-db4395ea597g-1780272508686.jpg"
MINIMAX_M3_SOURCES = [MINIMAX_M3_BLOG, MINIMAX_M3_IMAGE]
MINIMAX_M3_USAMO_2026_SCORES = {
    "Claude Opus 4.7": 0.528,
    "Gemini 3.1 Pro Preview": 0.7440000000000001,
    "MiniMax M3": 36 / 42,
    "GPT-5.5 (xhigh)": 0.9821,
}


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


def _score_objects_with_minimax_sources(scores: u.ScoreMap, official_source: str) -> list[dict]:
    objects = []
    labels = sorted(set(scores) | set(MINIMAX_M3_USAMO_2026_SCORES), key=str.casefold)
    for label in labels:
        score = scores[label] if label in scores else MINIMAX_M3_USAMO_2026_SCORES[label]
        sources = [official_source] if label in scores else []
        if label in MINIMAX_M3_USAMO_2026_SCORES:
            sources.extend(source for source in MINIMAX_M3_SOURCES if source not in sources)
        model, harness, effort = u.split_model_parts(label)
        objects.append(
            {
                "model": model,
                "harness": harness,
                "effort": effort,
                "score": score,
                "sources": sources,
            }
        )
    return objects


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    leaderboard = u.leaderboard_for("USAMO 2026")
    row = {
        "name": "USAMO 2026",
        "leaderboard": leaderboard,
        "scores": _score_objects_with_minimax_sources(extract_matharena_report(leaderboard), leaderboard),
    }
    print(u.row_json(u.normalize_score_rows([row])[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
