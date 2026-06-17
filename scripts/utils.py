#!/usr/bin/env python
"""Generic helpers for benchmark score extractor scripts."""

from __future__ import annotations

import json
import math
import re
import sys
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TRACKING = ROOT / "docs" / "benchmark-tracking.md"
OUTPUT = ROOT / "data" / "scores.jsonl"

HEADERS = {"User-Agent": "benchmark-tracking-cleanup/1.0"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

ScoreMap = OrderedDict[str, float]


def parse_benchmark_links(path: Path | None = None) -> list[dict[str, str]]:
    path = path or TRACKING
    rows: list[dict[str, str]] = []
    pattern = re.compile(r"^\|\s*\[([^\]]+)\]\((https?://[^)]+)\)")
    for line in path.read_text().splitlines():
        match = pattern.search(line)
        if match:
            rows.append({"name": match.group(1), "leaderboard": match.group(2)})
    return rows


def leaderboard_for(name: str, *, path: Path | None = None) -> str:
    leaderboards = {row["name"]: row["leaderboard"] for row in parse_benchmark_links(path)}
    if name not in leaderboards:
        raise KeyError(f"{name!r} does not appear in {(path or TRACKING).relative_to(ROOT)}")
    return leaderboards[name]


def fetch_text(url: str) -> str:
    response = SESSION.get(url, timeout=30)
    response.raise_for_status()
    return response.text


def html_tables(url: str) -> list[pd.DataFrame]:
    text = fetch_text(url)
    try:
        return pd.read_html(StringIO(text))
    except ValueError:
        return []


def rendered_text(url: str, *, wait_ms: int = 3000, clicks: list[str] | None = None) -> str:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=45_000)
        page.wait_for_timeout(wait_ms)
        for label in clicks or []:
            try:
                page.get_by_text(label, exact=False).first.click(timeout=5_000)
                page.wait_for_timeout(wait_ms)
            except Exception:
                pass
        text = page.locator("body").inner_text(timeout=10_000)
        browser.close()
    return text


def rendered_tables(url: str, *, wait_ms: int = 3000, clicks: list[str] | None = None) -> list[pd.DataFrame]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=45_000)
        page.wait_for_timeout(wait_ms)
        for label in clicks or []:
            try:
                page.get_by_text(label, exact=False).first.click(timeout=5_000)
                page.wait_for_timeout(wait_ms)
            except Exception:
                pass
        html = page.content()
        browser.close()
    try:
        return pd.read_html(StringIO(html))
    except ValueError:
        return []


def clean_label(value: Any) -> str:
    text = str(value).replace("\xa0", " ").strip()
    text = re.sub(r"[\U00010000-\U0010ffff]", "", text)
    text = re.sub(r"(New|Reported\?)$", "", text).strip()
    text = re.split(r"[👑📊🔍✓★]", text)[0].strip()
    text = re.sub(r"^(Gemini|Minimax|OpenAI) ?icon", "", text).strip()
    text = re.sub(r"^Claude(?=Opus|Sonnet|Haiku)", "Claude ", text).strip()
    text = re.sub(r"^Gemini(?=Gemini)", "", text).strip()
    text = re.sub(r"^DeepSeek(?=DeepSeek)", "", text).strip()
    text = re.sub(r"^Minimax(?=MiniMax)", "", text).strip()
    text = re.sub(r"^(MoonshotAI|OpenAI|Zhipu)(?=[A-Z])", "", text).strip()
    text = re.sub(r"^(Claude|DeepSeek|Grok|Kimi) \1-", r"\1-", text).strip()
    text = re.sub(r"^ChatGLM GLM-", "GLM-", text).strip()
    text = re.sub(r"(?<!\s)(OpenHands|Claude Code|Gemini CLI|Codex)$", r" (\1)", text).strip()
    providers = [
        "Alibaba",
        "Anthropic",
        "DeepSeek",
        "Google",
        "Meta",
        "MiniMax",
        "Moonshot AI",
        "NVIDIA",
        "OpenAI",
        "SapiensAI",
        "SenseTime",
        "Tencent",
        "Xiaomi",
        "Zhipu AI",
        "xAI",
    ]
    for provider in providers:
        text = re.sub(rf"(?<!\s){re.escape(provider)}$", "", text).strip()
    return re.sub(r"\s+", " ", text)


def normalize_score(value: Any, *, percent: bool | None = None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan" or text in {"-", "--"}:
        return None
    text = re.split(r"\s*(?:±|\[|\()", text, maxsplit=1)[0]
    text = text.replace("$", "").replace(",", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    number = float(match.group(0))
    if percent is True or (percent is None and "%" in str(value)):
        number /= 100.0
    return number


def parse_number(value: Any, *, percent: bool = False) -> float | None:
    return normalize_score(value, percent=percent or ("%" in str(value)))


def ordered(scores: dict[str, float]) -> ScoreMap:
    return OrderedDict((key, scores[key]) for key in sorted(scores, key=str.casefold))


def table_scores(
    df: pd.DataFrame,
    model_col: str,
    score_col: str,
    *,
    percent: bool = True,
    harness_col: str | None = None,
) -> ScoreMap:
    scores: dict[str, float] = {}
    for _, row in df.iterrows():
        model = clean_label(row.get(model_col))
        score = normalize_score(row.get(score_col), percent=percent)
        if not model or score is None:
            continue
        if harness_col:
            harness = clean_label(row.get(harness_col))
            if harness:
                model = f"{model} ({harness})"
        scores[model] = score
    return ordered(scores)


def find_col(df: pd.DataFrame, target: str) -> str | None:
    normalized_target = target.lower().replace("\xa0", " ")
    for col in df.columns:
        normalized = str(col).lower().replace("\xa0", " ")
        if normalized == normalized_target:
            return str(col)
    return None


def first_table_with_columns(url: str, columns: set[str]) -> pd.DataFrame | None:
    for df in html_tables(url):
        names = {str(c) for c in df.columns}
        if columns.issubset(names):
            return df
    return None


def parse_ranked_text_block(text: str, *, start: str, end: str | None = None) -> ScoreMap:
    if start in text:
        text = text.split(start, 1)[1]
    if end and end in text:
        text = text.split(end, 1)[0]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    scores: dict[str, float] = {}
    i = 0
    while i < len(lines) - 3:
        rank = lines[i].lstrip("#")
        if rank.isdigit():
            model = clean_label(lines[i + 1])
            score = normalize_score(lines[i + 2], percent=True)
            if score is None and i + 3 < len(lines) and lines[i + 3] == "%":
                score = normalize_score(lines[i + 2] + "%", percent=True)
            if model and score is not None and not model.lower().startswith("loading"):
                scores[model] = score
        i += 1
    return ordered(scores)


def _norm_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


HARNESS_TOKENS = {
    _norm_token(value): value
    for value in [
        "BasicAgent",
        "Bash Agent",
        "Claude Code",
        "Codex CLI",
        "Gemini CLI",
        "IterativeAgent",
        "mini-SWE-agent",
        "OpenCode",
        "OpenHands",
        "OpenHands CLI",
        "Stirrup",
        "Terminus 2",
        "Terminus-2",
        "Few Shot",
        "Zero Shot",
    ]
}

EFFORT_PATTERN = re.compile(
    r"^(?:adaptive reasoning,\s*)?(?:minimal|none|low|medium|med|high|xhigh|max|thinking|nonthinking|max effort)(?:,\s*reprompted)?$",
    re.I,
)


def split_model_parts(label: str) -> tuple[str, str | None, str | None]:
    model = str(label).strip()
    harness: str | None = None
    effort: str | None = None

    while True:
        match = re.search(r"\s+\(([^()]*)\)\s*$", model)
        if not match:
            break
        token = match.group(1).strip()
        token_key = _norm_token(token)
        if token_key in HARNESS_TOKENS and harness is None:
            harness = HARNESS_TOKENS[token_key]
            model = model[: match.start()].strip()
            continue
        if EFFORT_PATTERN.match(token) and effort is None:
            effort = token
            model = model[: match.start()].strip()
            continue
        break

    return model, harness, effort


def make_score_objects(scores: Mapping[str, float], *, sources: Sequence[str] | None = None) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for label, score in scores.items():
        model, harness, effort = split_model_parts(label)
        obj = {"model": model, "harness": harness, "effort": effort, "score": score}
        if sources is not None:
            obj["sources"] = list(sources)
        objects.append(obj)
    return objects


def make_score_row(
    name: str,
    leaderboard: str,
    scores: Mapping[str, float],
    *,
    sources: Sequence[str] | None = None,
) -> dict[str, Any]:
    return {"name": name, "leaderboard": leaderboard, "scores": make_score_objects(scores, sources=sources)}


def safe_extract(name: str, leaderboard: str, extractor: Any) -> ScoreMap:
    print(f"extracting {name}...", file=sys.stderr, flush=True)
    try:
        return extractor(leaderboard)
    except Exception as exc:
        print(f"{name}: extractor failed: {exc}", file=sys.stderr, flush=True)
        return OrderedDict()


def emit_score_row(
    name: str,
    extractor: Any,
    *,
    leaderboard: str | None = None,
    extraction_url: str | None = None,
    sources: Sequence[str] | None = None,
) -> None:
    leaderboard = leaderboard or leaderboard_for(name)
    scores = safe_extract(name, extraction_url or leaderboard, extractor)
    print(row_json(make_score_row(name, leaderboard, scores, sources=sources or [leaderboard])))


def row_json(row: Mapping[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def write_scores_jsonl(rows: Iterable[dict[str, Any]], path: Path = OUTPUT) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n"
    )


def reject_cli_args(script_name: str | None = None) -> int | None:
    if len(sys.argv) <= 1:
        return None
    print(f"{script_name or Path(sys.argv[0]).name} does not accept CLI args", file=sys.stderr)
    return 2
