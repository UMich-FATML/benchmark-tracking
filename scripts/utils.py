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
_OPENROUTER_MODEL_INDEX: dict[str, set[str]] | None = None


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


def _display_key(value: str) -> str:
    return _norm_token(value.replace("/", " "))


HARNESS_TOKENS = {
    _norm_token(value): value
    for value in [
        "AIBuildAI",
        "AIDE",
        "AIRA-dojo",
        "BasicAgent",
        "Bash Agent",
        "CAIR MARS",
        "CAIR MARS+",
        "CAIR MLE-STAR-Pro-1.0",
        "CAIR MLE-STAR-Pro-1.5",
        "Claude Code",
        "Codex CLI",
        "Cursor CLI",
        "Famou-Agent",
        "Famou-Agent 2.0",
        "Gemini CLI",
        "Hermes",
        "IterativeAgent",
        "Leeroo",
        "ML-Master",
        "ML-Master 2.0",
        "MLAB",
        "MLEvolve",
        "mini-SWE-agent",
        "Neo multi-agent",
        "OpenCode",
        "OpenClaw",
        "OpenHands",
        "OpenHands CLI",
        "Operand ensemble",
        "QwenPaw",
        "R&D-Agent",
        "Stirrup",
        "Terminus 2",
        "Terminus-2",
        "Thesis",
        "Few Shot",
        "Zero Shot",
    ]
}

EFFORT_PATTERN = re.compile(
    r"^(?:adaptive reasoning,\s*)?(?:minimal|none|low|medium|med|high|xhigh|max|thinking|think|reasoning|nonthinking|nonthink|nothink|max effort|high reasoning|low reasoning|medium reasoning|low verbosity/effort)(?:,\s*reprompted)?$",
    re.I,
)

IGNORED_PAREN_PATTERN = re.compile(
    r"^(?:\d{2}/\d{2}|rank \d+|\d+h limit|mixed|inst\.|agent mode|seed 2\.0|free|on|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]* \d{4})$",
    re.I,
)

MODELISH_PATTERN = re.compile(
    r"(?:claude|gpt|gemini|glm|grok|qwen|kimi|deepseek|minimax|llama|mistral|codestral|oss|o[134]|opus|sonnet|haiku|nemotron|gemma|doubao|hunyuan|seed|mimo|ling|r1|v3|v4|k2|m2|m3)",
    re.I,
)


def canonical_effort(value: str | None) -> str | None:
    if value is None:
        return None
    token = str(value).strip()
    if not token:
        return None
    token = re.sub(r",\s*reprompted$", "", token, flags=re.I).strip()
    token = re.sub(r"^adaptive reasoning,\s*", "", token, flags=re.I).strip()
    normalized = _norm_token(token)
    if normalized in {"minimal"}:
        return "minimal"
    if normalized in {"none"}:
        return "none"
    if normalized in {"low", "lowreasoning", "lowverbosityeffort"}:
        return "low"
    if normalized in {"medium", "med", "mediumreasoning"}:
        return "medium"
    if normalized in {"high", "highreasoning"}:
        return "high"
    if normalized in {"xhigh"}:
        return "xhigh"
    if normalized in {"max", "maxeffort"}:
        return "max"
    if normalized in {"thinking", "think", "reasoning"}:
        return "thinking"
    if normalized in {"nonthinking", "nonthink", "nothink"}:
        return "nonthinking"
    return token.lower()


def _clean_model_label(label: str) -> str:
    model = re.sub(r"<br\s*/?>", " ", str(label), flags=re.I)
    model = model.replace("†", "")
    model = re.sub(r"\(\(([^()]*)\)\)", r"(\1)", model)
    model = re.sub(r"\b(GPT[- ]?\d(?:\.\d+)?)-?\s*\(\s*Codex\s*\)", r"\1-Codex", model, flags=re.I)
    return re.sub(r"\s+", " ", model).strip()


def split_model_parts(label: str) -> tuple[str, str | None, str | None]:
    model = _clean_model_label(str(label))
    harness: str | None = None
    effort: str | None = None

    match = re.match(r"^(Claude Code|Codex CLI|Gemini CLI)\s+w/\s+(.+)$", model, flags=re.I)
    if match:
        harness = HARNESS_TOKENS[_norm_token(match.group(1))]
        model = match.group(2).strip()

    match = re.match(r"^(BasicAgent|IterativeAgent)\s+(.+)$", model, flags=re.I)
    if match and harness is None:
        harness = HARNESS_TOKENS[_norm_token(match.group(1))]
        model = match.group(2).strip()

    while True:
        match = re.search(r"\s+\(([^()]*)\)\s*$", model)
        if not match:
            break
        token = match.group(1).strip()
        token_key = _norm_token(token)
        prefix = model[: match.start()].strip()
        if token_key in HARNESS_TOKENS and harness is None:
            harness = HARNESS_TOKENS[token_key]
            model = prefix
            continue
        if EFFORT_PATTERN.match(token) and effort is None:
            effort = canonical_effort(token)
            model = prefix
            continue
        if IGNORED_PAREN_PATTERN.match(token):
            model = prefix
            continue
        if MODELISH_PATTERN.search(token) and not MODELISH_PATTERN.search(prefix):
            if harness is None:
                harness = prefix
            model = token
            continue
        if harness is None:
            harness = token
            model = prefix
            continue
        break

    return model, harness, effort


def _candidate_model_labels(label: str) -> list[str]:
    text = _clean_model_label(label)
    candidates = [text]
    if "/" in text:
        candidates.append(text.split("/", 1)[1])
    candidates.append(re.sub(r"^(?:OpenAI|Anthropic|Google|Meta|MoonshotAI|Moonshot AI|DeepSeek-AI|DeepSeek|Qwen|xAI|XAI|NVIDIA|ZhipuAI|Zhipu|Z\.ai|Z AI)[/:]\s*", "", text, flags=re.I))
    candidates.append(re.sub(r"^Claude\s+([0-9.]+)\s+(Opus|Sonnet|Haiku)\b", r"Claude \2 \1", text, flags=re.I))
    candidates.append(re.sub(r"\bGPT\s+([0-9])", r"GPT-\1", text, flags=re.I))
    candidates.append(re.sub(r"\bGPT\s+OSS\b", "GPT-OSS", text, flags=re.I))
    candidates.append(re.sub(r"\bO([134])\b", r"o\1", text))
    seen: set[str] = set()
    ordered_candidates: list[str] = []
    for candidate in candidates:
        candidate = re.sub(r"\s+", " ", candidate).strip()
        key = _display_key(candidate)
        if candidate and key not in seen:
            seen.add(key)
            ordered_candidates.append(candidate)
    return ordered_candidates


def _add_index_key(index: dict[str, set[str]], key: str, model_id: str) -> None:
    normalized = _display_key(key)
    if normalized:
        index.setdefault(normalized, set()).add(model_id)


def build_openrouter_model_index(models: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for model in models:
        model_id = str(model.get("id") or "").strip()
        if not model_id:
            continue
        values = [model_id]
        if ":" in model_id:
            values.append(model_id.split(":", 1)[0])
        if "/" in model_id:
            values.append(model_id.split("/", 1)[1])
        for field in ("canonical_slug", "name"):
            value = str(model.get(field) or "").strip()
            if value:
                values.append(value)
                if ":" in value:
                    values.append(value.split(":", 1)[1].strip())
                if "/" in value:
                    values.append(value.split("/", 1)[1])
        for value in values:
            _add_index_key(index, value, model_id)
            for candidate in _candidate_model_labels(value):
                _add_index_key(index, candidate, model_id)

    aliases = {
        "Gemini 3 Pro": "google/gemini-3-pro-preview",
        "Gemini 3 Flash": "google/gemini-3-flash-preview",
        "Gemini 3.1 Pro": "google/gemini-3.1-pro-preview",
        "Gemini 3.1 Pro Preview": "google/gemini-3.1-pro-preview",
        "Gemini 3 Pro Preview": "google/gemini-3-pro-preview",
        "Gemini 3 Flash Preview": "google/gemini-3-flash-preview",
    }
    known_ids = {model_id for ids in index.values() for model_id in ids}
    for alias, model_id in aliases.items():
        if model_id in known_ids:
            _add_index_key(index, alias, model_id)
    return index


def fetch_openrouter_models() -> list[dict[str, Any]]:
    payload = SESSION.get("https://openrouter.ai/api/v1/models?output_modalities=all", timeout=30).json()
    return list(payload.get("data", []))


def openrouter_model_index() -> dict[str, set[str]]:
    global _OPENROUTER_MODEL_INDEX
    if _OPENROUTER_MODEL_INDEX is None:
        _OPENROUTER_MODEL_INDEX = build_openrouter_model_index(fetch_openrouter_models())
    return _OPENROUTER_MODEL_INDEX


def normalize_model_id(label: str, index: Mapping[str, set[str]]) -> str | None:
    for candidate in _candidate_model_labels(label):
        ids = index.get(_display_key(candidate), set())
        if len(ids) == 1:
            return next(iter(ids))
    return None


def normalize_score_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    index: Mapping[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    index = index or openrouter_model_index()
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        normalized_scores: list[dict[str, Any]] = []
        for score in row.get("scores", []):
            model, parsed_harness, parsed_effort = split_model_parts(str(score.get("model") or ""))
            if " + " in model:
                exact_model_id = normalize_model_id(model, index)
                if exact_model_id is None:
                    continue
                model_id = exact_model_id
            else:
                model_id = normalize_model_id(model, index)
                if model_id is None:
                    continue

            effort = canonical_effort(score.get("effort")) or parsed_effort
            obj = dict(score)
            obj["model"] = model_id
            obj["harness"] = score.get("harness") or parsed_harness
            obj["effort"] = effort
            normalized_scores.append(obj)
        normalized_row = dict(row)
        normalized_row["scores"] = normalized_scores
        normalized_rows.append(normalized_row)
    return normalized_rows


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
    index: Mapping[str, set[str]] | None = None,
) -> None:
    leaderboard = leaderboard or leaderboard_for(name)
    scores = safe_extract(name, extraction_url or leaderboard, extractor)
    row = make_score_row(name, leaderboard, scores, sources=sources or [leaderboard])
    print(row_json(normalize_score_rows([row], index=index)[0]))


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
