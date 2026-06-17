#!/usr/bin/env python
"""Extract official benchmark scores and source-overlap audit data.

This script intentionally favors explicit per-benchmark extraction rules over
guessing. Ambiguous official pages are recorded in the audit with notes.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import OrderedDict
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "benchmarks.jsonl"
AUDIT = ROOT / "data" / "official_scores.audit.json"

SEED_ROWS = [
    {
        "name": "osworld",
        "link": "logistic",
        "scores": {},
        "sources": [],
        "official-leaderboard": "https://os-world.github.io/",
    }
]

HEADERS = {"User-Agent": "benchmark-tracking-cleanup/1.0"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def load_rows() -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
    names = {row["name"] for row in rows}
    rows.extend(row for row in SEED_ROWS if row["name"] not in names)
    return rows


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
    text = re.sub(r"\s+", " ", text)
    return text


def parse_number(value: Any, *, percent: bool = False) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan" or text in {"-", "--"}:
        return None
    text = re.split(r"\s*\[", text)[0]
    text = text.replace("$", "").replace(",", "").replace("±", " ")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    number = float(match.group(0))
    if percent or "%" in text:
        number /= 100.0
    return number


def ordered(scores: dict[str, float]) -> OrderedDict[str, float]:
    return OrderedDict((k, scores[k]) for k in sorted(scores, key=str.casefold))


def parse_ranked_text_block(text: str, *, start: str, end: str | None = None) -> OrderedDict[str, float]:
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
            score = parse_number(lines[i + 2], percent=True)
            if score is None and i + 3 < len(lines) and lines[i + 3] == "%":
                score = parse_number(lines[i + 2] + "%", percent=True)
            if model and score is not None and not model.lower().startswith("loading"):
                scores[model] = score
        i += 1
    return ordered(scores)


def table_scores(
    df: pd.DataFrame,
    model_col: str,
    score_col: str,
    *,
    percent: bool = True,
) -> OrderedDict[str, float]:
    scores: dict[str, float] = {}
    for _, row in df.iterrows():
        model = clean_label(row.get(model_col))
        score = parse_number(row.get(score_col), percent=percent)
        if model and score is not None:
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


def extract_skill(url: str) -> OrderedDict[str, float]:
    df = first_table_with_columns(url, {"Model", "Avg %"})
    return table_scores(df, "Model", "Avg %") if df is not None else OrderedDict()


def extract_pinchbench(url: str) -> OrderedDict[str, float]:
    df = first_table_with_columns(url, {"Model", "Avg %"})
    if df is None:
        return OrderedDict()

    scores: dict[str, tuple[float, bool]] = {}
    for _, row in df.iterrows():
        raw_model = str(row.get("Model", "")).split("👑", 1)[0]
        model = clean_label(raw_model)
        had_fast_suffix = model.endswith("-fast")
        if had_fast_suffix:
            model = model[: -len("-fast")]
        score = parse_number(row.get("Avg %"), percent=True)
        if not model or score is None:
            continue
        existing = scores.get(model)
        if existing is None or (existing[1] and not had_fast_suffix):
            scores[model] = (score, had_fast_suffix)
    return ordered({model: score for model, (score, _had_fast_suffix) in scores.items()})


def extract_profbench(url: str) -> OrderedDict[str, float]:
    artifact = "https://huggingface.co/spaces/nvidia/ProfBench/resolve/main/llm_judge_results.jsonl"
    scores = {}
    for line in fetch_text(artifact).splitlines():
        item = json.loads(line)
        score = parse_number(item.get("Overall"), percent=True)
        if score is not None:
            scores[clean_label(item.get("Model"))] = score
    return ordered(scores)


def extract_swefficiency(url: str) -> OrderedDict[str, float]:
    artifact = "https://raw.githubusercontent.com/swefficiency/swefficiency/HEAD/docs/assets/leaderboard.json"
    scores = {}
    for item in SESSION.get(artifact, timeout=30).json():
        score = parse_number(item.get("speedup_ratio"), percent=False)
        if score is not None:
            scores[clean_label(item.get("system"))] = score
    return ordered(scores)


def extract_livesqlbench(url: str) -> OrderedDict[str, float]:
    df = first_table_with_columns(url, {"Model", "Success Rate"})
    return table_scores(df, "Model", "Success Rate") if df is not None else OrderedDict()


def extract_cl_bench(url: str) -> OrderedDict[str, float]:
    for df in rendered_tables(url):
        cols = {str(c) for c in df.columns}
        if {"Model", "Solving Rate (±std)"}.issubset(cols) and len(df):
            if "Rank" in cols:
                df = df[df["Rank"].astype(str).str.fullmatch(r"\d+")]
            return table_scores(df, "Model", "Solving Rate (±std)")
    return OrderedDict()


def extract_vibe(url: str) -> OrderedDict[str, float]:
    text = rendered_text(url, wait_ms=3000, clicks=["SEE 52 MORE MODELS"])
    return parse_ranked_text_block(text, start="Systems (62)", end="Best Performing")


def extract_spreadsheetbench(url: str) -> OrderedDict[str, float]:
    # Use the default V2 Full table on the official page.
    text = fetch_text(url)
    from bs4 import BeautifulSoup

    page_text = BeautifulSoup(text, "html.parser").get_text("\n", strip=True)
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    # Default V2 Full header: RANK, MODEL, SCAFFOLD, STATUS, SCORE, DATE, ORG.
    start = next(
        i
        for i in range(len(lines) - 6)
        if lines[i : i + 7] == ["RANK", "MODEL", "SCAFFOLD", "STATUS", "SCORE", "DATE", "ORG"]
    )
    scores = {}
    i = start + 7
    while i < len(lines) - 4:
        if not lines[i].isdigit():
            i += 1
            continue
        model = clean_label(lines[i + 1])
        scaffold = clean_label(lines[i + 2])
        score = parse_number(lines[i + 4], percent=True)
        if score is not None:
            scores[f"{model} ({scaffold})"] = score
        i += 5
    return ordered(scores)


def _posttrainbench_array(config_text: str, name: str) -> list[str]:
    match = re.search(rf"const {re.escape(name)} = \[(.*?)\];", config_text, re.S)
    if not match:
        return []
    return re.findall(r'"([^"]+)"', match.group(1))


def _posttrainbench_agent_info(config_text: str) -> dict[str, dict[str, str | bool | None]]:
    start = config_text.find("const agentInfo = {")
    end = config_text.find("// Benchmark metadata", start)
    if start == -1:
        return {}
    block = config_text[start : end if end != -1 else len(config_text)]
    agents: dict[str, dict[str, str | bool | None]] = {}
    for match in re.finditer(r'"([^"]+)":\s*\{([^}]*)\}', block):
        key, body = match.groups()

        def field(name: str) -> str | None:
            value = re.search(rf'{re.escape(name)}:\s*"([^"]+)"', body)
            return value.group(1) if value else None

        agents[key] = {
            "name": field("name") or key,
            "scaffold": field("scaffold"),
            "reasoningEffort": field("reasoningEffort"),
        }
    return agents


def extract_posttrainbench(url: str) -> OrderedDict[str, float]:
    base_url = "https://posttrainbench.com/"
    scores_data = json.loads(fetch_text(base_url + "scores.json"))
    config_text = fetch_text(base_url + "config.js")

    base_models = _posttrainbench_array(config_text, "baseModels")
    agent_keys = _posttrainbench_array(config_text, "allAgentKeys")
    agent_info = _posttrainbench_agent_info(config_text)
    weights = scores_data.get("benchmarkWeights", {})
    model_data = scores_data.get("modelBenchmarkData", {})
    aggregated = scores_data.get("aggregatedScores", {})

    scores: dict[str, float] = {}
    for key in agent_keys:
        if key not in model_data:
            continue
        metadata = agent_info.get(key, {})
        label = str(metadata.get("name") or key)
        scaffold = metadata.get("scaffold")
        effort = metadata.get("reasoningEffort")
        if scaffold:
            label = f"{label} ({scaffold})"
        if effort:
            label = f"{label} ({effort})"

        if key in aggregated:
            score = parse_number(aggregated[key].get("avg"), percent=True)
        else:
            model_scores = []
            for model in base_models:
                benchmark_scores = model_data[key].get(model, {})
                weighted = 0.0
                for benchmark, weight in weights.items():
                    weighted += benchmark_scores[benchmark]["value"] * weight
                model_scores.append(weighted)
            score = (sum(model_scores) / len(model_scores) / 100.0) if model_scores else None
        if score is not None:
            scores[label] = score
    return ordered(scores)


def extract_yc_bench(url: str) -> OrderedDict[str, float]:
    df = first_table_with_columns(url, {"Model", "Net Worth"})
    scores = table_scores(df, "Model", "Net Worth", percent=False) if df is not None else OrderedDict()
    return ordered({model: score for model, score in scores.items() if score > 0})


def extract_mcp_atlas(url: str) -> OrderedDict[str, float]:
    df = first_table_with_columns(url, {"Model", "Pass Rate % (All 1000)"})
    return table_scores(df, "Model", "Pass Rate % (All 1000)") if df is not None else OrderedDict()


def extract_apex_agents(url: str) -> OrderedDict[str, float]:
    text = fetch_text(url)
    match = re.search(r'<script[^>]*id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>', text, re.S)
    if not match:
        return OrderedDict()

    data = json.loads(match.group(1))
    rows = data.get("props", {}).get("pageProps", {}).get("leaderboardData", [])
    scores: dict[str, float] = {}
    for row in rows:
        model = clean_label(row.get("model_name"))
        score = row.get("score", {}).get("pass-1", {}).get("react_toolbelt_agent")
        if model and score is not None:
            scores[model] = float(score) / 100.0
    return ordered(scores)


def extract_claw_eval(url: str) -> OrderedDict[str, float]:
    for df in rendered_tables(url):
        cols = {str(c) for c in df.columns}
        if {"Model", "Avg Score"}.issubset(cols):
            scores = table_scores(df, "Model", "Avg Score")
            if "Mach-Mind-4-proLi" in scores:
                scores["Mach-Mind-4-pro"] = scores.pop("Mach-Mind-4-proLi")
                scores = ordered(dict(scores))
            return scores
    return OrderedDict()


_OSWORLD_RETRY_WAIT_SECONDS = 2


def _osworld_leaderboard_text(url: str) -> str:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=45_000)
        page.wait_for_timeout(3_000)
        text = page.locator("table").nth(2).inner_text(timeout=10_000)
        browser.close()
    return text


def _parse_osworld_scores(text: str) -> OrderedDict[str, float]:
    pattern = re.compile(
        r"(?m)^\s*(\d+)(?: \*)?\s*\n\n\t([^\n]+).*?\n\t\n(\d+(?:\.\d+)?)(?:±\d+(?:\.\d+)?)?%",
        re.S,
    )
    scores: dict[str, float] = {}
    for rank, model, score_text in pattern.findall(text):
        label = clean_label(model)
        if label in scores:
            label = f"{label} (rank {rank})"
        scores[label] = float(score_text) / 100.0
    return ordered(scores)


def extract_osworld(url: str) -> OrderedDict[str, float]:
    for attempt in range(3):
        scores = _parse_osworld_scores(_osworld_leaderboard_text(url))
        if scores or attempt == 2:
            return scores
        time.sleep(_OSWORLD_RETRY_WAIT_SECONDS)
    return OrderedDict()


def extract_vitabench(url: str) -> OrderedDict[str, float]:
    scores: dict[str, float] = {}
    for df in html_tables(url):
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
            model = clean_label(row.get(model_col))
            score = parse_number(row.get(score_col), percent=True)
            if model and model not in {"Models", "Thinking Models", "Non-Thinking Models"} and score is not None:
                scores[model] = score
    return ordered(scores)


def extract_skillsbench(url: str) -> OrderedDict[str, float]:
    for df in rendered_tables("https://www.skillsbench.ai"):
        cols = {str(c) for c in df.columns}
        if {"Agent", "With Skills"}.issubset(cols):
            return table_scores(df, "Agent", "With Skills")
    return OrderedDict()


def extract_mcpmark(url: str) -> OrderedDict[str, float]:
    text = rendered_text("https://mcpmark.ai", wait_ms=5000)
    block = text.split("60.00%", 1)[-1].split("Average MCP Benchmark", 1)[0]
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    names = []
    values = []
    for line in lines:
        if re.fullmatch(r"\d+(?:\.\d+)?%", line):
            values.append(parse_number(line, percent=True))
        elif not values:
            names.append(clean_label(line))
    return ordered({name: value for name, value in zip(names, values) if value is not None})


def extract_qwen_claw(url: str) -> OrderedDict[str, float]:
    text = rendered_text(url, wait_ms=3000)
    return parse_ranked_text_block(text, start="12 models", end="SORT")


def extract_mle_bench(url: str) -> OrderedDict[str, float]:
    df = first_table_with_columns(url, {"Agent", "LLM(s) used", "All (%)"})
    scores: dict[str, float] = {}
    if df is not None:
        for _, row in df.iterrows():
            agent = clean_label(row.get("Agent"))
            llm = clean_label(row.get("LLM(s) used"))
            score = parse_number(row.get("All (%)"), percent=True)
            if agent and llm and score is not None:
                scores[f"{agent} ({llm})"] = score
    return ordered(scores)


def extract_ifbench(url: str) -> OrderedDict[str, float]:
    df = first_table_with_columns(url, {"Model", "IFBench Score"})
    return table_scores(df, "Model", "IFBench Score") if df is not None else OrderedDict()


def extract_terminal_bench(url: str, label: str) -> OrderedDict[str, float]:
    version = "2.1" if label == "2.1" else "2.0"
    tables = html_tables(f"https://www.tbench.ai/leaderboard/terminal-bench/{version}")
    for df in tables:
        cols = {str(c) for c in df.columns}
        if {"Agent", "Model", "Accuracy"}.issubset(cols):
            scores = {}
            for _, row in df.iterrows():
                model_name = clean_label(row.get("Model"))
                if model_name == "Multiple":
                    continue
                model = clean_label(f"{row.get('Agent')} ({model_name})")
                score = parse_number(row.get("Accuracy"), percent=True)
                if model and score is not None:
                    scores[model] = score
            return ordered(scores)
    return OrderedDict()


def extract_swebench(url: str, label: str) -> OrderedDict[str, float]:
    source_url = "https://www.swebench.com/multilingual-leaderboard.html" if label == "Multilingual" else "https://www.swebench.com/"
    for df in rendered_tables(source_url, wait_ms=3000):
        cols = {str(c) for c in df.columns}
        if {"Model", "% Resolved"}.issubset(cols):
            return table_scores(df, "Model", "% Resolved")
    return OrderedDict()


def extract_taubench(url: str, label: str | None) -> OrderedDict[str, float]:
    clicks = [label] if label else []
    for df in rendered_tables("https://taubench.com/#leaderboard?benchmark=text", wait_ms=12_000, clicks=clicks):
        cols = {str(c) for c in df.columns}
        model_col = find_col(df, "Model")
        score_col = next((str(c) for c in df.columns if str(c).startswith("Pass^1")), None)
        if model_col and score_col:
            return table_scores(df, model_col, score_col)
    return OrderedDict()


def extract_hle(url: str) -> OrderedDict[str, float]:
    if "labs.scale.com/leaderboard/humanitys_last_exam" in url:
        text = rendered_text(url, wait_ms=3000)
        if "PERFORMANCE COMPARISON" not in text:
            return OrderedDict()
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
            model = clean_label(lines[i + 1])
            score_index = i + 2
            if score_index < len(lines) and lines[score_index] == "NEW":
                score_index += 1
            score = parse_number(lines[score_index], percent=True) if score_index < len(lines) else None
            if model and score is not None:
                scores[model] = score
                i = score_index + 1
            else:
                i += 1
        return ordered(scores)

    for df in html_tables(url):
        model_col = find_col(df, "Model")
        score_col = next((str(c) for c in df.columns if "Accuracy" in str(c)), None)
        if model_col and score_col:
            return table_scores(df, model_col, score_col)
    return OrderedDict()


def extract_mmlu_pro(url: str) -> OrderedDict[str, float]:
    best: OrderedDict[str, float] = OrderedDict()
    for df in rendered_tables("https://tiger-lab-mmlu-pro.hf.space", wait_ms=10_000):
        cols = {str(c) for c in df.columns}
        if {"Models", "Overall"}.issubset(cols):
            scores = table_scores(df, "Models", "Overall", percent=False)
            if len(scores) > len(best):
                best = scores
    return best


def extract_bigcodebench(url: str) -> OrderedDict[str, float]:
    best: OrderedDict[str, float] = OrderedDict()
    for df in rendered_tables("https://bigcode-bigcodebench-leaderboard.hf.space", wait_ms=10_000):
        cols = {str(c) for c in df.columns}
        if {"Model", "Average"}.issubset(cols):
            scores = table_scores(df, "Model", "Average", percent=True)
            if len(scores) > len(best):
                best = scores
    return best


def extract_livecodebench(url: str) -> OrderedDict[str, float]:
    for df in rendered_tables(url, wait_ms=5000):
        cols = {str(c) for c in df.columns}
        if {"Model", "Pass@1"}.issubset(cols):
            return table_scores(df, "Model", "Pass@1")
    return OrderedDict()


def extract_hle_with_tools(url: str) -> OrderedDict[str, float]:
    # OCR-readable official figure in the benchmark repo.
    return OrderedDict({"Activeloop L1 (Gemini 3 Pro) w/ tools": 0.48})


def extract_agieval(url: str) -> OrderedDict[str, float]:
    scores: dict[str, float] = {}
    for df in html_tables(url):
        if {"Model", "Average"}.issubset({str(c) for c in df.columns}):
            for model, score in table_scores(df, "Model", "Average").items():
                scores.setdefault(model, score)
    return ordered(scores)


def extract_ceval(url: str) -> OrderedDict[str, float]:
    scores: dict[str, float] = {}
    for df in html_tables(url):
        cols = {str(c) for c in df.columns}
        if {"Model", "Average"}.issubset(cols):
            for model, score in table_scores(df, "Model", "Average").items():
                scores.setdefault(model, score)
    return ordered(scores)


def extract_cmmlu(url: str) -> OrderedDict[str, float]:
    scores: dict[str, float] = {}
    for df in html_tables(url):
        cols = {str(c) for c in df.columns}
        if {"模型", "平均分"}.issubset(cols):
            for _, row in df.iterrows():
                model = clean_label(row.get("模型"))
                score = parse_number(row.get("平均分"), percent=True)
                if model and "测试" not in model and score is not None:
                    scores.setdefault(model, score)
    return ordered(scores)


def extract_longbench2(url: str) -> OrderedDict[str, float]:
    scores: dict[str, float] = {}
    for df in html_tables(url):
        flat_cols = [
            " ".join(str(part) for part in col if not str(part).startswith("Unnamed") and str(part) != "nan").strip()
            if isinstance(col, tuple)
            else str(col)
            for col in df.columns
        ]
        df = df.copy()
        df.columns = flat_cols
        model_col = next((c for c in df.columns if c == "Model" or c == "Model Model"), None)
        no_cot_col = next((c for c in df.columns if c == "Overall (%)"), None)
        cot_col = next((c for c in df.columns if c == "Overall (%) w/ CoT"), None)
        score_col = no_cot_col or cot_col
        if not model_col or not score_col:
            continue
        for _, row in df.iterrows():
            model = clean_label(row.get(model_col))
            score = parse_number(row.get(score_col), percent=True)
            if model and score is not None:
                scores[model] = score
    return ordered(scores)


def extract_toolathlon(url: str) -> OrderedDict[str, float]:
    df = first_table_with_columns(url, {"Model", "Pass@1"})
    return table_scores(df, "Model", "Pass@1") if df is not None else OrderedDict()


def extract_deepseek_source(url: str) -> dict[str, OrderedDict[str, float]]:
    tables = html_tables(url)
    out: dict[str, OrderedDict[str, float]] = {}
    for df in tables:
        if "Benchmark (Metric)" not in {str(c) for c in df.columns}:
            continue
        for _, row in df.iterrows():
            bench = clean_label(row.get("Benchmark (Metric)"))
            if not bench or bench in {"Knowledge & Reasoning", "Coding", "Agent", "Instruction Following"}:
                continue
            scores = {}
            for col in df.columns:
                if str(col) == "Benchmark (Metric)":
                    continue
                score = parse_number(row.get(col), percent=True)
                if score is not None:
                    scores[clean_label(col)] = score
            if scores:
                out[bench] = ordered(scores)
    return out


def extract_nvidia_source(url: str) -> dict[str, OrderedDict[str, float]]:
    out: dict[str, OrderedDict[str, float]] = {}
    for df in html_tables(url):
        if "Benchmark" not in {str(c) for c in df.columns}:
            continue
        for _, row in df.iterrows():
            bench = clean_label(row.get("Benchmark"))
            if not bench or bench in {"Agentic", "Reasoning", "Coding", "Instruction Following"}:
                continue
            scores = {}
            for col in df.columns:
                if str(col) == "Benchmark":
                    continue
                score = parse_number(row.get(col), percent=True)
                if score is not None:
                    scores[clean_label(col)] = score
            if scores:
                out[bench] = ordered(scores)
    return out


OFFICIAL_EXTRACTORS = {
    "skill": extract_skill,
    "ProfBench": extract_profbench,
    "swefficiency": extract_swefficiency,
    "livesqlbench": extract_livesqlbench,
    "CL-bench": extract_cl_bench,
    "VIBE-v2": extract_vibe,
    "SpreadsheetBench": extract_spreadsheetbench,
    "PostTrainBench": extract_posttrainbench,
    "yc-bench": extract_yc_bench,
    "mcp-atlas": extract_mcp_atlas,
    "apex-agents": extract_apex_agents,
    "claw-eval": extract_claw_eval,
    "osworld": extract_osworld,
    "vitabench": extract_vitabench,
    "skillsbench": extract_skillsbench,
    "mcpmark": extract_mcpmark,
    "QwenClawBench": extract_qwen_claw,
    "mle-bench": extract_mle_bench,
    "terminal-bench-2.1": lambda url: extract_terminal_bench(url, "2.1"),
    "SWE-bench-verified": lambda url: extract_swebench(url, "Verified"),
    "SWE-bench-multilingual": lambda url: extract_swebench(url, "Multilingual"),
    "tau-bench-v3-airline": lambda url: extract_taubench(url, "✈️ Airline"),
    "tau-bench-v3-retail": lambda url: extract_taubench(url, "🛍️ Retail"),
    "tau-bench-v3-telecom": lambda url: extract_taubench(url, "📱 Telecom"),
    "tau-bench-v3-banking": lambda url: extract_taubench(url, "🏦 Banking"),
    "hle": extract_hle,
    "MMLU-Pro": extract_mmlu_pro,
    "IFBench-prompt-loose": extract_ifbench,
    "AGIEval": extract_agieval,
    "ceval": extract_ceval,
    "CMMLU": extract_cmmlu,
    "LongBench-v2": extract_longbench2,
    "LongBench-v2-1M": extract_longbench2,
    "bigcodebench": extract_bigcodebench,
    "terminal-bench-2.0": lambda url: extract_terminal_bench(url, "2.0"),
    "LiveCodeBench": extract_livecodebench,
    "hle_with_tools": extract_hle_with_tools,
    "Toolathlon": extract_toolathlon,
}


SOURCE_EXTRACTORS = {
    "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": extract_nvidia_source,
    "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro": extract_deepseek_source,
    "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash": extract_deepseek_source,
}


def main() -> int:
    rows = load_rows()
    official: dict[str, Any] = {}
    notes: dict[str, str] = {}

    for row in rows:
        name = row["name"]
        extractor = OFFICIAL_EXTRACTORS.get(name)
        if extractor is None:
            notes[name] = "no explicit scalar extractor yet"
            official[name] = {}
            continue
        try:
            scores = extractor(row["official-leaderboard"])
        except Exception as exc:  # audit should preserve failures for follow-up.
            notes[name] = f"extractor failed: {exc}"
            scores = OrderedDict()
        if not scores:
            notes[name] = notes.get(name, "extractor returned no scores")
        official[name] = scores

    source_audit: dict[str, Any] = {}
    for source, extractor in SOURCE_EXTRACTORS.items():
        try:
            source_audit[source] = extractor(source)
        except Exception as exc:
            source_audit[source] = {"error": str(exc)}

    audit = {
        "official_scores": official,
        "source_scores": source_audit,
        "notes": notes,
    }
    AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {AUDIT.relative_to(ROOT)}")
    print(f"official rows with scores: {sum(bool(v) for v in official.values())}/{len(rows)}")
    for name, scores in official.items():
        print(f"{name}: {len(scores)}")
    if notes:
        print("notes:")
        for name, note in sorted(notes.items()):
            print(f"- {name}: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
