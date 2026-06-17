#!/usr/bin/env python
"""Rewrite data/benchmarks.jsonl from the official-score audit."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any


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


OFFICIAL_URL_OVERRIDES = {
    "PostTrainBench": "https://posttrainbench.com/",
    "swefficiency": "https://raw.githubusercontent.com/swefficiency/swefficiency/HEAD/docs/assets/leaderboard.json",
    "skillsbench": "https://www.skillsbench.ai",
    "mcpmark": "https://mcpmark.ai",
    "terminal-bench-2.1": "https://www.tbench.ai/leaderboard/terminal-bench/2.1",
    "terminal-bench-2.0": "https://www.tbench.ai/leaderboard/terminal-bench/2.0",
    "SWE-bench-multilingual": "https://www.swebench.com/multilingual-leaderboard.html",
    "tau-bench-v3-airline": "https://taubench.com/#leaderboard?benchmark=text",
    "tau-bench-v3-retail": "https://taubench.com/#leaderboard?benchmark=text",
    "tau-bench-v3-telecom": "https://taubench.com/#leaderboard?benchmark=text",
    "tau-bench-v3-banking": "https://taubench.com/#leaderboard?benchmark=text",
    "hle": "https://lastexam.ai",
    "hle_with_tools": "https://raw.githubusercontent.com/activeloopai/hle_with_tools/HEAD/images/benchmark.png",
}

SOURCE_BENCHMARK_ALIASES = {
    "PinchBench": "skill",
    "ProfBench (Search)": "ProfBench",
    "Terminal Bench 2.1": "terminal-bench-2.1",
    "SWE-Bench Verified": "SWE-bench-verified",
    "SWE-Bench Multilingual": "SWE-bench-multilingual",
    "Airline": "tau-bench-v3-airline",
    "Retail": "tau-bench-v3-retail",
    "Telecom": "tau-bench-v3-telecom",
    "Banking": "tau-bench-v3-banking",
    "Average": "tau-bench-v3-average",
    "MMLU-Pro (EM)": "MMLU-Pro",
    "MMLU-Redux (EM)": "mmlu-redux",
    "C-Eval (EM)": "ceval",
    "CMMLU (EM)": "CMMLU",
    "BigCodeBench (Pass@1)": "bigcodebench",
    "LiveCodeBench (v6)": "LiveCodeBench",
    "HLE": "hle",
    "HLE w/ tools": "hle_with_tools",
}

MODEL_ALIASES = {
    "n3ultra550ba55b": "nvidianemotron3ultra550ba55b",
    "nvidianemotron3ultra550ba55b": "nvidianemotron3ultra550ba55b",
    "minimax27230ba10b": "minimaxm27",
    "glm51744ba40b": "glm51thinking",
    "kimi-k261ta32b": "kimik26thinking",
    "qwen35397b17b": "qwen35397b17b",
    "dsv4pro16ta49b": "deepseekv4pro",
    "dsv4flash284ba13b": "dsv4flash284ba13b",
}


def norm_label(value: str) -> str:
    text = value.lower()
    text = text.replace("deepseek v4 pro", "deepseekv4pro")
    text = text.replace("glm-5.1 thinking", "glm51thinking")
    text = text.replace("kimi k2.6 thinking", "kimik26thinking")
    text = text.replace("minimax m2.7", "minimaxm27")
    text = text.replace("nemotron-3-ultra 550b-a55b", "nvidianemotron3ultra550ba55b")
    text = re.sub(r"[^a-z0-9]+", "", text)
    return MODEL_ALIASES.get(text, text)


def ordered_scores(scores: dict[str, float]) -> OrderedDict[str, float]:
    return OrderedDict((key, scores[key]) for key in sorted(scores, key=str.casefold))


def source_passes(row: dict[str, Any], official_scores: dict[str, float], candidate: dict[str, float]) -> bool:
    official_by_norm = {norm_label(model): score for model, score in official_scores.items()}
    overlaps = []
    for model, score in candidate.items():
        key = norm_label(model)
        if key in official_by_norm:
            overlaps.append((official_by_norm[key], score))
    if not overlaps:
        return False
    for official, score in overlaps:
        if row["link"] == "gamma":
            if official != score:
                return False
        elif abs(official - score) > 0.001000001:
            return False
    return True


def main() -> int:
    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
    names = {row["name"] for row in rows}
    rows.extend(row for row in SEED_ROWS if row["name"] not in names)
    audit = json.loads(AUDIT.read_text())
    official = audit["official_scores"]
    source_scores = audit["source_scores"]

    source_by_row: dict[str, dict[str, dict[str, float]]] = {}
    for url, benchmarks in source_scores.items():
        if not isinstance(benchmarks, dict) or "error" in benchmarks:
            continue
        for source_benchmark, scores in benchmarks.items():
            row_name = SOURCE_BENCHMARK_ALIASES.get(source_benchmark, source_benchmark)
            source_by_row.setdefault(row_name, {})[url] = scores

    rewritten = []
    backfill_audit = {}
    omitted = []
    for row in rows:
        name = row["name"]
        scores = official.get(name) or {}
        if not scores:
            omitted.append(name)
            continue

        new_scores = dict(scores)
        kept_sources = []
        rejected_sources = []
        for source_url in row.get("sources", []):
            candidate = source_by_row.get(name, {}).get(source_url)
            if not candidate:
                rejected_sources.append({"url": source_url, "reason": "no extractable source scores for row"})
                continue
            if not source_passes(row, new_scores, candidate):
                rejected_sources.append({"url": source_url, "reason": "overlap check failed"})
                continue
            kept_sources.append(source_url)
            for model, score in candidate.items():
                if norm_label(model) not in {norm_label(existing) for existing in new_scores}:
                    new_scores[model] = score

        rewritten.append(
            OrderedDict(
                [
                    ("name", name),
                    ("link", row["link"]),
                    ("scores", ordered_scores(new_scores)),
                    ("sources", kept_sources),
                    ("official-leaderboard", OFFICIAL_URL_OVERRIDES.get(name, row["official-leaderboard"])),
                ]
            )
        )
        backfill_audit[name] = {
            "official_count": len(scores),
            "final_count": len(new_scores),
            "kept_sources": kept_sources,
            "rejected_sources": rejected_sources,
        }

    DATA.write_text("\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rewritten) + "\n")
    (ROOT / "data" / "source_backfill.audit.json").write_text(
        json.dumps({"omitted_rows": omitted, "rows": backfill_audit}, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"wrote {DATA.relative_to(ROOT)} with {len(rewritten)} rows; omitted {len(omitted)} rows")
    for name in omitted:
        print(f"omitted: {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
