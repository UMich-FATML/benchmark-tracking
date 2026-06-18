#!/usr/bin/env python
"""Build data/scores.jsonl from per-benchmark extractor scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import utils
from utils import (
    build_openrouter_model_index,
    make_score_objects,
    normalize_model_id,
    normalize_score,
    normalize_score_rows,
    parse_benchmark_links,
    split_model_parts,
    write_scores_jsonl,
)


ROOT = utils.ROOT
SCRIPTS = utils.SCRIPTS
OUTPUT = utils.OUTPUT


def script_filename_for(name: str) -> str:
    aliases = {
        "PinchBench v2": "Pinchbench",
        "ProfBench": "Profbench",
        "SpreadsheetBench V2": "SpreadsheetBench",
    }
    name = aliases.get(name, name)
    if name == "LiveCodeBench (hack-adjusted)":
        name = "LiveCodeBench"
    if name.startswith("SWE-bench-"):
        name = "SWE-bench"
    if name.startswith("tau-bench-v3-"):
        name = "tau-bench-v3"
    return f"extract_{name.replace(' ', '_')}.py"


def script_path_for(name: str) -> Path:
    return SCRIPTS / script_filename_for(name)


def run_script(script: Path) -> list[dict]:
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def build_rows() -> list[dict]:
    benchmarks = parse_benchmark_links()
    expected_names = [benchmark["name"] for benchmark in benchmarks]
    expected = set(expected_names)
    rows_by_name: dict[str, dict] = {}
    seen_scripts: set[Path] = set()

    for name in expected_names:
        script = script_path_for(name)
        if script in seen_scripts:
            continue
        seen_scripts.add(script)
        for row in run_script(script):
            if row.get("name") in expected:
                rows_by_name[str(row["name"])] = row

    leaderboards = {benchmark["name"]: benchmark["leaderboard"] for benchmark in benchmarks}
    return [
        rows_by_name.get(name)
        or {
            "name": name,
            "leaderboard": leaderboards[name],
            "scores": [],
        }
        for name in expected_names
    ]


def main() -> int:
    rows = normalize_score_rows(build_rows())
    write_scores_jsonl(rows)
    print(f"wrote {OUTPUT.relative_to(ROOT)} with {len(rows)} rows")
    print(f"rows with scores: {sum(bool(row['scores']) for row in rows)}/{len(rows)}")
    for row in rows:
        print(f"{row['name']}: {len(row['scores'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
