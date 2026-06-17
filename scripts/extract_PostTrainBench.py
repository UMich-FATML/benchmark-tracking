#!/usr/bin/env python
from __future__ import annotations

import json
import re

import utils as u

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


def extract_posttrainbench(url: str) -> u.ScoreMap:
    base_url = "https://posttrainbench.com/"
    scores_data = json.loads(u.fetch_text(base_url + "scores.json"))
    config_text = u.fetch_text(base_url + "config.js")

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
            score = u.parse_number(aggregated[key].get("avg"), percent=True)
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
    return u.ordered(scores)


def main() -> int:
    code = u.reject_cli_args()
    if code is not None:
        return code
    u.emit_score_row("PostTrainBench", extract_posttrainbench, sources=["https://posttrainbench.com/scores.json", "https://posttrainbench.com/config.js"])
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
