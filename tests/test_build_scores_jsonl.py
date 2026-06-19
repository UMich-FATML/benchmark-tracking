import importlib.util
import json
import runpy
import subprocess
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_scores_jsonl


def load_extractor(filename: str):
    module_name = filename.removesuffix(".py").replace("-", "_")
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "scripts" / filename)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stub_openrouter_catalog(monkeypatch) -> None:
    catalog = [{"id": "openai/gpt-5.5", "name": "OpenAI: GPT-5.5"}]
    monkeypatch.setattr(build_scores_jsonl.utils, "_OPENROUTER_MODEL_INDEX", None)
    monkeypatch.setattr(build_scores_jsonl.utils, "fetch_openrouter_models", lambda: catalog)


def test_parse_benchmark_links_preserves_linked_names_and_skips_plain_names(tmp_path: Path) -> None:
    doc = tmp_path / "benchmark-tracking.md"
    doc.write_text(
        "\n".join(
            [
                "| Benchmark name | Source |",
                "|---|---|",
                "| [EnterpriseOps-Gym](https://enterpriseops-gym.github.io/#leaderboard) | nemo |",
                "| nl2repo | minimax |",
                "| [MCP-Mark](https://mcpmark.ai/leaderboard) | qwen |",
            ]
        )
        + "\n"
    )

    rows = build_scores_jsonl.parse_benchmark_links(doc)

    assert rows == [
        {
            "name": "EnterpriseOps-Gym",
            "leaderboard": "https://enterpriseops-gym.github.io/#leaderboard",
        },
        {"name": "MCP-Mark", "leaderboard": "https://mcpmark.ai/leaderboard"},
    ]


def test_normalize_score_converts_percentages_and_preserves_scalar_values() -> None:
    assert build_scores_jsonl.normalize_score("46.7%") == 0.467
    assert build_scores_jsonl.normalize_score("1,234.5", percent=False) == 1234.5
    assert build_scores_jsonl.normalize_score("$5.57", percent=False) == 5.57
    assert build_scores_jsonl.normalize_score("--") is None


def test_split_model_parts_extracts_harness_and_effort_without_model_normalization() -> None:
    assert build_scores_jsonl.split_model_parts("MiniMax M3 (Claude Code)") == (
        "MiniMax M3",
        "Claude Code",
        None,
    )
    assert build_scores_jsonl.split_model_parts("Codex CLI (GPT-5.5)") == (
        "GPT-5.5",
        "Codex CLI",
        None,
    )
    assert build_scores_jsonl.split_model_parts("Claude Code w/ Opus 4.6") == (
        "Opus 4.6",
        "Claude Code",
        None,
    )
    assert build_scores_jsonl.split_model_parts("BasicAgent claude-3.5-sonnet") == (
        "claude-3.5-sonnet",
        "BasicAgent",
        None,
    )
    assert build_scores_jsonl.split_model_parts("Claude Haiku 4.5 ((Claude Code))") == (
        "Claude Haiku 4.5",
        "Claude Code",
        None,
    )
    assert build_scores_jsonl.split_model_parts("GPT-5.5 (xhigh)") == (
        "GPT-5.5",
        None,
        "xhigh",
    )
    assert build_scores_jsonl.split_model_parts("Claude 4.5 Opus (high reasoning)") == (
        "Claude 4.5 Opus",
        None,
        "high",
    )
    assert build_scores_jsonl.split_model_parts("Qwen3-30B (Think)") == (
        "Qwen3-30B",
        None,
        "thinking",
    )
    assert build_scores_jsonl.split_model_parts("Hy3 preview (NoThink)") == (
        "Hy3 preview",
        None,
        "nonthinking",
    )
    assert build_scores_jsonl.split_model_parts("Claude Opus 4.7 (Adaptive Reasoning, Max Effort)") == (
        "Claude Opus 4.7",
        None,
        "max",
    )
    assert build_scores_jsonl.split_model_parts("GPT 5.5 (Codex CLI) (xHigh, Reprompted)") == (
        "GPT 5.5",
        "Codex CLI",
        "xhigh",
    )
    assert build_scores_jsonl.split_model_parts("gpt-5 (low verbosity/effort) (Operand ensemble)") == (
        "gpt-5",
        "Operand ensemble",
        "low",
    )
    assert build_scores_jsonl.split_model_parts("GPT-5.3- (Codex)") == (
        "GPT-5.3-Codex",
        None,
        None,
    )
    assert build_scores_jsonl.split_model_parts("GPT-5.2 (Bash Agent)") == (
        "GPT-5.2",
        "Bash Agent",
        None,
    )
    assert build_scores_jsonl.split_model_parts("Gemini 3 Pro (11/25)") == (
        "Gemini 3 Pro",
        None,
        None,
    )
    assert build_scores_jsonl.split_model_parts("Gemma 3 12B IT (free)") == (
        "Gemma 3 12B IT",
        None,
        None,
    )
    assert build_scores_jsonl.split_model_parts("o3 (April 2025)") == (
        "o3",
        None,
        None,
    )
    assert build_scores_jsonl.split_model_parts("Gemini 2.5 Flash (On)") == (
        "Gemini 2.5 Flash",
        None,
        None,
    )
    assert build_scores_jsonl.split_model_parts("Qwen 3.7 Max") == ("Qwen 3.7 Max", None, None)


def test_openrouter_model_normalization_uses_exact_ids_and_aliases() -> None:
    catalog = [
        {"id": "openai/gpt-5.5", "name": "OpenAI: GPT-5.5", "canonical_slug": "openai/gpt-5.5-20260601"},
        {"id": "anthropic/claude-opus-4.6", "name": "Anthropic: Claude Opus 4.6"},
        {"id": "google/gemini-3-pro-preview", "name": "Google: Gemini 3 Pro Preview"},
    ]
    index = build_scores_jsonl.build_openrouter_model_index(catalog)

    assert build_scores_jsonl.normalize_model_id("openai/gpt-5.5", index) == "openai/gpt-5.5"
    assert build_scores_jsonl.normalize_model_id("GPT-5.5", index) == "openai/gpt-5.5"
    assert build_scores_jsonl.normalize_model_id("Claude Opus 4.6", index) == "anthropic/claude-opus-4.6"
    assert build_scores_jsonl.normalize_model_id("Gemini 3 Pro", index) == "google/gemini-3-pro-preview"


def test_normalize_score_rows_omits_unmatched_and_composite_models() -> None:
    catalog = [
        {"id": "openai/gpt-5.5", "name": "OpenAI: GPT-5.5"},
        {"id": "anthropic/claude-haiku-4.5", "name": "Anthropic: Claude Haiku 4.5"},
    ]
    index = build_scores_jsonl.build_openrouter_model_index(catalog)
    rows = [
        {
            "name": "Example",
            "leaderboard": "https://example.com",
            "scores": [
                {"model": "Codex CLI (GPT-5.5)", "harness": None, "effort": None, "score": 0.5},
                {
                    "model": "Claude Haiku 4.5 ((Claude Code))",
                    "harness": None,
                    "effort": None,
                    "score": 0.4,
                },
                {"model": "o3 + GPT-4.1 (R&D-Agent)", "harness": None, "effort": None, "score": 0.9},
                {"model": "Unmatched Model", "harness": None, "effort": None, "score": 0.1},
            ],
        }
    ]

    assert build_scores_jsonl.normalize_score_rows(rows, index=index) == [
        {
            "name": "Example",
            "leaderboard": "https://example.com",
            "scores": [
                {"model": "openai/gpt-5.5", "harness": "Codex CLI", "effort": None, "score": 0.5},
                {
                    "model": "anthropic/claude-haiku-4.5",
                    "harness": "Claude Code",
                    "effort": None,
                    "score": 0.4,
                },
            ],
        }
    ]


def test_emit_score_row_normalizes_models_and_omits_unmatched(monkeypatch) -> None:
    output = StringIO()
    catalog = [
        {"id": "openai/gpt-5.5", "name": "OpenAI: GPT-5.5"},
        {"id": "anthropic/claude-haiku-4.5", "name": "Anthropic: Claude Haiku 4.5"},
    ]

    def extractor(_url: str) -> dict[str, float]:
        return {
            "Codex CLI (GPT-5.5)": 0.5,
            "Claude Haiku 4.5 ((Claude Code))": 0.4,
            "o3 + GPT-4.1 (R&D-Agent)": 0.9,
            "Unmatched Model": 0.1,
        }

    monkeypatch.setattr(build_scores_jsonl.utils, "fetch_openrouter_models", lambda: catalog)
    monkeypatch.setattr(
        build_scores_jsonl.utils,
        "leaderboard_for",
        lambda name: "https://example.com/leaderboard",
    )

    with redirect_stdout(output):
        build_scores_jsonl.utils.emit_score_row("Example", extractor)

    assert [json.loads(line) for line in output.getvalue().splitlines() if line.strip()] == [
        {
            "name": "Example",
            "leaderboard": "https://example.com/leaderboard",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": "Codex CLI",
                    "effort": None,
                    "score": 0.5,
                    "sources": ["https://example.com/leaderboard"],
                },
                {
                    "model": "anthropic/claude-haiku-4.5",
                    "harness": "Claude Code",
                    "effort": None,
                    "score": 0.4,
                    "sources": ["https://example.com/leaderboard"],
                },
            ],
        }
    ]


def test_usamo_2026_extractor_reads_competition_table(monkeypatch) -> None:
    module = load_extractor("extract_USAMO_2026.py")
    payload = {
        "table": """
            <table>
                <thead>
                    <tr><th>Model Name</th><th>Accuracy (± 95% CI)</th></tr>
                </thead>
                <tbody>
                    <tr><td>GPT-5.5 (xhigh) ⚠️</td><td>98.21% ± 5.30%</td></tr>
                    <tr><td>Gemini 3.1 Pro Preview</td><td>74.40% ± 17.46%</td></tr>
                </tbody>
            </table>
        """
    }
    seen_urls = []

    def fetch_text(url: str) -> str:
        seen_urls.append(url)
        return json.dumps(payload)

    monkeypatch.setattr(module.u, "fetch_text", fetch_text)

    assert dict(module.extract_matharena_report("https://matharena.ai/?comp=usamo--usamo_2026&view=problem")) == {
        "Gemini 3.1 Pro Preview": 0.7440000000000001,
        "GPT-5.5 (xhigh)": 0.9821,
    }
    assert seen_urls == ["https://matharena.ai/competition_tables/usamo--usamo_2026"]


def test_usamo_2026_script_merges_passing_minimax_m3_scores(monkeypatch) -> None:
    module = load_extractor("extract_USAMO_2026.py")
    payload = {
        "table": """
            <table>
                <thead>
                    <tr><th>Model Name</th><th>Accuracy (± 95% CI)</th></tr>
                </thead>
                <tbody>
                    <tr><td>GPT-5.5 (xhigh) ⚠️</td><td>98.21% ± 5.30%</td></tr>
                    <tr><td>Gemini 3.1 Pro Preview</td><td>74.40% ± 17.46%</td></tr>
                </tbody>
            </table>
        """
    }
    catalog = [
        {"id": "anthropic/claude-opus-4.7", "name": "Anthropic: Claude Opus 4.7"},
        {"id": "google/gemini-3.1-pro-preview", "name": "Google: Gemini 3.1 Pro Preview"},
        {"id": "minimax/minimax-m3", "name": "MiniMax: MiniMax M3"},
        {"id": "openai/gpt-5.5", "name": "OpenAI: GPT-5.5"},
    ]
    output = StringIO()

    monkeypatch.setattr(module.u, "_OPENROUTER_MODEL_INDEX", None)
    monkeypatch.setattr(module.u, "fetch_openrouter_models", lambda: catalog)
    monkeypatch.setattr(module.u, "fetch_text", lambda _url: json.dumps(payload))
    monkeypatch.setattr(module.u, "leaderboard_for", lambda name: "https://matharena.ai/?comp=usamo--usamo_2026&view=problem")
    monkeypatch.setattr(sys, "argv", ["extract_USAMO_2026.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
    assert rows == [
        {
            "name": "USAMO 2026",
            "leaderboard": "https://matharena.ai/?comp=usamo--usamo_2026&view=problem",
            "scores": [
                {
                    "model": "anthropic/claude-opus-4.7",
                    "harness": None,
                    "effort": None,
                    "score": 0.528,
                    "sources": [
                        "https://www.minimax.io/blog/minimax-m3",
                        "https://filecdn.minimax.chat/public/img_v3_02128_b7726cd8-879a-4b7a-a9da-db4395ea597g-1780272508686.jpg",
                    ],
                },
                {
                    "model": "google/gemini-3.1-pro-preview",
                    "harness": None,
                    "effort": None,
                    "score": 0.7440000000000001,
                    "sources": [
                        "https://matharena.ai/?comp=usamo--usamo_2026&view=problem",
                        "https://www.minimax.io/blog/minimax-m3",
                        "https://filecdn.minimax.chat/public/img_v3_02128_b7726cd8-879a-4b7a-a9da-db4395ea597g-1780272508686.jpg",
                    ],
                },
                {
                    "model": "openai/gpt-5.5",
                    "harness": None,
                    "effort": "xhigh",
                    "score": 0.9821,
                    "sources": [
                        "https://matharena.ai/?comp=usamo--usamo_2026&view=problem",
                        "https://www.minimax.io/blog/minimax-m3",
                        "https://filecdn.minimax.chat/public/img_v3_02128_b7726cd8-879a-4b7a-a9da-db4395ea597g-1780272508686.jpg",
                    ],
                },
                {
                    "model": "minimax/minimax-m3",
                    "harness": None,
                    "effort": None,
                    "score": 36 / 42,
                    "sources": [
                        "https://www.minimax.io/blog/minimax-m3",
                        "https://filecdn.minimax.chat/public/img_v3_02128_b7726cd8-879a-4b7a-a9da-db4395ea597g-1780272508686.jpg",
                    ],
                },
            ],
        }
    ]


def test_usamo_2025_extractor_reads_competition_table(monkeypatch) -> None:
    module = load_extractor("extract_USAMO_2025.py")
    payload = {
        "table": """
            <table>
                <thead>
                    <tr><th>Model Name</th><th>Accuracy (± 95% CI)</th></tr>
                </thead>
                <tbody>
                    <tr><td>Gemini 3.1 Pro Preview</td><td>74.40% ± 17.46%</td></tr>
                    <tr><td>Step 3.5 Flash</td><td>44.64% ± 19.89%</td></tr>
                </tbody>
            </table>
        """
    }
    seen_urls = []

    def fetch_text(url: str) -> str:
        seen_urls.append(url)
        return json.dumps(payload)

    monkeypatch.setattr(module.u, "fetch_text", fetch_text)

    assert dict(module.extract_matharena_report("https://matharena.ai/?comp=usamo--usamo_2025&view=problem")) == {
        "Gemini 3.1 Pro Preview": 0.7440000000000001,
        "Step 3.5 Flash": 0.4464,
    }
    assert seen_urls == ["https://matharena.ai/competition_tables/usamo--usamo_2025"]


def test_imo_2025_extractor_reads_competition_table(monkeypatch) -> None:
    module = load_extractor("extract_IMO_2025.py")
    payload = {
        "table": """
            <table>
                <thead>
                    <tr><th>Model Name</th><th>Accuracy (± 95% CI)</th></tr>
                </thead>
                <tbody>
                    <tr><td>Gemini 2.5 Pro</td><td>31.00% ± 15.20%</td></tr>
                    <tr><td>GPT-5.5 (xhigh) ⚠️</td><td>91.67% ± 11.32%</td></tr>
                </tbody>
            </table>
        """
    }
    seen_urls = []

    def fetch_text(url: str) -> str:
        seen_urls.append(url)
        return json.dumps(payload)

    monkeypatch.setattr(module.u, "fetch_text", fetch_text)

    assert dict(module.extract_matharena_report("https://matharena.ai/?comp=imo--imo_2025&view=problem")) == {
        "Gemini 2.5 Pro": 0.31,
        "GPT-5.5 (xhigh)": 0.9167000000000001,
    }
    assert seen_urls == ["https://matharena.ai/competition_tables/imo--imo_2025"]


def test_make_score_objects_emits_stable_schema() -> None:
    scores = build_scores_jsonl.make_score_objects(
        {
            "GPT-5.5 (xhigh)": 0.6985,
            "MiniMax M3 (Claude Code)": 0.4017,
        }
    )

    assert scores == [
        {"model": "GPT-5.5", "harness": None, "effort": "xhigh", "score": 0.6985},
        {"model": "MiniMax M3", "harness": "Claude Code", "effort": None, "score": 0.4017},
    ]


def test_make_score_objects_adds_sources_when_requested() -> None:
    scores = build_scores_jsonl.make_score_objects(
        {"GPT-5.5 (xhigh)": 0.6985},
        sources=["https://example.com/a", "https://example.com/b"],
    )

    assert scores == [
        {
            "model": "GPT-5.5",
            "harness": None,
            "effort": "xhigh",
            "score": 0.6985,
            "sources": ["https://example.com/a", "https://example.com/b"],
        }
    ]


def test_posttrainbench_script_uses_source_artifacts(monkeypatch) -> None:
    module = load_extractor("extract_PostTrainBench.py")
    output = StringIO()

    stub_openrouter_catalog(monkeypatch)
    monkeypatch.setattr(module.u, "leaderboard_for", lambda name: "https://posttrainbench.com/")
    monkeypatch.setattr(module, "extract_posttrainbench", lambda _url: {"GPT-5.5 (Codex CLI)": 0.5})
    monkeypatch.setattr(sys, "argv", ["extract_PostTrainBench.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert rows == [
        {
            "name": "PostTrainBench",
            "leaderboard": "https://posttrainbench.com/",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": "Codex CLI",
                    "effort": None,
                    "score": 0.5,
                    "sources": [
                        "https://posttrainbench.com/scores.json",
                        "https://posttrainbench.com/config.js",
                    ],
                }
            ],
        }
    ]


def test_swe_fficiency_script_supports_canonical_name(monkeypatch) -> None:
    module = load_extractor("extract_SWE-fficiency.py")
    output = StringIO()

    stub_openrouter_catalog(monkeypatch)
    monkeypatch.setattr(module.u, "leaderboard_for", lambda name: "https://swefficiency.com/")
    monkeypatch.setattr(module, "extract_swefficiency", lambda _url: {"GPT-5.5 (OpenHands)": 0.5})
    monkeypatch.setattr(sys, "argv", ["extract_SWE-fficiency.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert rows == [
        {
            "name": "SWE-fficiency",
            "leaderboard": "https://swefficiency.com/",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": "OpenHands",
                    "effort": None,
                    "score": 0.5,
                    "sources": [
                        "https://raw.githubusercontent.com/swefficiency/swefficiency/HEAD/docs/assets/leaderboard.json"
                    ],
                }
            ],
        }
    ]


def test_extract_livecodebench_gso_selects_opt1_score_variant(monkeypatch) -> None:
    module = load_extractor("extract_LiveCodeBench.py")
    payload = {
        "models": [
            {
                "name": "Model A",
                "scaffold": "OpenHands",
                "setting": "Opt@1",
                "score": 44.12,
                "score_hack_control": 42.16,
                "reasoning_effort": "high",
            },
            {
                "name": "Model B",
                "scaffold": "OpenHands",
                "setting": "Opt@1",
                "score": 9.8,
                "score_hack_control": 0.0,
            },
            {
                "name": "Model C",
                "scaffold": "OpenHands",
                "setting": "Opt@10",
                "score": 15.7,
                "score_hack_control": 13.7,
            },
        ]
    }
    seen_urls = []

    def fetch_text(url: str) -> str:
        seen_urls.append(url)
        return json.dumps(payload)

    monkeypatch.setattr(module.u, "fetch_text", fetch_text)

    raw_scores = module.extract_livecodebench_gso(
        "https://livecodebench.github.io/gso.html", score_key="score"
    )
    hack_adjusted_scores = module.extract_livecodebench_gso(
        "https://livecodebench.github.io/gso.html", score_key="score_hack_control"
    )

    assert seen_urls == [
        "https://gso-bench.github.io/assets/leaderboard.json",
        "https://gso-bench.github.io/assets/leaderboard.json",
    ]
    assert dict(raw_scores) == {
        "Model A (OpenHands) (high)": 0.4412,
        "Model B (OpenHands)": 0.098,
    }
    assert dict(hack_adjusted_scores) == {
        "Model A (OpenHands) (high)": 0.4216,
        "Model B (OpenHands)": 0.0,
    }


def test_livecodebench_script_emits_gso_raw_and_hack_adjusted_rows(monkeypatch) -> None:
    module = load_extractor("extract_LiveCodeBench.py")
    output = StringIO()

    def extract(_url: str, *, score_key: str):
        return {"GPT-5.5 (OpenHands) (high)": 0.4412 if score_key == "score" else 0.4216}

    stub_openrouter_catalog(monkeypatch)
    monkeypatch.setattr(module, "extract_livecodebench_gso", extract)
    monkeypatch.setattr(sys, "argv", ["extract_LiveCodeBench.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert rows == [
        {
            "name": "LiveCodeBench",
            "leaderboard": "https://gso-bench.github.io/",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": "OpenHands",
                    "effort": "high",
                    "score": 0.4412,
                    "sources": [
                        "https://gso-bench.github.io/",
                        "https://gso-bench.github.io/assets/leaderboard.json",
                    ],
                }
            ],
        },
        {
            "name": "LiveCodeBench (hack-adjusted)",
            "leaderboard": "https://gso-bench.github.io/",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": "OpenHands",
                    "effort": "high",
                    "score": 0.4216,
                    "sources": [
                        "https://gso-bench.github.io/",
                        "https://gso-bench.github.io/assets/leaderboard.json",
                    ],
                }
            ],
        },
    ]


def test_taubench_v3_script_emits_all_domain_rows(monkeypatch) -> None:
    module = load_extractor("extract_tau-bench-v3.py")
    output = StringIO()

    monkeypatch.setattr(module, "extract_taubench", lambda _url, label: {})
    monkeypatch.setattr(sys, "argv", ["extract_tau-bench-v3.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert [row["name"] for row in rows] == [
        "tau-bench-v3-airline",
        "tau-bench-v3-retail",
        "tau-bench-v3-telecom",
        "tau-bench-v3-banking",
    ]
    assert {row["leaderboard"] for row in rows} == {"https://taubench.com/#leaderboard?benchmark=text"}
    assert all(row["scores"] == [] for row in rows)


def test_swebench_script_emits_verified_and_multilingual_rows(monkeypatch) -> None:
    module = load_extractor("extract_SWE-bench.py")
    output = StringIO()

    monkeypatch.setattr(module, "extract_swebench", lambda _url: {})
    monkeypatch.setattr(sys, "argv", ["extract_SWE-bench.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert rows == [
        {"name": "SWE-bench-verified", "leaderboard": "https://www.swebench.com/", "scores": []},
        {
            "name": "SWE-bench-multilingual",
            "leaderboard": "https://www.swebench.com/multilingual-leaderboard.html",
            "scores": [],
        },
    ]


def test_extract_apex_agents_uses_mercor_next_data(monkeypatch) -> None:
    module = load_extractor("extract_Apex_Agents.py")
    payload = {
        "props": {
            "pageProps": {
                "leaderboardData": [
                    {
                        "model_name": "Gemini 3.5 Flash (High)",
                        "score": {"pass-1": {"react_toolbelt_agent": 49.6}},
                    },
                    {
                        "model_name": "Applied Compute: Small",
                        "score": {"pass-1": {"loop_truncated_tools_agent": 23.0}},
                    },
                    {
                        "model_name": "Fable 5",
                        "score": {"pass-1": {"react_toolbelt_agent": 45.0}},
                    },
                ]
            }
        }
    }
    html = f'<html><script id="__NEXT_DATA__" type="application/json">{json.dumps(payload)}</script></html>'
    monkeypatch.setattr(module.u, "fetch_text", lambda _url: html)

    scores = module.extract_apex_agents("https://www.mercor.com/apex/apex-agents-leaderboard/")

    assert list(scores.items()) == [
        ("Fable 5", 0.45),
        ("Gemini 3.5 Flash (High)", 0.496),
    ]


def test_extract_claw_eval_strips_rendered_provider_artifact(monkeypatch) -> None:
    module = load_extractor("extract_Claw-eval.py")
    df = pd.DataFrame(
        [
            {"Model": "Claude Opus 4.6", "Avg Score": "80.4 ±0.7"},
            {"Model": "Mach-Mind-4-proLi", "Avg Score": "71.6 ±0.6"},
        ]
    )

    monkeypatch.setattr(module.u, "rendered_tables", lambda _url: [df])

    scores = module.extract_claw_eval("https://claw-eval.github.io/")

    assert scores == {
        "Claude Opus 4.6": 0.804,
        "Mach-Mind-4-pro": 0.716,
    }


def test_extract_osworld_retries_empty_rendered_table(monkeypatch) -> None:
    module = load_extractor("extract_OS_World_verified.py")
    rendered_texts = iter(
        [
                "",
                (
                    "1 *\n\n"
                    "\tModel A\n"
                    "\tApproach\n"
                    "\t\n"
                    "80.4±2.2%\n"
                    "2\n\n"
                    "\tModel A\n"
                    "\tApproach\n"
                    "\t\n"
                    "70.1±1.5%\n"
            ),
        ]
    )
    monkeypatch.setattr(module, "_osworld_leaderboard_text", lambda _url: next(rendered_texts))
    monkeypatch.setattr(module, "_OSWORLD_RETRY_WAIT_SECONDS", 0)

    scores = module.extract_osworld("https://os-world.github.io/")

    assert scores == {
        "Model A": 0.804,
        "Model A (rank 2)": 0.701,
    }


def test_extract_hle_uses_scale_rendered_performance_comparison(monkeypatch) -> None:
    module = load_extractor("extract_hle.py")
    text = """
    INTRODUCTION
    PERFORMANCE COMPARISON
    EXPAND NAMES
    1
    gemini-3.1-pro-preview (thinking high)
    46.44±1.96Calib Err: 51
    3
    Muse Spark
    NEW
    40.56±1.92Calib Err: 50
    45
    GPT-4o (November 2024)
    2.72±0.64Calib Err: 89
    LEGEND
    Rank (UB): 1 + the number of models whose lower CI bound exceeds this model's upper CI bound.
    """

    monkeypatch.setattr(module.u, "rendered_text", lambda _url, wait_ms: text)

    scores = module.extract_hle("https://labs.scale.com/leaderboard/humanitys_last_exam")

    assert dict(scores) == pytest.approx({
        "GPT-4o (November 2024)": 0.0272,
        "gemini-3.1-pro-preview (thinking high)": 0.4644,
        "Muse Spark": 0.4056,
    })


def test_extract_mcpmark_uses_supplied_leaderboard_url(monkeypatch) -> None:
    module = load_extractor("extract_MCP-Mark.py")
    seen_urls = []
    text = "\n".join(
        [
            "Rank",
            "Model",
            "Pass@1 (avg ± std)",
            "Pass@4",
            "Pass^4",
            "Avg Time",
            "Cost per run",
            "Filesystem",
            "Github",
            "Notion",
            "Playwright",
            "Postgres",
            "model-a",
            "model-a-backend",
            "10.0 ± 1.0%",
            "11.0%",
            "12.0%",
            "100s",
            "$1.00",
            "13.0%",
            "14.0%",
            "15.0%",
            "16.0%",
            "17.0%",
            "#2",
            "model-b",
            "model-b-backend",
            "20.0 ± 2.0%",
            "21.0%",
            "22.0%",
            "200s",
            "$2.00",
            "23.0%",
            "24.0%",
            "25.0%",
            "26.0%",
            "27.0%",
        ]
    )

    def rendered_text(url: str, wait_ms: int) -> str:
        seen_urls.append(url)
        return text

    monkeypatch.setattr(module.u, "rendered_text", rendered_text)

    assert module.extract_mcpmark("https://mcpmark.ai/leaderboard") == {
        "model-a": 0.1,
        "model-b": 0.2,
    }
    assert seen_urls == ["https://mcpmark.ai/leaderboard"]


def test_mmlu_pro_script_records_space_app_source(monkeypatch) -> None:
    module = load_extractor("extract_MMLU-Pro.py")
    output = StringIO()

    stub_openrouter_catalog(monkeypatch)
    monkeypatch.setattr(module, "extract_mmlu_pro", lambda _url: {"GPT-5.5": 0.5})
    monkeypatch.setattr(sys, "argv", ["extract_MMLU-Pro.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert rows == [
        {
            "name": "MMLU-Pro",
            "leaderboard": "https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": None,
                    "effort": None,
                    "score": 0.5,
                    "sources": [
                        "https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro",
                        "https://tiger-lab-mmlu-pro.hf.space",
                    ],
                }
            ],
        }
    ]


def test_extract_posttrainbench_uses_site_json_and_config(monkeypatch) -> None:
    module = load_extractor("extract_PostTrainBench.py")
    scores_json = {
        "benchmarkWeights": {"bench_a": 0.25, "bench_b": 0.75},
        "modelBenchmarkData": {
            "base-model": {
                "Model One": {"bench_a": {"value": 20.0}, "bench_b": {"value": 40.0}},
                "Model Two": {"bench_a": {"value": 10.0}, "bench_b": {"value": 30.0}},
            },
            "gpt-5.5-xhigh-reprompted": {
                "Model One": {"bench_a": {"value": 70.0}, "bench_b": {"value": 80.0}},
                "Model Two": {"bench_a": {"value": 60.0}, "bench_b": {"value": 70.0}},
            },
        },
        "aggregatedScores": {"gpt-5.5-xhigh-reprompted": {"avg": 28.34}},
    }
    config_js = """
    const baseModels = ["Model One", "Model Two"];
    const allAgentKeys = ["gpt-5.5-xhigh-reprompted", "base-model"];
    const agentInfo = {
        "base-model": { name: "Base Models", scaffold: "Zero Shot" },
        "gpt-5.5-xhigh-reprompted": { name: "GPT 5.5", scaffold: "Codex CLI", reasoningEffort: "xHigh, Reprompted" }
    };
    // Benchmark metadata
    """

    def fetch_text(url: str) -> str:
        if url.endswith("scores.json"):
            return json.dumps(scores_json)
        if url.endswith("config.js"):
            return config_js
        raise AssertionError(url)

    monkeypatch.setattr(module.u, "fetch_text", fetch_text)

    scores = module.extract_posttrainbench("https://posttrainbench.com/")

    assert scores == {
        "Base Models (Zero Shot)": 0.3,
        "GPT 5.5 (Codex CLI) (xHigh, Reprompted)": 0.2834,
    }


def test_extract_spreadsheetbench_uses_v2_full_table(monkeypatch) -> None:
    module = load_extractor("extract_SpreadsheetBench.py")
    html = """
    <html><body>
      <div>RANK</div><div>MODEL</div><div>STATUS</div><div>SCORE</div><div>DATE</div><div>ORG</div>
      <div>1</div><div>V1 Product</div><div>Verified</div><div>73.46%</div><div>Jun 16, 2026</div><div>Example</div>
      <div>RANK</div><div>MODEL</div><div>SCAFFOLD</div><div>STATUS</div><div>SCORE</div><div>DATE</div><div>ORG</div>
      <div>1</div><div>Claude Opus 4.6</div><div>Bash Agent</div><div>Verified</div><div>34.89%</div><div>▼</div>
      <div>Template:</div><div>52.58%</div><div>Fin.Model:</div><div>34.00%</div><div>Debug:</div><div>12.00%</div>
      <div>Visualization:</div><div>62.50%</div><div>Mar 26, 2026</div><div>Anthropic</div>
      <div>2</div><div>GPT-5.2</div><div>Bash Agent</div><div>Verified</div><div>26.79%</div><div>▼</div>
      <div>Template:</div><div>35.05%</div><div>Fin.Model:</div><div>33.00%</div><div>Debug:</div><div>8.00%</div>
      <div>Visualization:</div><div>45.83%</div><div>Mar 26, 2026</div><div>OpenAI</div>
    </body></html>
    """

    monkeypatch.setattr(module.u, "fetch_text", lambda _url: html)

    scores = module.extract_spreadsheetbench("https://spreadsheetbench.github.io/")

    assert scores == {
        "Claude Opus 4.6 (Bash Agent)": pytest.approx(0.3489),
        "GPT-5.2 (Bash Agent)": pytest.approx(0.2679),
    }


def test_write_scores_jsonl_writes_rows_with_empty_scores(tmp_path: Path) -> None:
    output = tmp_path / "scores.jsonl"

    build_scores_jsonl.write_scores_jsonl(
        [
            {
                "name": "Extracted",
                "leaderboard": "https://example.com/extracted",
                "scores": [{"model": "Model A", "harness": None, "effort": None, "score": 0.5}],
            },
            {"name": "Empty", "leaderboard": "https://example.com/empty", "scores": []},
        ],
        output,
    )

    rows = [json.loads(line) for line in output.read_text().splitlines()]

    assert rows == [
        {
            "name": "Extracted",
            "leaderboard": "https://example.com/extracted",
            "scores": [{"model": "Model A", "harness": None, "effort": None, "score": 0.5}],
        },
        {"name": "Empty", "leaderboard": "https://example.com/empty", "scores": []},
    ]


def test_extract_svg_bench_uses_only_leaderboard_shaped_rows(monkeypatch) -> None:
    module = load_extractor("extract_SVG_Bench.py")
    text = "\n".join(
        [
            "MODEL\tRATING\tCONFIDENCE\tCOVERAGE\tCONSISTENCY\tSPREAD\tAVG SCORE\tRECORD",
            "1",
            "GPT-5.3-Codex",
            "OPENAI",
            "ESTABLISHED",
            "1,947",
            "RD 28",
            "86%",
            "533 judged",
            "100%",
            "27/27",
            "69",
            "7%",
            "rating volatility",
            "51%",
            "W 272",
            "0",
            "10%",
            "not a model row",
            "0",
            "not RD",
        ]
    )

    monkeypatch.setattr(module.u, "rendered_text", lambda _url, wait_ms: text)

    assert module.extract_svg_bench("https://svgbench.ai/leaderboard/") == {
        "GPT-5.3-Codex": 1947.0
    }


def test_extract_deepswe_uses_model_line_before_effort_tag(monkeypatch) -> None:
    module = load_extractor("extract_DeepSWE.py")
    text = "\n".join(
        [
            "MODEL",
            "PASS@1",
            "gpt-5.5",
            "[xhigh]",
            "70%±3%",
            "$6.61",
            "claude-opus-4.8",
            "[max]",
            "58%±2%",
            "$12.58",
            "kimi-k2.6",
            "24%±2%",
            "$3.16",
        ]
    )

    monkeypatch.setattr(module.u, "rendered_text", lambda _url, wait_ms: text)

    assert module.extract_deepswe("https://deepswe.datacurve.ai/") == {
        "claude-opus-4.8 (mini-SWE-agent) (max)": 0.58,
        "gpt-5.5 (mini-SWE-agent) (xhigh)": 0.7,
        "kimi-k2.6 (mini-SWE-agent)": 0.24,
    }


def test_extract_paperbench_moves_agent_prefix_to_harness(monkeypatch) -> None:
    module = load_extractor("extract_PaperBench.py")
    df = pd.DataFrame(
        [
            {"Agent": "BasicAgent claude-3.5-sonnet", "Score (%)": "21.0%"},
            {"Agent": "IterativeAgent o1-high (24h limit)", "Score (%)": "24.4%"},
            {"Agent": "OtherAgent model-x", "Score (%)": "99.0%"},
        ]
    )

    monkeypatch.setattr(module.u, "html_tables", lambda _url: [df])

    scores = module.extract_paperbench(
        "https://github.com/openai/frontier-evals/tree/main/project/paperbench#leaderboard"
    )

    assert build_scores_jsonl.make_score_objects(scores) == [
        {"model": "claude-3.5-sonnet", "harness": "BasicAgent", "effort": None, "score": 0.21},
        {
            "model": "o1-high",
            "harness": "IterativeAgent",
            "effort": None,
            "score": 0.244,
        },
    ]


def test_extract_artificial_analysis_uses_score_table_not_prose(monkeypatch) -> None:
    module = load_extractor("extract_ITBench.py")
    text = "\n".join(
        [
            "ITBench-AA Average precision at full recall",
            "Claude Opus 4.7 (Adaptive Reasoning, Max Effort) scores the highest on ITBench-AA Average precision at full recall with a score of 46.7%, followed by GPT-5.5 (xhigh) with a score of 45.8%, and Qwen3.7 Max with a score of 42.5%",
            "where PhD experts achieve 65% accuracy but skilled non-experts only reach 34%",
            "ITBench-AA Benchmark Leaderboard: Score",
            "Combined public and private Site Reliability Engineering (SRE) tasks",
            "18 of 29 models",
            "Add model from specific provider",
            "Claude Opus 4.7 (max)",
            "GPT-5.5 (xhigh)",
            "Qwen3.7 Max",
            "Gemini 3.5 Flash",
            "GLM-5.1",
            "Claude Sonnet 4.6 (max)",
            "DeepSeek V4 Pro (Max)",
            "MiMo-V2.5-Pro",
            "Gemma 4 31B",
            "GPT-5.4 mini (xhigh)",
            "Qwen3.5 397B A17B",
            "Grok 4.3 (high)",
            "DeepSeek V4 Flash (Max)",
            "Kimi K2.6",
            "Gemini 3.1 Pro Preview",
            "Claude 4.5 Haiku",
            "MiniMax-M2.7",
            "gpt-oss-120b (high)",
            "46.7%",
            "45.8%",
            "42.5%",
            "40.3%",
            "40.3%",
            "39.8%",
            "38.3%",
            "38.2%",
            "37.3%",
            "35.2%",
            "34.1%",
            "32.7%",
            "31.5%",
            "31.2%",
            "30.3%",
            "27.3%",
            "26.5%",
            "5.6%",
            "Reasoning models are indicated by a lightbulb icon",
        ]
    )

    monkeypatch.setattr(module.u, "rendered_text", lambda _url, wait_ms: text)

    scores = module.extract_artificial_analysis(
        "https://artificialanalysis.ai/evaluations/itbench-aa"
    )

    assert dict(scores) == pytest.approx({
        "Claude 4.5 Haiku": 0.273,
        "Claude Opus 4.7 (max)": 0.467,
        "Claude Sonnet 4.6 (max)": 0.398,
        "DeepSeek V4 Flash (Max)": 0.315,
        "DeepSeek V4 Pro (Max)": 0.383,
        "Gemini 3.1 Pro Preview": 0.303,
        "Gemini 3.5 Flash": 0.403,
        "Gemma 4 31B": 0.373,
        "GLM-5.1": 0.403,
        "GPT-5.4 mini (xhigh)": 0.352,
        "GPT-5.5 (xhigh)": 0.458,
        "gpt-oss-120b (high)": 0.056,
        "Grok 4.3 (high)": 0.327,
        "Kimi K2.6": 0.312,
        "MiMo-V2.5-Pro": 0.382,
        "MiniMax-M2.7": 0.265,
        "Qwen3.5 397B A17B": 0.341,
        "Qwen3.7 Max": 0.425,
    })


def test_extract_pinchbench_uses_structured_api_and_average_scores(monkeypatch) -> None:
    module = load_extractor("extract_Pinchbench.py")
    payload = {
        "leaderboard": [
            {
                "model": "anthropic/claude-opus-4.8-fast",
                "best_score_percentage": 0.945,
                "average_score_percentage": 0.935,
            },
            {
                "model": "anthropic/claude-opus-4.8",
                "best_score_percentage": 0.918,
                "average_score_percentage": 0.905,
            },
            {
                "model": "xiaomi/mimo-v2.5",
                "best_score_percentage": 0.919,
                "average_score_percentage": 0.897,
            },
        ]
    }
    seen_urls = []

    def fetch_text(url: str) -> str:
        seen_urls.append(url)
        return json.dumps(payload)

    monkeypatch.setattr(module.u, "fetch_text", fetch_text)

    assert module.extract_pinchbench("https://pinchbench.com/") == {
        "anthropic/claude-opus-4.8": 0.905,
        "xiaomi/mimo-v2.5": 0.897,
    }
    assert seen_urls == ["https://api.pinchbench.com/api/leaderboard?official=true&limit=500"]


def test_extract_terminal_bench_skips_multiple_model_rows(monkeypatch) -> None:
    module = load_extractor("extract_terminal-bench-2.0.py")
    df = pd.DataFrame(
        [
            {"Agent": "Polaris", "Model": "Multiple", "Accuracy": "82.2%"},
            {"Agent": "Codex CLI", "Model": "GPT-5.5", "Accuracy": "83.4%"},
        ]
    )

    monkeypatch.setattr(module.u, "html_tables", lambda _url: [df])

    assert dict(
        module.extract_terminal_bench(
            "https://www.tbench.ai/leaderboard/terminal-bench/2.0",
            "2.0",
        )
    ) == pytest.approx({"Codex CLI (GPT-5.5)": 0.834})


def test_new_benchmark_names_have_extractors() -> None:
    missing = [
        build_scores_jsonl.script_path_for(row["name"]).name
        for row in build_scores_jsonl.parse_benchmark_links()
        if not build_scores_jsonl.script_path_for(row["name"]).exists()
    ]

    assert missing == []


def test_taubench_v3_names_share_combined_extractor() -> None:
    names = [
        "tau-bench-v3-airline",
        "tau-bench-v3-retail",
        "tau-bench-v3-telecom",
        "tau-bench-v3-banking",
    ]

    assert {build_scores_jsonl.script_filename_for(name) for name in names} == {"extract_tau-bench-v3.py"}


def test_swebench_names_share_combined_extractor() -> None:
    names = ["SWE-bench-verified", "SWE-bench-multilingual"]

    assert {build_scores_jsonl.script_filename_for(name) for name in names} == {"extract_SWE-bench.py"}


def test_display_name_aliases_use_existing_extractors() -> None:
    assert build_scores_jsonl.script_filename_for("PinchBench v2") == "extract_Pinchbench.py"
    assert build_scores_jsonl.script_filename_for("ProfBench") == "extract_Profbench.py"
    assert build_scores_jsonl.script_filename_for("SpreadsheetBench V2") == "extract_SpreadsheetBench.py"


def test_benchmark_script_emits_single_json_row(monkeypatch) -> None:
    module = load_extractor("extract_Pinchbench.py")
    output = StringIO()
    expected_rows = [
        {
            "name": "PinchBench v2",
            "leaderboard": "https://pinchbench.com/",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": None,
                    "effort": None,
                    "score": 0.5,
                    "sources": ["https://api.pinchbench.com/api/leaderboard?official=true&limit=500"],
                }
            ],
        }
    ]

    stub_openrouter_catalog(monkeypatch)
    monkeypatch.setattr(module.u, "leaderboard_for", lambda name: "https://pinchbench.com/")
    monkeypatch.setattr(module, "extract_pinchbench", lambda _url: {"GPT-5.5": 0.5})
    monkeypatch.setattr(sys, "argv", ["extract_Pinchbench.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    assert [json.loads(line) for line in output.getvalue().splitlines() if line.strip()] == expected_rows


def test_livecodebench_script_emits_raw_and_hack_adjusted_rows(monkeypatch) -> None:
    module = load_extractor("extract_LiveCodeBench.py")
    output = StringIO()
    expected_rows = [
        {"name": "LiveCodeBench", "leaderboard": "https://gso-bench.github.io/", "scores": []},
        {
            "name": "LiveCodeBench (hack-adjusted)",
            "leaderboard": "https://gso-bench.github.io/",
            "scores": [],
        },
    ]

    monkeypatch.setattr(module, "extract_livecodebench_gso", lambda _url, score_key: {})
    monkeypatch.setattr(sys, "argv", ["extract_LiveCodeBench.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert [row["name"] for row in rows] == ["LiveCodeBench", "LiveCodeBench (hack-adjusted)"]


def test_benchmark_scripts_reject_cli_args() -> None:
    script = ROOT / "scripts" / "extract_Pinchbench.py"

    result = subprocess.run(
        [sys.executable, str(script), "--unexpected"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "does not accept CLI args" in result.stderr


def test_profbench_script_records_jsonl_artifact_source(monkeypatch) -> None:
    module = load_extractor("extract_Profbench.py")
    output = StringIO()

    stub_openrouter_catalog(monkeypatch)
    monkeypatch.setattr(module, "extract_profbench", lambda _url: {"GPT-5.5": 0.5})
    monkeypatch.setattr(sys, "argv", ["extract_Profbench.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert rows == [
        {
            "name": "ProfBench",
            "leaderboard": "https://huggingface.co/spaces/nvidia/ProfBench",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": None,
                    "effort": None,
                    "score": 0.5,
                    "sources": [
                        "https://huggingface.co/spaces/nvidia/ProfBench/resolve/main/llm_judge_results.jsonl"
                    ],
                }
            ],
        }
    ]


def test_swefficiency_script_records_leaderboard_artifact_source(monkeypatch) -> None:
    module = load_extractor("extract_SWE-fficiency.py")
    output = StringIO()

    stub_openrouter_catalog(monkeypatch)
    monkeypatch.setattr(module, "extract_swefficiency", lambda _url: {"GPT-5.5": 0.5})
    monkeypatch.setattr(sys, "argv", ["extract_SWE-fficiency.py"])

    with redirect_stdout(output):
        assert module.main() == 0

    rows = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    assert rows == [
        {
            "name": "SWE-fficiency",
            "leaderboard": "https://swefficiency.com/",
            "scores": [
                {
                    "model": "openai/gpt-5.5",
                    "harness": None,
                    "effort": None,
                    "score": 0.5,
                    "sources": [
                        "https://raw.githubusercontent.com/swefficiency/swefficiency/HEAD/docs/assets/leaderboard.json"
                    ],
                }
            ],
        }
    ]


def test_extract_yc_bench_uses_huggingface_leaderboard_page(monkeypatch) -> None:
    module = load_extractor("extract_YC-Bench.py")
    html = """
    <html><body>
      <div>Leaderboard</div><div>Official Benchmark</div>
      <div>#</div><div>MODEL</div><div>SCORE</div>
      <a>zai-org/GLM-5.1</a><a>View evaluation results</a><a>source</a><div>1,510,772</div><div>*</div>
      <div>4</div><a>moonshotai/Kimi-K2.6</a><a>View evaluation results</a><a>source</a><div>511,137</div><div>*</div>
      <div>9</div><a>Qwen/Qwen3.5-122B-A10B</a><a>View evaluation results</a><a>source</a><div>0</div><div>*</div>
      <div>Dataset Viewer</div>
    </body></html>
    """
    seen_urls = []

    def fetch_text(url: str) -> str:
        seen_urls.append(url)
        return html

    monkeypatch.setattr(module.u, "fetch_text", fetch_text)

    assert module.extract_yc_bench("https://huggingface.co/datasets/collinear-ai/yc-bench") == {
        "moonshotai/Kimi-K2.6": 511137.0,
        "Qwen/Qwen3.5-122B-A10B": 0.0,
        "zai-org/GLM-5.1": 1510772.0,
    }
    assert seen_urls == ["https://huggingface.co/datasets/collinear-ai/yc-bench"]


def test_score_rows_have_expected_extractor_scripts() -> None:
    rows = [json.loads(line) for line in (ROOT / "data" / "scores.jsonl").read_text().splitlines() if line.strip()]
    missing = []
    for row in rows:
        script = build_scores_jsonl.script_path_for(row["name"])
        if not script.exists():
            missing.append(script.name)

    assert missing == []


def test_build_rows_consumes_script_json_in_tracking_order(monkeypatch, tmp_path: Path) -> None:
    doc = tmp_path / "benchmark-tracking.md"
    doc.write_text(
        "\n".join(
            [
                "| Benchmark name | Source |",
                "|---|---|",
                "| [Pinchbench](https://pinchbench.com/) | |",
                "| [SWE-bench-verified](https://www.swebench.com/) | |",
                "| [SWE-bench-multilingual](https://www.swebench.com/multilingual-leaderboard.html) | |",
                "| [tau-bench-v3-airline](https://taubench.com/#leaderboard?benchmark=text) | |",
                "| [tau-bench-v3-retail](https://taubench.com/#leaderboard?benchmark=text) | |",
                "| [tau-bench-v3-telecom](https://taubench.com/#leaderboard?benchmark=text) | |",
                "| [tau-bench-v3-banking](https://taubench.com/#leaderboard?benchmark=text) | |",
                "| [LiveCodeBench](https://gso-bench.github.io/) | |",
                "| [LiveCodeBench (hack-adjusted)](https://gso-bench.github.io/) | |",
            ]
        )
        + "\n"
    )

    rows_by_script = {
        "extract_Pinchbench.py": [
            {"name": "Pinchbench", "leaderboard": "https://pinchbench.com/", "scores": []}
        ],
        "extract_SWE-bench.py": [
            {"name": "SWE-bench-verified", "leaderboard": "https://www.swebench.com/", "scores": []},
            {
                "name": "SWE-bench-multilingual",
                "leaderboard": "https://www.swebench.com/multilingual-leaderboard.html",
                "scores": [],
            },
        ],
        "extract_tau-bench-v3.py": [
            {
                "name": "tau-bench-v3-airline",
                "leaderboard": "https://taubench.com/#leaderboard?benchmark=text",
                "scores": [],
            },
            {
                "name": "tau-bench-v3-retail",
                "leaderboard": "https://taubench.com/#leaderboard?benchmark=text",
                "scores": [],
            },
            {
                "name": "tau-bench-v3-telecom",
                "leaderboard": "https://taubench.com/#leaderboard?benchmark=text",
                "scores": [],
            },
            {
                "name": "tau-bench-v3-banking",
                "leaderboard": "https://taubench.com/#leaderboard?benchmark=text",
                "scores": [],
            },
        ],
        "extract_LiveCodeBench.py": [
            {"name": "LiveCodeBench", "leaderboard": "https://gso-bench.github.io/", "scores": []},
            {
                "name": "LiveCodeBench (hack-adjusted)",
                "leaderboard": "https://gso-bench.github.io/",
                "scores": [],
            },
        ],
    }
    scripts_run = []

    monkeypatch.setattr(build_scores_jsonl, "parse_benchmark_links", lambda: build_scores_jsonl.utils.parse_benchmark_links(doc))

    def run_script(script: Path) -> list[dict]:
        scripts_run.append(script.name)
        return rows_by_script[script.name]

    monkeypatch.setattr(build_scores_jsonl, "run_script", run_script)

    rows = build_scores_jsonl.build_rows()

    assert [row["name"] for row in rows] == [
        "Pinchbench",
        "SWE-bench-verified",
        "SWE-bench-multilingual",
        "tau-bench-v3-airline",
        "tau-bench-v3-retail",
        "tau-bench-v3-telecom",
        "tau-bench-v3-banking",
        "LiveCodeBench",
        "LiveCodeBench (hack-adjusted)",
    ]
    assert scripts_run == [
        "extract_Pinchbench.py",
        "extract_SWE-bench.py",
        "extract_tau-bench-v3.py",
        "extract_LiveCodeBench.py",
    ]


def test_extractor_scripts_do_not_import_legacy_shared_modules() -> None:
    legacy_modules = {"score_extraction", "official_score_sources"}
    offenders = {}

    for script in sorted((ROOT / "scripts").glob("extract_*.py")):
        imports = {
            line.strip()
            for line in script.read_text().splitlines()
            if line.startswith("import ") or line.startswith("from ")
        }
        legacy_imports = [
            line
            for line in imports
            if any(line == f"import {module}" or line.startswith(f"from {module} import") for module in legacy_modules)
        ]
        if legacy_imports:
            offenders[script.name] = legacy_imports

    assert offenders == {}


def test_generic_utils_module_exists() -> None:
    utils_path = ROOT / "scripts" / "utils.py"

    assert utils_path.exists()
