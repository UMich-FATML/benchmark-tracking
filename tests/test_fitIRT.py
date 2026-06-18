import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import fitIRT


def write_scores(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_assemble_leaderboard_matrix_uses_base_models_and_best_duplicate_score() -> None:
    rows = [
        {
            "name": "Bench A",
            "leaderboard": "https://example.com/a",
            "scores": [
                {"model": "model/b", "harness": "Harness", "effort": "low", "score": 0.2},
                {"model": "model/b", "harness": None, "effort": "high", "score": 0.7},
                {"model": "model/a", "harness": None, "effort": None, "score": 0.4},
            ],
        },
        {
            "name": "Bench B",
            "leaderboard": "https://example.com/b",
            "scores": [{"model": "model/a", "harness": None, "effort": None, "score": 0.6}],
        },
    ]

    result = fitIRT.assemble_leaderboard_matrix(rows)

    assert list(result.matrix.index) == ["Bench A", "Bench B"]
    assert list(result.matrix.columns) == ["model/a", "model/b"]
    assert result.matrix.loc["Bench A", "model/b"] == 0.7
    assert result.duplicate_cells == 1
    assert result.excluded_benchmarks == []


def test_assemble_leaderboard_matrix_excludes_non_fraction_benchmarks() -> None:
    rows = [
        {
            "name": "Fraction Bench",
            "leaderboard": "https://example.com/fraction",
            "scores": [{"model": "model/a", "harness": None, "effort": None, "score": 0.5}],
        },
        {
            "name": "Raw Bench",
            "leaderboard": "https://example.com/raw",
            "scores": [{"model": "model/a", "harness": None, "effort": None, "score": 1200}],
        },
    ]

    result = fitIRT.assemble_leaderboard_matrix(rows)

    assert list(result.matrix.index) == ["Fraction Bench"]
    assert result.excluded_benchmarks == [
        {"name": "Raw Bench", "min_score": 1200.0, "max_score": 1200.0, "reason": "non_fraction_scores"}
    ]


def test_fill_missing_scores_preserves_observed_cells_and_fills_missing_values() -> None:
    matrix = pd.DataFrame(
        [[0.2, np.nan, 0.8], [0.3, 0.5, np.nan], [np.nan, 0.7, 0.9]],
        index=["Bench A", "Bench B", "Bench C"],
        columns=["model/a", "model/b", "model/c"],
    )

    filled = fitIRT.fill_missing_scores(matrix, latent_dim=2, max_iter=10)

    assert not filled.isna().any().any()
    assert filled.loc["Bench A", "model/a"] == 0.2
    assert filled.loc["Bench B", "model/b"] == 0.5
    assert ((filled >= 0.0) & (filled <= 1.0)).all().all()


def test_compute_archetypal_benchmarks_returns_row_pivots() -> None:
    matrix = pd.DataFrame(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        index=["Bench A", "Bench B", "Bench C"],
        columns=["model/a", "model/b"],
    )

    result = fitIRT.compute_archetypal_benchmarks(matrix, rank="auto", tol=1e-10)

    assert result["rank"] == 2
    assert result["selected_benchmarks"] == result["pivot_order"][:2]
    assert set(result["pivot_order"]) == {"Bench A", "Bench B", "Bench C"}


def test_cli_writes_matrix_and_archetype_artifacts(tmp_path: Path) -> None:
    scores = tmp_path / "scores.jsonl"
    out_dir = tmp_path / "irt"
    write_scores(
        scores,
        [
            {
                "name": "Bench A",
                "leaderboard": "https://example.com/a",
                "scores": [
                    {"model": "model/a", "harness": None, "effort": None, "score": 0.2},
                    {"model": "model/b", "harness": "H", "effort": None, "score": 0.7},
                ],
            },
            {
                "name": "Bench B",
                "leaderboard": "https://example.com/b",
                "scores": [
                    {"model": "model/a", "harness": None, "effort": None, "score": 0.4},
                    {"model": "model/c", "harness": None, "effort": None, "score": 0.9},
                ],
            },
            {
                "name": "Raw Bench",
                "leaderboard": "https://example.com/raw",
                "scores": [{"model": "model/a", "harness": None, "effort": None, "score": 42.0}],
            },
        ],
    )

    assert fitIRT.main(["--scores", str(scores), "--out-dir", str(out_dir), "--latent-dim", "2"]) == 0

    assert (out_dir / "leaderboard_matrix.csv").exists()
    assert (out_dir / "filled_leaderboard_matrix.csv").exists()
    metadata = json.loads((out_dir / "archetypal_benchmarks.json").read_text())
    assert metadata["matrix"]["benchmarks"] == 2
    assert metadata["matrix"]["models"] == 3
    assert metadata["excluded_benchmarks"][0]["name"] == "Raw Bench"
