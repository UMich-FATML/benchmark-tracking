#!/usr/bin/env python
"""Fill benchmark leaderboard scores and identify archetypal benchmarks."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import qr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORES = ROOT / "data" / "scores.jsonl"
DEFAULT_OUT_DIR = ROOT / "data" / "irt"


@dataclass(frozen=True)
class MatrixBuildResult:
    matrix: pd.DataFrame
    excluded_benchmarks: list[dict[str, Any]]
    duplicate_cells: int
    duplicate_policy: str


def load_score_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _score_values(row: dict[str, Any]) -> list[float]:
    values: list[float] = []
    for score in row.get("scores", []):
        value = score.get("score")
        if value is not None:
            values.append(float(value))
    return values


def _excluded_row(name: str, values: list[float], reason: str) -> dict[str, Any]:
    return {
        "name": name,
        "min_score": min(values) if values else None,
        "max_score": max(values) if values else None,
        "reason": reason,
    }


def assemble_leaderboard_matrix(rows: list[dict[str, Any]]) -> MatrixBuildResult:
    """Build a benchmark-by-base-model score matrix from normalized score rows."""
    row_values: dict[str, dict[str, float]] = {}
    excluded_benchmarks: list[dict[str, Any]] = []
    models: set[str] = set()
    duplicate_cells = 0

    for row in rows:
        name = str(row["name"])
        values = _score_values(row)
        if not values:
            excluded_benchmarks.append(_excluded_row(name, values, "no_scores"))
            continue
        if any(value < 0.0 or value > 1.0 for value in values):
            excluded_benchmarks.append(_excluded_row(name, values, "non_fraction_scores"))
            continue

        by_model: dict[str, float] = {}
        for score in row.get("scores", []):
            if score.get("score") is None:
                continue
            model = str(score.get("model") or "").strip()
            if not model:
                continue
            value = float(score["score"])
            if model in by_model:
                duplicate_cells += 1
                by_model[model] = max(by_model[model], value)
            else:
                by_model[model] = value
            models.add(model)
        row_values[name] = by_model

    matrix = pd.DataFrame(index=list(row_values), columns=sorted(models), dtype=float)
    for benchmark, scores in row_values.items():
        for model, score in scores.items():
            matrix.loc[benchmark, model] = score

    return MatrixBuildResult(
        matrix=matrix,
        excluded_benchmarks=excluded_benchmarks,
        duplicate_cells=duplicate_cells,
        duplicate_policy="best_score_by_base_model",
    )


def _initial_fill(values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        row_means = np.nanmean(np.where(observed, values, np.nan), axis=1)
        col_means = np.nanmean(np.where(observed, values, np.nan), axis=0)
    global_mean = float(np.nanmean(values[observed]))
    row_means = np.where(np.isnan(row_means), global_mean, row_means)
    col_means = np.where(np.isnan(col_means), global_mean, col_means)

    filled = values.copy()
    row_guess = row_means[:, None]
    col_guess = col_means[None, :]
    filled[~observed] = ((row_guess + col_guess) / 2.0)[~observed]
    return np.clip(filled, 0.0, 1.0)


def fill_missing_scores(
    matrix: pd.DataFrame,
    *,
    latent_dim: int = 4,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> pd.DataFrame:
    """Fill missing scores with an iterative low-rank matrix completion fit."""
    if matrix.empty:
        raise ValueError("cannot fill an empty leaderboard matrix")
    if latent_dim < 1:
        raise ValueError("latent_dim must be at least 1")

    values = matrix.to_numpy(dtype=float)
    observed = ~np.isnan(values)
    if not observed.any():
        raise ValueError("leaderboard matrix has no observed scores")
    if observed.all():
        return matrix.copy()

    rank = min(latent_dim, min(values.shape))
    filled = _initial_fill(values, observed)

    for _ in range(max_iter):
        previous = filled.copy()
        u, singular_values, vt = np.linalg.svd(filled, full_matrices=False)
        approximation = (u[:, :rank] * singular_values[:rank]) @ vt[:rank, :]
        filled[~observed] = np.clip(approximation[~observed], 0.0, 1.0)
        filled[observed] = values[observed]
        if np.max(np.abs(filled - previous)) < tol:
            break

    return pd.DataFrame(filled, index=matrix.index.copy(), columns=matrix.columns.copy())


def compute_archetypal_benchmarks(
    matrix: pd.DataFrame,
    *,
    rank: int | str = "auto",
    tol: float = 1e-10,
) -> dict[str, Any]:
    if matrix.empty:
        raise ValueError("cannot compute archetypes for an empty matrix")

    _, r_factor, pivots = qr(matrix.to_numpy(dtype=float).T, pivoting=True, mode="economic")
    diagonal = np.abs(np.diag(r_factor))
    pivot_order = [str(matrix.index[index]) for index in pivots]

    if rank == "auto":
        if diagonal.size == 0:
            selected_rank = 0
        else:
            threshold = tol * max(diagonal[0], 1.0)
            selected_rank = int(np.sum(diagonal > threshold))
            selected_rank = max(1, selected_rank)
    else:
        selected_rank = int(rank)
        if selected_rank < 1:
            raise ValueError("rank must be positive")
        selected_rank = min(selected_rank, len(pivot_order))

    return {
        "rank": selected_rank,
        "selected_benchmarks": pivot_order[:selected_rank],
        "pivot_order": pivot_order,
        "qr_diagonal": diagonal.tolist(),
    }


def write_outputs(
    *,
    raw_matrix: pd.DataFrame,
    filled_matrix: pd.DataFrame,
    archetypes: dict[str, Any],
    build_result: MatrixBuildResult,
    out_dir: Path,
    scores_path: Path,
    latent_dim: int,
    rank: int | str,
    tol: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_matrix.to_csv(out_dir / "leaderboard_matrix.csv")
    filled_matrix.to_csv(out_dir / "filled_leaderboard_matrix.csv")

    metadata = {
        "scores_path": str(scores_path),
        "matrix": {
            "benchmarks": int(raw_matrix.shape[0]),
            "models": int(raw_matrix.shape[1]),
            "observed_cells": int(raw_matrix.count().sum()),
            "missing_cells": int(raw_matrix.isna().sum().sum()),
        },
        "fit": {
            "latent_dim": latent_dim,
            "rank": rank,
            "tol": tol,
        },
        "duplicate_policy": build_result.duplicate_policy,
        "duplicate_cells": build_result.duplicate_cells,
        "excluded_benchmarks": build_result.excluded_benchmarks,
        **archetypes,
    }
    (out_dir / "archetypal_benchmarks.json").write_text(json.dumps(metadata, indent=2) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--latent-dim", type=int, default=4)
    parser.add_argument("--rank", default="auto")
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=200)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rank: int | str = args.rank
    if rank != "auto":
        rank = int(rank)

    rows = load_score_rows(args.scores)
    build_result = assemble_leaderboard_matrix(rows)
    filled_matrix = fill_missing_scores(
        build_result.matrix,
        latent_dim=args.latent_dim,
        max_iter=args.max_iter,
        tol=args.tol,
    )
    archetypes = compute_archetypal_benchmarks(filled_matrix, rank=rank, tol=args.tol)
    write_outputs(
        raw_matrix=build_result.matrix,
        filled_matrix=filled_matrix,
        archetypes=archetypes,
        build_result=build_result,
        out_dir=args.out_dir,
        scores_path=args.scores,
        latent_dim=args.latent_dim,
        rank=rank,
        tol=args.tol,
    )
    print(f"wrote {args.out_dir}")
    print(f"matrix: {build_result.matrix.shape[0]} benchmarks x {build_result.matrix.shape[1]} models")
    print(f"selected archetypes: {', '.join(archetypes['selected_benchmarks'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
