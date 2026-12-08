"""Verify the streamed engine reproduces the accepted sample B-Q2 fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.group_b.population_pipeline import (
    M1_FROM_M2,
    M1_NAMES,
    SufficientStatistics,
    build_design,
    fit_ols,
    model_metrics,
)

SOURCE_COLUMNS = (
    "year",
    "month",
    "pickup_hour",
    "pickup_weekday",
    "pickup_borough_model",
    "platform",
    "base_passenger_fare",
    "trip_miles",
    "tips",
    "valid_for_primary_model",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--accepted-report", type=Path, required=True)
    parser.add_argument("--accepted-effects", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=250_000)
    return parser.parse_args()


def iter_frames(sample_dir: Path, batch_size: int):
    import pyarrow.dataset as ds

    dataset = ds.dataset(sample_dir, format="parquet")
    population_filter = ds.field("valid_for_primary_model").isin([True]) & (ds.field("tips") > 0)
    scanner = dataset.scanner(
        columns=list(SOURCE_COLUMNS),
        filter=population_filter,
        batch_size=batch_size,
    )
    for batch in scanner.to_batches():
        yield batch.to_pandas()


def main() -> None:
    args = parse_args()
    accepted = json.loads(args.accepted_report.read_text(encoding="utf-8"))
    accepted_effects = pd.read_csv(args.accepted_effects).set_index("term")
    sufficient = SufficientStatistics.empty(M1_NAMES)
    for frame in iter_frames(args.sample_dir, args.batch_size):
        design, _fare, _miles = build_design(frame)
        outcome = np.log(frame["tips"].to_numpy(dtype=float))
        sufficient.update(design[:, M1_FROM_M2], outcome)
    fit = fit_ols("sample_equivalence", sufficient)

    for frame in iter_frames(args.sample_dir, args.batch_size):
        design, _fare, _miles = build_design(frame)
        design = design[:, M1_FROM_M2]
        outcome = np.log(frame["tips"].to_numpy(dtype=float))
        residual = outcome - design @ fit.beta
        clusters = frame["year"].to_numpy(dtype=int) * 100 + frame["month"].to_numpy(dtype=int)
        for cluster in np.unique(clusters):
            mask = clusters == cluster
            fit.add_cluster_score(int(cluster), design[mask].T @ residual[mask])
        fit.smearing_sum += float(np.exp(residual).sum())
        fit.smearing_rows += len(residual)
    fit.finalize_cluster_covariance()

    expected_rows = int(accepted["rows_used"])
    if fit.n != expected_rows:
        raise ValueError(f"Sample row mismatch: {fit.n} versus {expected_rows}")
    observed_metrics = model_metrics(fit)
    expected_metrics = accepted["models"]["M1_primary_main_effects"]
    metric_differences = {
        name: abs(float(observed_metrics[name]) - float(expected_metrics[name]))
        for name in (
            "r_squared",
            "adjusted_r_squared",
            "residual_standard_deviation_log_scale",
        )
    }
    coefficient_differences = []
    standard_error_differences = []
    for index, term in enumerate(fit.names):
        coefficient_differences.append(
            abs(float(fit.beta[index]) - float(accepted_effects.loc[term, "estimate_log_scale"]))
        )
        observed_se = float(np.sqrt(max(fit.covariance[index, index], 0.0)))
        standard_error_differences.append(
            abs(observed_se - float(accepted_effects.loc[term, "cluster_robust_se"]))
        )
    smearing_difference = abs(fit.smearing_factor() - float(accepted["smearing_factor"]))
    maximum_metric_difference = max(metric_differences.values())
    maximum_coefficient_difference = max(coefficient_differences)
    maximum_standard_error_difference = max(standard_error_differences)
    tolerance = 1e-8
    if (
        max(
            maximum_metric_difference,
            maximum_coefficient_difference,
            maximum_standard_error_difference,
            smearing_difference,
        )
        > tolerance
    ):
        raise ValueError(
            f"Streamed engine does not reproduce the accepted sample fit within {tolerance}"
        )

    print(f"sample_rows={fit.n}")
    print(f"cluster_count={len(fit.cluster_scores)}")
    print(f"maximum_metric_difference={maximum_metric_difference:.12g}")
    print(f"maximum_coefficient_difference={maximum_coefficient_difference:.12g}")
    print(f"maximum_standard_error_difference={maximum_standard_error_difference:.12g}")
    print(f"smearing_difference={smearing_difference:.12g}")
    print("GROUP B POPULATION ENGINE EQUIVALENCE: PASS")


if __name__ == "__main__":
    main()
