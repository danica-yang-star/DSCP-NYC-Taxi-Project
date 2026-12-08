"""Check population diagnostics independently of the row-level execution."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_ROWS = 180_532_712
EXPECTED_DEVELOPMENT = 134_416_843
EXPECTED_VALIDATION = 46_115_869
TABLES = {
    "coefficients_population.csv",
    "residual_spread_population.csv",
    "qq_quantiles_population.csv",
    "calibration_2025_primary_population.csv",
    "cluster_review_population.csv",
    "influence_top100_population.csv",
}
FIGURES = {"primary_diagnostics_population.png", "primary_validation_calibration_population.png"}


def check_hashes(directory: Path, manifest: dict[str, str]) -> list[str]:
    errors = []
    for name, expected in manifest.items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Missing or changed artifact: {name}")
    return errors


def audit(output_dir: Path, figure_dir: Path, population_dir: Path) -> list[str]:
    report = json.loads((output_dir / "diagnostics_population.json").read_text())
    errors = []
    expected = {
        "execution_status": "PASS",
        "run_mode": "POPULATION",
        "rows_used": EXPECTED_ROWS,
        "development_rows": EXPECTED_DEVELOPMENT,
        "validation_rows": EXPECTED_VALIDATION,
        "cluster_count": 48,
        "parameter_count": 49,
        "design_rank": 49,
        "cluster_variable": "year_month",
        "cov_type": "cluster",
        "use_correction": True,
        "inference_use_t": False,
        "bq2_population_reproduction": "PASS",
    }
    for key, value in expected.items():
        if report.get(key) != value:
            errors.append(f"Invalid {key}")
    scalar_names = [
        "leverage_sum",
        "leverage_max",
        "cooks_max",
        "residual_mean",
        "residual_sd",
        "smearing_factor",
        "development_smearing_factor",
    ]
    if not all(np.isfinite(report[name]) for name in scalar_names):
        errors.append("Nonfinite diagnostic summary")
    if not np.isclose(report["leverage_sum"], 49, atol=1e-6):
        errors.append("Leverage trace mismatch")
    if not 0 <= report["leverage_max"] < 1 or report["cooks_max"] < 0:
        errors.append("Invalid influence summary")
    if abs(report["residual_mean"]) > 1e-7:
        errors.append("Residual mean differs from zero")
    if report["plotting_rows"] != min(20000, EXPECTED_ROWS) or report["plotting_seed"] != 20261130:
        errors.append("Plotting sample contract mismatch")
    if set(report["table_sha256"]) != TABLES or set(report["figure_sha256"]) != FIGURES:
        errors.append("Artifact manifest is incomplete")
    errors.extend(check_hashes(output_dir, report["table_sha256"]))
    errors.extend(check_hashes(figure_dir, report["figure_sha256"]))
    errors.extend(check_hashes(Path(), report["evidence_sha256"]))
    months = {y * 100 + m for y in range(2022, 2026) for m in range(1, 13)}
    expected_files = {f"model_full_{m // 100}-{m % 100:02d}.parquet" for m in months}
    if (
        len(report["input_manifest"]) != 48
        or {item["name"] for item in report["input_manifest"]} != expected_files
    ):
        errors.append("Input monthly manifest mismatch")
    for name in TABLES - {"coefficients_population.csv"}:
        values = pd.read_csv(output_dir / name).select_dtypes(include="number").to_numpy()
        if not np.isfinite(values).all():
            errors.append(f"Nonfinite values: {name}")
    spread = pd.read_csv(output_dir / "residual_spread_population.csv")
    if len(spread) != 20 or spread.rows.sum() != EXPECTED_ROWS:
        errors.append("Population residual bins do not reconcile")
    qq = pd.read_csv(output_dir / "qq_quantiles_population.csv")
    if (
        not (qq.probability.diff().dropna() > 0).all()
        or not (qq.standardized_residual_quantile.diff().dropna() >= 0).all()
        or not np.isclose(qq.probability.min(), 0.0001)
        or not np.isclose(qq.probability.max(), 0.9999)
    ):
        errors.append("Q-Q quantiles are incomplete or unordered")
    clusters = pd.read_csv(output_dir / "cluster_review_population.csv")
    if len(clusters) != 48 or set(clusters.year_month) != months:
        errors.append("Cluster set mismatch")
    if clusters.rows.sum() != EXPECTED_ROWS or not np.isclose(clusters.leverage_sum.sum(), 49):
        errors.append("Cluster totals mismatch")
    coefficients = pd.read_csv(output_dir / "coefficients_population.csv").set_index("term")
    baseline = pd.read_csv(population_dir / "bq2/effect_table_population.csv").set_index("term")
    fields = ["estimate_log_scale", "cluster_robust_se", "ci_low_log_scale", "ci_high_log_scale"]
    if (
        coefficients.index.has_duplicates
        or set(coefficients.index) != set(baseline.index)
        or not np.allclose(
            coefficients.reindex(baseline.index)[fields], baseline[fields], rtol=1e-6, atol=1e-9
        )
    ):
        errors.append("Accepted population coefficients or intervals differ")
    accepted = json.loads((population_dir / "bq2/main_effects_population.json").read_text())
    if not np.isclose(report["smearing_factor"], accepted["smearing_factor"], rtol=1e-7):
        errors.append("Population smearing mismatch")
    calibration = pd.read_csv(output_dir / "calibration_2025_primary_population.csv")
    if len(calibration) != 10 or calibration.rows.sum() != EXPECTED_VALIDATION:
        errors.append("Validation decile counts do not reconcile")
    metrics = report["validation_metrics_2025"]
    for key, column in [
        ("actual_mean", "actual_mean_tip"),
        ("predicted_mean", "predicted_mean_tip"),
    ]:
        if not np.isclose(
            np.average(calibration[column], weights=calibration.rows), metrics[key], atol=1e-9
        ):
            errors.append(f"Validation {key} mismatch")
    if not all(np.isfinite(value) for value in metrics.values()):
        errors.append("Nonfinite validation metrics")
    top = pd.read_csv(output_dir / "influence_top100_population.csv")
    if (
        len(top) != min(100, EXPECTED_ROWS)
        or top.row_position.duplicated().any()
        or not top.row_position.between(0, EXPECTED_ROWS - 1).all()
        or not top.cooks_distance.is_monotonic_decreasing
    ):
        errors.append("Invalid top-influence table")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/group_b/diagnostics"))
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("reports/group_b/full_population/figures/diagnostics"),
    )
    parser.add_argument(
        "--population-dir", type=Path, default=Path("reports/group_b/full_population")
    )
    args = parser.parse_args()
    try:
        errors = audit(args.output_dir, args.figure_dir, args.population_dir)
    except (FileNotFoundError, KeyError, ValueError) as error:
        errors = [f"Population diagnostic evidence missing or malformed: {error}"]
    print(
        json.dumps(
            {
                "population_diagnostics_acceptance": "FAIL" if errors else "PASS",
                "errors": errors,
                "scientific_review": "Requires group review",
            },
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
