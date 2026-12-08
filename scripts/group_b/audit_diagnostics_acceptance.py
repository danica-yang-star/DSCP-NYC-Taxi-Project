"""Independently check full diagnostic artifacts; PASS is an execution check only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def check_hashes(directory: Path, manifest: dict[str, str]) -> list[str]:
    errors = []
    for name, expected in manifest.items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Missing or modified artifact: {name}")
    return errors


def audit(output_dir: Path, figure_dir: Path) -> list[str]:
    report = json.loads((output_dir / "diagnostics_full.json").read_text())
    errors = []
    required = {
        "execution_status": "PASS",
        "run_mode": "FULL",
        "rows_used": 903434,
        "parameter_count": 49,
        "design_rank": 49,
        "cluster_count": 48,
        "cluster_variable": "year_month",
        "cov_type": "cluster",
        "use_correction": True,
        "inference_use_t": False,
        "bq2_reproduction": "PASS",
    }
    for key, value in required.items():
        if report.get(key) != value:
            errors.append(f"Invalid {key}")
    if not np.isclose(report["leverage_sum"], 49, atol=1e-7):
        errors.append("Hat matrix trace does not equal design rank")
    if abs(report["residual_mean"]) > 1e-8:
        errors.append("OLS residual mean is not near zero")
    if not 0 <= report["leverage_max"] < 1 or report["cooks_max"] < 0:
        errors.append("Invalid influence summary")
    expected_tables = {
        "residual_spread_full.csv",
        "qq_quantiles_full.csv",
        "influence_top100_full.csv",
        "cluster_review_full.csv",
        "calibration_2025_primary_full.csv",
        "coefficients_full.csv",
    }
    expected_figures = {"primary_diagnostics_full.png", "primary_validation_calibration_full.png"}
    if set(report.get("table_sha256", {})) != expected_tables:
        errors.append("Incomplete table manifest")
    if set(report.get("figures", [])) != expected_figures:
        errors.append("Incomplete figure set")
    if set(report.get("figure_sha256", {})) != expected_figures:
        errors.append("Incomplete figure manifest")
    if len(report.get("input_sha256", {})) != 48:
        errors.append("Expected 48 source hashes")
    for directory, manifest in [
        (output_dir, report.get("table_sha256", {})),
        (figure_dir, report.get("figure_sha256", {})),
    ]:
        errors.extend(check_hashes(directory, manifest))
    for name, expected in report.get("frozen_evidence_sha256", {}).items():
        path = Path(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Frozen evidence changed: {name}")
    for name in expected_tables:
        table = pd.read_csv(output_dir / name)
        numeric = table.select_dtypes(include="number").to_numpy()
        # The coefficient table intentionally has undefined intercept transformations.
        if name != "coefficients_full.csv" and not np.isfinite(numeric).all():
            errors.append(f"Nonfinite table: {name}")
    spread = pd.read_csv(output_dir / "residual_spread_full.csv")
    if spread.rows.sum() != 903434 or len(spread) != 20 or (spread.residual_log_sd < 0).any():
        errors.append("Spread bins do not reconcile")
    qq = pd.read_csv(output_dir / "qq_quantiles_full.csv")
    if (
        not (qq.probability.diff().dropna() > 0).all()
        or not (qq.standardized_residual_quantile.diff().dropna() >= 0).all()
    ):
        errors.append("Q-Q quantiles are not ordered")
    clusters = pd.read_csv(output_dir / "cluster_review_full.csv")
    expected_months = {year * 100 + month for year in range(2022, 2026) for month in range(1, 13)}
    if len(clusters) != 48 or set(clusters.year_month) != expected_months:
        errors.append("Cluster set mismatch")
    if clusters.rows.sum() != 903434 or not np.isclose(clusters.leverage_sum.sum(), 49):
        errors.append("Cluster totals do not reconcile")
    coefficients = pd.read_csv(output_dir / "coefficients_full.csv").set_index("term")
    baseline = pd.read_csv("reports/group_b/bq2/effect_table_full.csv").set_index("term")
    fields = ["estimate_log_scale", "cluster_robust_se", "ci_low_log_scale", "ci_high_log_scale"]
    if set(coefficients.index) != set(baseline.index) or not np.allclose(
        coefficients.reindex(baseline.index)[fields], baseline[fields], rtol=1e-7, atol=1e-9
    ):
        errors.append("B-Q2 coefficients or clustered intervals differ")
    frozen = json.loads(Path("reports/group_b/bq2/main_effects_full.json").read_text())
    if report["formula"] != frozen["models"]["M1_primary_main_effects"]["formula"]:
        errors.append("Formula mismatch")
    for field in ["smearing_factor", "r_squared"]:
        expected = (
            frozen[field]
            if field == "smearing_factor"
            else frozen["models"]["M1_primary_main_effects"][field]
        )
        if not np.isclose(report[field], expected, rtol=1e-9, atol=1e-10):
            errors.append(f"Frozen {field} mismatch")
    validation = report["validation"]
    if (
        validation["development_rows"],
        validation["validation_rows"],
        validation["development_cluster_count"],
    ) != (673048, 230386, 36):
        errors.append("Development/validation split mismatch")
    calibration = pd.read_csv(output_dir / "calibration_2025_primary_full.csv")
    if len(calibration) != 10 or calibration.rows.sum() != 230386:
        errors.append("Calibration deciles do not reconcile")
    for field, column in [
        ("actual_mean", "actual_mean_tip"),
        ("predicted_mean", "predicted_mean_tip"),
    ]:
        weighted = np.average(calibration[column], weights=calibration.rows)
        if not np.isclose(weighted, validation["metrics_2025"][field], atol=1e-10):
            errors.append(f"Calibration {field} mismatch")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/group_b/diagnostics"))
    parser.add_argument(
        "--figure-dir", type=Path, default=Path("reports/group_b/figures/diagnostics")
    )
    args = parser.parse_args()
    try:
        errors = audit(args.output_dir, args.figure_dir)
    except (FileNotFoundError, KeyError, ValueError) as error:
        errors = [f"Diagnostic evidence missing or malformed: {error}"]
    print(
        json.dumps(
            {
                "execution_acceptance": "FAIL" if errors else "PASS",
                "errors": errors,
                "scientific_adequacy": "Requires review of tails, spread and influence",
            },
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
