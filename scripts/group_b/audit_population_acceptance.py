"""Independently validate the consolidated Group B population outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_MODELS = {"lognormal_ols_duan_smearing", "gamma_glm_log_link"}
EXPECTED_SCENARIOS = {
    "primary",
    "exclude_tips_above_p99_9",
    "exclude_tip_rate_above_1",
    "fare_only",
    "distance_only",
    "gamma_log_link",
    "log_tip_rate_without_fare_predictor",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    output = args.output_dir
    audit = load_json(args.audit_report)
    expected_rows = int(audit["counts"]["group_b_primary_rows"])
    paths = {
        "summary": output / "population_run_summary.json",
        "b2": output / "b2" / "candidate_comparison_population.json",
        "calibration": output / "b2" / "calibration_2025_population.csv",
        "bq2": output / "bq2" / "main_effects_population.json",
        "effects": output / "bq2" / "effect_table_population.csv",
        "adjusted": output / "bq2" / "adjusted_predictions_population.csv",
        "bq3": output / "bq3" / "interactions_population.json",
        "contrasts": output / "bq3" / "platform_contrasts_population.csv",
        "interaction_predictions": (output / "bq3" / "standardized_predictions_population.csv"),
        "bq4": output / "bq4" / "sensitivity_population.json",
        "scenarios": output / "bq4" / "sensitivity_scenarios_population.csv",
        "loo": output / "bq4" / "leave_one_year_out_population.csv",
        "checksums": output / "checksums.sha256",
    }
    errors: list[str] = []
    if audit.get("status") != "PASS":
        errors.append("full cleaned-data audit is not PASS")
    for name, path in paths.items():
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing or empty output: {name}")
    if errors:
        fail(errors)

    summary = load_json(paths["summary"])
    b2 = load_json(paths["b2"])
    bq2 = load_json(paths["bq2"])
    bq3 = load_json(paths["bq3"])
    bq4 = load_json(paths["bq4"])
    calibration = pd.read_csv(paths["calibration"])
    effects = pd.read_csv(paths["effects"])
    adjusted = pd.read_csv(paths["adjusted"])
    contrasts = pd.read_csv(paths["contrasts"])
    interaction_predictions = pd.read_csv(paths["interaction_predictions"])
    scenarios = pd.read_csv(paths["scenarios"])
    loo = pd.read_csv(paths["loo"])

    reports = {"summary": summary, "b2": b2, "bq2": bq2, "bq3": bq3, "bq4": bq4}
    for name, report in reports.items():
        if report.get("status") != "PASS":
            errors.append(f"{name} status is not PASS")
        if report.get("run_mode") != "POPULATION":
            errors.append(f"{name} run mode is not POPULATION")

    row_fields = {
        "summary": summary.get("group_b_rows"),
        "b2": b2.get("group_b_rows"),
        "bq2_available": bq2.get("group_b_rows_available"),
        "bq2_used": bq2.get("rows_used"),
        "bq3_available": bq3.get("group_b_rows_available"),
        "bq3_used": bq3.get("rows_used"),
        "bq4_available": bq4.get("group_b_rows_available"),
        "bq4_used": bq4.get("primary_rows_used"),
    }
    for name, observed in row_fields.items():
        if observed != expected_rows:
            errors.append(f"population row mismatch for {name}: {observed}")

    if set(b2.get("models", {})) != EXPECTED_MODELS:
        errors.append("B2 candidate set is incomplete")
    if b2.get("candidate_selection_status") != "AWAITING_DIAGNOSTIC_REVIEW":
        errors.append("B2 candidate was selected prematurely")
    if set(calibration["model"]) != EXPECTED_MODELS:
        errors.append("calibration candidate set is incomplete")
    if calibration.groupby("model")["prediction_decile"].nunique().min() != 10:
        errors.append("calibration does not contain ten deciles per model")
    if calibration.groupby("model")["rows"].sum().nunique() != 1:
        errors.append("calibration model row totals differ")

    expected_bq2_models = {"M0_trip_time", "M1_primary_main_effects"}
    if set(bq2.get("models", {})) != expected_bq2_models:
        errors.append("B-Q2 nested model set is incomplete")
    required_terms = {
        "log_fare",
        "log1p_miles",
        "year_centered",
        'C(platform, Treatment(reference="Uber"))[T.Lyft]',
    }
    if not required_terms.issubset(set(effects["term"])):
        errors.append("B-Q2 effect table is incomplete")
    if set(adjusted.loc[adjusted["family"] == "platform", "level"]) != {
        "Uber",
        "Lyft",
    }:
        errors.append("B-Q2 platform predictions are incomplete")
    if len(adjusted.loc[adjusted["family"] == "borough"]) != 5:
        errors.append("B-Q2 borough predictions are incomplete")

    expected_bq3_models = {
        "M1_primary_main_effects",
        "M2_prespecified_interactions",
    }
    if set(bq3.get("models", {})) != expected_bq3_models:
        errors.append("B-Q3 nested model set is incomplete")
    if len(contrasts) != 20 or len(interaction_predictions) != 40:
        errors.append("B-Q3 contrast or prediction grid is incomplete")
    if set(contrasts["year"]) != {2022, 2023, 2024, 2025}:
        errors.append("B-Q3 year coverage is incomplete")

    if set(scenarios["scenario"]) != EXPECTED_SCENARIOS:
        errors.append("B-Q4 scenario set is incomplete")
    if len(loo) != 4 or set(loo["omitted_year"]) != {2022, 2023, 2024, 2025}:
        errors.append("B-Q4 leave-one-year-out set is incomplete")
    if not (loo["cluster_count"] == 36).all():
        errors.append("B-Q4 leave-one-year-out cluster counts are not 36")
    primary = scenarios.loc[scenarios["scenario"] == "primary"]
    if len(primary) != 1:
        errors.append("B-Q4 primary row is missing or duplicated")
    else:
        expected = {
            "fare_10_percent": bq2["primary_effects"]["fare_10_percent"]["percent_change"],
            "distance_plus_one_mile_percent": bq2["primary_effects"]["distance_plus_one_mile"][
                "average_percent_change"
            ],
            "one_year_percent": bq2["primary_effects"]["one_year_trend"]["percent_change"],
            "lyft_vs_uber_percent": bq2["primary_effects"]["lyft_vs_uber"]["percent_change"],
        }
        for field, value in expected.items():
            observed = float(primary.iloc[0][field])
            if not np.isclose(observed, value, atol=1e-10, rtol=0.0):
                errors.append(f"B-Q2/B-Q4 primary mismatch: {field}")

    numeric_frames = {
        "calibration": calibration.select_dtypes(include="number"),
        "effects": effects.select_dtypes(include="number").dropna(axis=1, how="all"),
        "adjusted": adjusted.select_dtypes(include="number"),
        "contrasts": contrasts.select_dtypes(include="number"),
        "interaction_predictions": interaction_predictions.select_dtypes(include="number"),
        "loo": loo.select_dtypes(include="number"),
    }
    for name, frame in numeric_frames.items():
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values[~np.isnan(values)]).all():
            errors.append(f"nonfinite numeric output: {name}")

    for report, figure_subdir in (
        (b2, "b2"),
        (bq2, "bq2"),
        (bq3, "bq3"),
        (bq4, "bq4"),
    ):
        for figure_name in report.get("figures", []):
            figure = output / "figures" / figure_subdir / figure_name
            if not figure.is_file() or figure.stat().st_size == 0:
                errors.append(f"missing or empty figure: {figure_name}")

    checksum_records = {}
    for line in paths["checksums"].read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        checksum_records[relative] = digest
    for relative, digest in checksum_records.items():
        path = output / relative
        if not path.is_file() or file_sha256(path) != digest:
            errors.append(f"checksum mismatch: {relative}")

    for metrics in (
        b2["models"]["lognormal_ols_duan_smearing"]["metrics_2025"],
        b2["models"]["gamma_glm_log_link"]["metrics_2025"],
    ):
        if not all(math.isfinite(float(value)) for value in metrics.values()):
            errors.append("B2 validation metrics contain nonfinite values")

    if errors:
        fail(errors)

    print(f"audited_group_b_rows={expected_rows}")
    print(f"development_rows={summary['development_rows']}")
    print(f"validation_rows={summary['validation_rows']}")
    print(f"cluster_count={summary['cluster_count']}")
    print(f"candidate_metric_leader={b2['metric_leader_by_rmse_only']}")
    print("bq2_bq4_primary_consistency=PASS")
    print("GROUP B FULL-POPULATION ACCEPTANCE: PASS")


def fail(errors: list[str]) -> None:
    print("GROUP B FULL-POPULATION ACCEPTANCE: FAIL")
    for error in errors:
        print(f"- {error}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
