"""Diagnose the accepted population B-Q2 model using batched Parquet reads.

Coefficients for the full population are reused, not selected or refitted on a
plotting sample. Disk-backed vectors allow exact full-population quantiles without
constructing the 180-million-row design matrix in memory.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.group_b.population_pipeline import (
    M1_NAMES,
    SOURCE_COLUMNS,
    LinearFit,
    SufficientStatistics,
    build_design,
    effect_table,
    fit_ols,
    prediction_metrics,
    sha256,
)

plt.switch_backend("Agg")
EXPECTED_ROWS = 180_532_712
EXPECTED_DEVELOPMENT = 134_416_843
EXPECTED_VALIDATION = 46_115_869
SEED = 20261130
FIELDS = ["estimate_log_scale", "cluster_robust_se", "ci_low_log_scale", "ci_high_log_scale"]


def iter_population(files: list[Path], batch_size: int) -> Iterator[tuple[int, pd.DataFrame]]:
    """Read only frozen predictors, response, validity flag and unit weights."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    for path in files:
        year, month = map(int, path.stem.removeprefix("model_full_").split("-"))
        for batch in pq.ParquetFile(path).iter_batches(
            columns=[*SOURCE_COLUMNS, "sample_weight"], batch_size=batch_size
        ):
            valid = pc.fill_null(batch.column("valid_for_primary_model"), False)
            positive = pc.greater(batch.column("tips"), 0.0)
            table = pa.Table.from_batches([batch]).filter(pc.and_(valid, positive))
            if not table.num_rows:
                continue
            frame = table.to_pandas()
            if not (frame["sample_weight"] == 1).all():
                raise ValueError("Population diagnostics require unit weights, not sample weights")
            if not ((frame.year == year) & (frame.month == month)).all():
                raise ValueError(f"Month labels do not match {path.name}")
            yield year * 100 + month, frame
        print(f"read={path.name}", flush=True)


def influence_values(
    design: np.ndarray, residual: np.ndarray, bread: np.ndarray, sigma2: float, p: int
) -> tuple[np.ndarray, np.ndarray]:
    leverage = np.einsum("ij,jk,ik->i", design, bread, design, optimize=True)
    if np.any(leverage < -1e-10) or np.any(leverage >= 1):
        raise ValueError("Invalid leverage")
    leverage = np.maximum(leverage, 0.0)
    cooks = residual**2 * leverage / (p * sigma2 * (1.0 - leverage) ** 2)
    return leverage, cooks


def retain_top(current: np.ndarray, values: np.ndarray, limit: int = 1000) -> np.ndarray:
    """Keep large influence scores; never retain the full row-level score array."""
    if len(values) > limit:
        values = values[np.argpartition(values[:, 2], -limit)[-limit:]]
    combined = np.concatenate([current, values])
    order = np.lexsort((combined[:, 0], -combined[:, 2]))
    return combined[order[:limit]]


def binned_summary(fitted: np.ndarray, residual: np.ndarray, batch_size: int) -> pd.DataFrame:
    # np.quantile copies one scalar disk-backed vector, not an n-by-p design.
    edges = np.unique(np.quantile(fitted, np.linspace(0, 1, 21)))
    count = len(edges) - 1
    totals = np.zeros((count, 4))
    for start in range(0, len(fitted), batch_size):
        x = np.asarray(fitted[start : start + batch_size])
        r = np.asarray(residual[start : start + batch_size])
        bins = np.searchsorted(edges[1:-1], x, side="left")
        for index, weights in enumerate([None, x, r, r**2]):
            totals[:, index] += np.bincount(bins, weights=weights, minlength=count)
    rows, x_sum, r_sum, r2_sum = totals.T
    variance = np.maximum((r2_sum - r_sum**2 / rows) / (rows - 1), 0.0)
    return pd.DataFrame(
        {
            "bin": np.arange(1, count + 1),
            "rows": rows.astype(np.int64),
            "fitted_log_mean": x_sum / rows,
            "residual_log_mean": r_sum / rows,
            "residual_log_sd": np.sqrt(variance),
        }
    )


def calibration_summary(actual: np.ndarray, predicted: np.ndarray, batch_size: int) -> pd.DataFrame:
    edges = np.unique(np.quantile(predicted, np.linspace(0, 1, 11)))
    count = len(edges) - 1
    totals = np.zeros((count, 3))
    for start in range(0, len(actual), batch_size):
        y = np.asarray(actual[start : start + batch_size])
        p = np.asarray(predicted[start : start + batch_size])
        bins = np.searchsorted(edges[1:-1], p, side="left")
        for index, weights in enumerate([None, y, p]):
            totals[:, index] += np.bincount(bins, weights=weights, minlength=count)
    rows, y_sum, p_sum = totals.T
    return pd.DataFrame(
        {
            "model": "BQ2_primary_2022_2024_population",
            "prediction_decile": np.arange(1, count + 1),
            "rows": rows.astype(np.int64),
            "actual_mean_tip": y_sum / rows,
            "predicted_mean_tip": p_sum / rows,
        }
    )


def make_figures(
    plot: np.ndarray,
    spread: pd.DataFrame,
    qq: pd.DataFrame,
    top: np.ndarray,
    calibration: pd.DataFrame,
    figure_dir: Path,
) -> list[str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    names = ["primary_diagnostics_population.png", "primary_validation_calibration_population.png"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    axes[0, 0].scatter(plot[:, 0], plot[:, 1], s=2, alpha=0.12)
    axes[0, 0].plot(spread.fitted_log_mean, spread.residual_log_mean, color="black")
    axes[0, 0].axhline(0, color="gray", linewidth=0.8)
    axes[0, 0].set(
        title="Accepted population B-Q2: residuals",
        xlabel="Fitted log tip (log USD)",
        ylabel="Residual (log USD)",
    )
    axes[0, 1].plot(qq.normal_quantile, qq.standardized_residual_quantile, ".", markersize=3)
    axes[0, 1].plot([-4, 4], [-4, 4], color="gray", linewidth=0.8)
    axes[0, 1].set(
        title="Exact population Q-Q quantiles",
        xlabel="Standard normal quantile",
        ylabel="Residual / residual SD",
    )
    axes[1, 0].plot(spread.fitted_log_mean, spread.residual_log_sd, "o-")
    axes[1, 0].set(
        title="Population residual spread: 20 fitted bins",
        xlabel="Mean fitted log tip (log USD)",
        ylabel="Residual SD (log USD)",
    )
    axes[1, 1].scatter(top[:, 1], top[:, 2], s=5)
    axes[1, 1].set(
        title="Largest 1,000 OLS Cook's distances", xlabel="OLS leverage", ylabel="Cook's distance"
    )
    fig.suptitle("Group B population, 2022-2025 | conditional positive-tip associations")
    fig.savefig(figure_dir / names[0], dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(
        calibration.predicted_mean_tip,
        calibration.actual_mean_tip,
        "o-",
        label="2025 population decile means (B-Q2)",
    )
    limit = max(calibration.actual_mean_tip.max(), calibration.predicted_mean_tip.max()) * 1.05
    ax.plot([0, limit], [0, limit], color="gray", label="Equal observed and predicted mean")
    ax.set(
        title="2025 population validation | 2022-2024 fitting and smearing only",
        xlabel="Predicted mean positive tip (USD)",
        ylabel="Observed mean positive tip (USD)",
    )
    ax.legend(fontsize=8)
    fig.savefig(figure_dir / names[1], dpi=180)
    plt.close(fig)
    return names


def run_diagnostics(
    input_dir: Path,
    work_dir: Path,
    output_dir: Path,
    figure_dir: Path,
    population_dir: Path,
    audit_path: Path,
    batch_size: int = 100_000,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    started = time.perf_counter()
    accepted_path = population_dir / "bq2/main_effects_population.json"
    effects_path = population_dir / "bq2/effect_table_population.csv"
    accepted = json.loads(accepted_path.read_text())
    audit = json.loads(audit_path.read_text())
    if accepted.get("run_mode") != "POPULATION" or accepted.get("rows_used") != EXPECTED_ROWS:
        raise ValueError("Accepted evidence is not the final Group B population")
    if audit.get("status") != "PASS" or audit["counts"]["group_b_primary_rows"] != EXPECTED_ROWS:
        raise ValueError("Population audit does not reconcile")
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    expected_months = {y * 100 + m for y in range(2022, 2026) for m in range(1, 13)}
    files = [
        input_dir / f"model_full_{month // 100}-{month % 100:02d}.parquet"
        for month in sorted(expected_months)
    ]
    if set(input_dir.glob("model_full_*.parquet")) != set(files):
        raise ValueError("Expected the 48 model_full monthly files, not sampled Parquet files")
    audited = {item["file"]: item for item in audit["monthly_files"]}
    manifest = []
    for path in files:
        stat = path.stat()
        rows = pq.ParquetFile(path).metadata.num_rows
        if (
            stat.st_size != audited[path.name]["bytes"]
            or rows != audited[path.name]["metadata_rows"]
        ):
            raise ValueError(f"Input metadata differs from the full-clean audit: {path.name}")
        manifest.append(
            {
                "name": path.name,
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "cleaned_rows": rows,
            }
        )
    expected = pd.read_csv(effects_path).set_index("term")
    if set(expected.index) != set(M1_NAMES) or expected.index.has_duplicates:
        raise ValueError("Accepted coefficient names do not match the frozen primary design")
    beta = expected.loc[list(M1_NAMES), "estimate_log_scale"].to_numpy()
    work_dir.mkdir(parents=True, exist_ok=True)
    required_bytes = 8 * (2 * EXPECTED_ROWS + 2 * EXPECTED_VALIDATION)
    if shutil.disk_usage(work_dir).free < required_bytes * 1.2:
        raise ValueError("Insufficient scratch disk for population diagnostic vectors")
    fitted = np.memmap(
        work_dir / "fitted_population.dat", mode="w+", dtype="float64", shape=EXPECTED_ROWS
    )
    residual = np.memmap(
        work_dir / "residual_population.dat", mode="w+", dtype="float64", shape=EXPECTED_ROWS
    )
    sufficient = SufficientStatistics.empty(M1_NAMES)
    development = SufficientStatistics.empty(M1_NAMES)
    primary = LinearFit("accepted_population_primary", sufficient, beta, 0.0)
    positions = np.sort(
        np.random.default_rng(SEED).choice(EXPECTED_ROWS, min(20000, EXPECTED_ROWS), replace=False)
    )
    plot = np.empty((len(positions), 2))
    offset = 0
    residual_sum = 0.0
    counts: dict[int, int] = {}
    print("pass=1 accepted-coefficient residuals, crossproducts and cluster scores", flush=True)
    for month, frame in iter_population(files, batch_size):
        matrix, _, _ = build_design(frame)
        design = matrix[:, : len(M1_NAMES)]
        y = np.log(frame.tips.to_numpy())
        end = offset + len(frame)
        if end > EXPECTED_ROWS:
            raise ValueError("More Group B rows than accepted population")
        eta = design @ beta
        error = y - eta
        fitted[offset:end], residual[offset:end] = eta, error
        sufficient.update(design, y)
        if month // 100 <= 2024:
            development.update(design, y)
        primary.add_cluster_score(month, design.T @ error)
        primary.sse += float(error @ error)
        primary.smearing_sum += float(np.exp(error).sum())
        primary.smearing_rows += len(error)
        residual_sum += float(error.sum())
        counts[month] = counts.get(month, 0) + len(frame)
        low, high = np.searchsorted(positions, [offset, end])
        selected = positions[low:high] - offset
        plot[low:high, 0], plot[low:high, 1] = eta[selected], error[selected]
        offset = end
    if offset != EXPECTED_ROWS or set(counts) != expected_months:
        raise ValueError("Population row or month coverage mismatch")
    if development.n != EXPECTED_DEVELOPMENT:
        raise ValueError("Development row count mismatch")
    fitted.flush()
    residual.flush()
    primary.finalize_cluster_covariance()
    reconstructed = fit_ols("normal_equation_check", sufficient)
    if not np.allclose(reconstructed.beta, beta, rtol=1e-7, atol=1e-9):
        raise ValueError("Accepted coefficients fail the population normal-equation check")
    coefficients = effect_table(primary)
    observed = coefficients.set_index("term").reindex(expected.index)
    if not np.allclose(observed[FIELDS], expected[FIELDS], rtol=1e-6, atol=1e-9):
        raise ValueError("Population coefficients or clustered inference do not reproduce")
    if not np.isclose(primary.smearing_factor(), accepted["smearing_factor"], rtol=1e-7, atol=1e-9):
        raise ValueError("Accepted smearing factor does not reproduce")
    sigma2 = primary.sse / (EXPECTED_ROWS - len(beta))
    accepted_sd = accepted["models"]["M1_primary_main_effects"][
        "residual_standard_deviation_log_scale"
    ]
    if not np.isclose(np.sqrt(sigma2), accepted_sd, rtol=1e-7, atol=1e-9):
        raise ValueError("Accepted residual SD does not reproduce")
    dev_fit = fit_ols("same_BQ2_formula_development_only", development)
    bread = np.linalg.pinv(sufficient.xtx, hermitian=True)
    actual = np.memmap(
        work_dir / "validation_actual_population.dat",
        mode="w+",
        dtype="float64",
        shape=EXPECTED_VALIDATION,
    )
    predicted = np.memmap(
        work_dir / "validation_prediction_population.dat",
        mode="w+",
        dtype="float64",
        shape=EXPECTED_VALIDATION,
    )
    top = np.empty((0, 3))
    rows_by_cluster = []
    offset = validation_offset = 0
    smear_sum = 0.0
    high_h = high_d = 0
    h_sum = h_max = d_max = 0.0
    influence_months: dict[int, dict[str, Any]] = {}
    print("pass=2 population influence and development-only validation", flush=True)
    for month, frame in iter_population(files, batch_size):
        matrix, _, _ = build_design(frame)
        design = matrix[:, : len(M1_NAMES)]
        end = offset + len(frame)
        error = np.asarray(residual[offset:end])
        h, d = influence_values(design, error, bread, sigma2, len(beta))
        top = retain_top(top, np.column_stack([np.arange(offset, end), h, d]))
        high_h += int((h > 2 * len(beta) / EXPECTED_ROWS).sum())
        high_d += int((d > 4 / EXPECTED_ROWS).sum())
        h_sum += float(h.sum())
        h_max, d_max = max(h_max, float(h.max())), max(d_max, float(d.max()))
        item = influence_months.setdefault(
            month,
            {
                "year_month": month,
                "rows": 0,
                "leverage_sum": 0.0,
                "cooks_sum": 0.0,
                "cooks_max": 0.0,
                "residual_log_sum": 0.0,
            },
        )
        item["rows"] += len(frame)
        item["leverage_sum"] += float(h.sum())
        item["cooks_sum"] += float(d.sum())
        item["cooks_max"] = max(item["cooks_max"], float(d.max()))
        item["residual_log_sum"] += float(error.sum())
        dev_eta = design @ dev_fit.beta
        if month // 100 <= 2024:
            smear_sum += float(np.exp(np.log(frame.tips.to_numpy()) - dev_eta).sum())
        else:
            stop = validation_offset + len(frame)
            if stop > EXPECTED_VALIDATION:
                raise ValueError("Validation row count exceeds accepted split")
            actual[validation_offset:stop] = frame.tips.to_numpy()
            predicted[validation_offset:stop] = dev_eta
            validation_offset = stop
        offset = end
    if validation_offset != EXPECTED_VALIDATION or offset != EXPECTED_ROWS:
        raise ValueError("Validation or influence row count mismatch")
    for item in influence_months.values():
        item["residual_log_mean"] = item.pop("residual_log_sum") / item["rows"]
        rows_by_cluster.append(item)
    if not np.isclose(h_sum, len(beta), atol=1e-6):
        raise ValueError("Population leverage trace does not match design rank")
    dev_smear = smear_sum / EXPECTED_DEVELOPMENT
    np.exp(predicted, out=predicted)
    predicted *= dev_smear
    actual.flush()
    predicted.flush()
    metrics = prediction_metrics(actual, predicted)
    print("stage=exact population quantiles and validation deciles", flush=True)
    spread = binned_summary(fitted, residual, batch_size)
    probabilities = np.unique(np.r_[np.linspace(0.001, 0.999, 199), 0.0001, 0.01, 0.99, 0.9999])
    qq = pd.DataFrame(
        {
            "probability": probabilities,
            "normal_quantile": norm.ppf(probabilities),
            "standardized_residual_quantile": np.quantile(residual, probabilities)
            / np.sqrt(sigma2),
        }
    )
    calibration = calibration_summary(actual, predicted, batch_size)
    figures = make_figures(plot, spread, qq, top, calibration, figure_dir)
    tables = {
        "coefficients_population.csv": coefficients,
        "residual_spread_population.csv": spread,
        "qq_quantiles_population.csv": qq,
        "calibration_2025_primary_population.csv": calibration,
        "cluster_review_population.csv": pd.DataFrame(rows_by_cluster),
        "influence_top100_population.csv": pd.DataFrame(
            {
                "row_position": top[:100, 0].astype(np.int64),
                "leverage": top[:100, 1],
                "cooks_distance": top[:100, 2],
            }
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / name, index=False)
    for record, path in zip(manifest, files, strict=True):
        stat = path.stat()
        if (record["bytes"], record["mtime_ns"]) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError(f"Input changed during diagnostics: {path.name}")
    report = {
        "execution_status": "PASS",
        "scientific_review": "PENDING_GROUP_REVIEW",
        "run_mode": "POPULATION",
        "rows_used": EXPECTED_ROWS,
        "cluster_count": 48,
        "parameter_count": len(beta),
        "cluster_variable": "year_month",
        "cov_type": "cluster",
        "use_correction": True,
        "inference_use_t": False,
        "bq2_population_reproduction": "PASS",
        "development_rows": development.n,
        "validation_rows": validation_offset,
        "smearing_factor": primary.smearing_factor(),
        "development_smearing_factor": dev_smear,
        "validation_metrics_2025": metrics,
        "residual_mean": residual_sum / EXPECTED_ROWS,
        "residual_sd": np.sqrt(sigma2),
        "design_rank": int(np.linalg.matrix_rank(sufficient.xtx)),
        "leverage_sum": h_sum,
        "leverage_max": h_max,
        "cooks_max": d_max,
        "leverage_above_2p_over_n": high_h,
        "cooks_above_4_over_n": high_d,
        "plotting_rows": len(positions),
        "plotting_seed": SEED,
        "quantiles": "Exact NumPy quantiles of disk-backed full-population vectors",
        "validation_scope": "Same 49-parameter B-Q2 formula, 2022-2024 fit/smearing only; "
        "distinct from 54-parameter B2 candidate validation",
        "influence_scope": "OLS geometry screening only; no observation deletion and no "
        "claim of influence on clustered covariance",
        "input_manifest": manifest,
        "figures": figures,
        "table_sha256": {name: sha256(output_dir / name) for name in tables},
        "figure_sha256": {name: sha256(figure_dir / name) for name in figures},
        "evidence_sha256": {str(p): sha256(p) for p in [accepted_path, effects_path, audit_path]},
        "runtime": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "pyarrow", "scipy", "matplotlib"]
        },
        "batch_size": batch_size,
        "scratch_vector_bytes": required_bytes,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "observational_boundary": "Conditional associations among valid positive-tip trips only",
    }
    (output_dir / "diagnostics_population.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--work-dir", type=Path, default=Path("data/interim/group_b_population_diagnostics_work")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/group_b/diagnostics"))
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("reports/group_b/full_population/figures/diagnostics"),
    )
    parser.add_argument(
        "--population-dir", type=Path, default=Path("reports/group_b/full_population")
    )
    parser.add_argument(
        "--audit-report", type=Path, default=Path("reports/audits/full_clean_2022_2025.json")
    )
    parser.add_argument("--batch-size", type=int, default=100000)
    args = parser.parse_args()
    report = run_diagnostics(
        args.input_dir,
        args.work_dir,
        args.output_dir,
        args.figure_dir,
        args.population_dir,
        args.audit_report,
        args.batch_size,
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in ["execution_status", "run_mode", "rows_used", "elapsed_seconds"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
