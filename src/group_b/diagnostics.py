"""Diagnose the frozen B-Q2 model without model selection or observation deletion."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.group_b.main_effects import SOURCE_COLUMNS, main_effect_formula, parameter_effect_table
from src.group_b.model_candidates import calibration_table, prediction_metrics, prepare_frame

plt.switch_backend("Agg")
FORMULA = main_effect_formula("M1_primary_main_effects")
SEED = 20261129


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fit_primary(frame: pd.DataFrame) -> Any:
    """Reconstruct only the existing primary specification and covariance settings."""
    import statsmodels.formula.api as smf

    return smf.ols(FORMULA, data=frame).fit(
        cov_type="cluster",
        cov_kwds={"groups": frame["year_month"], "use_correction": True},
    )


def influence_arrays(result: Any, chunk_size: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """OLS geometry only; avoid n-by-n matrices and n leave-one-out refits."""
    design = np.asarray(result.model.exog)
    covariance = np.asarray(result.normalized_cov_params)
    leverage = np.empty(len(design))
    for start in range(0, len(design), chunk_size):
        chunk = design[start : start + chunk_size]
        leverage[start : start + len(chunk)] = np.einsum(
            "ij,jk,ik->i", chunk, covariance, chunk, optimize=True
        )
    if np.any(leverage < -1e-10) or np.any(leverage >= 1):
        raise ValueError("Invalid leverage; review design rank and singleton cells")
    leverage = np.maximum(leverage, 0)
    studentized = np.asarray(result.resid) / np.sqrt(result.mse_resid * (1 - leverage))
    cooks = studentized**2 * leverage / (design.shape[1] * (1 - leverage))
    return leverage, cooks


def residual_tables(result: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use every fitted row for spread bins and empirical Q-Q quantiles."""
    values = pd.DataFrame({"fitted_log": result.fittedvalues, "residual_log": result.resid})
    values["bin"] = pd.qcut(values["fitted_log"], 20, labels=False, duplicates="drop") + 1
    spread = values.groupby("bin", observed=True).agg(
        rows=("residual_log", "size"),
        fitted_log_mean=("fitted_log", "mean"),
        residual_log_mean=("residual_log", "mean"),
        residual_log_sd=("residual_log", "std"),
    )
    probabilities = np.unique(np.r_[np.linspace(0.001, 0.999, 199), 0.0001, 0.01, 0.99, 0.9999])
    residual = np.asarray(result.resid)
    qq = pd.DataFrame(
        {
            "probability": probabilities,
            "normal_quantile": norm.ppf(probabilities),
            "standardized_residual_quantile": np.quantile(residual, probabilities)
            / np.sqrt(result.mse_resid),
        }
    )
    return spread.reset_index(), qq


def validation_diagnostics(frame: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Use 2022-2024 only for fitting/smearing; reserve all of 2025 for calibration."""
    development = frame.loc[frame["year"].between(2022, 2024)]
    validation = frame.loc[frame["year"] == 2025]
    result = fit_primary(development)
    smearing = float(np.exp(result.resid).mean())
    predicted = np.exp(result.predict(validation)) * smearing
    calibration = calibration_table(validation["tips"], predicted, "BQ2_primary_2022_2024")
    return {
        "development_rows": len(development),
        "validation_rows": len(validation),
        "development_cluster_count": int(development["year_month"].nunique()),
        "smearing_factor_development_only": smearing,
        "metrics_2025": prediction_metrics(validation["tips"].to_numpy(), predicted),
        "scope": "49-parameter B-Q2 main-effects model; distinct from 54-parameter B2 candidates",
    }, calibration


def create_figures(
    result: Any,
    spread: pd.DataFrame,
    qq: pd.DataFrame,
    calibration: pd.DataFrame,
    leverage: np.ndarray,
    cooks: np.ndarray,
    figure_dir: Path,
) -> list[str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    n = int(result.nobs)
    positions = np.sort(np.random.default_rng(SEED).choice(n, min(20000, n), replace=False))
    fitted, residual = np.asarray(result.fittedvalues), np.asarray(result.resid)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    axes[0, 0].scatter(fitted[positions], residual[positions], s=2, alpha=0.12)
    axes[0, 0].plot(spread.fitted_log_mean, spread.residual_log_mean, color="black")
    axes[0, 0].axhline(0, color="gray", linewidth=0.8)
    axes[0, 0].set(
        xlabel="Fitted log tip (log USD)",
        ylabel="Residual (log USD)",
        title="Frozen primary model: log residuals",
    )
    axes[0, 1].plot(qq.normal_quantile, qq.standardized_residual_quantile, ".", markersize=3)
    axes[0, 1].plot([-4, 4], [-4, 4], color="gray", linewidth=0.8)
    axes[0, 1].set(
        xlabel="Standard normal quantile",
        ylabel="Residual / residual SD",
        title="Q-Q quantiles of all fitted rows",
    )
    axes[1, 0].plot(spread.fitted_log_mean, spread.residual_log_sd, "o-")
    axes[1, 0].set(
        xlabel="Mean fitted log tip (log USD)",
        ylabel="Residual SD (log USD)",
        title="Residual spread across 20 fitted-value bins",
    )
    ordered = np.argsort(cooks)[-min(1000, n) :]
    axes[1, 1].scatter(leverage[ordered], cooks[ordered], s=5)
    axes[1, 1].set(
        xlabel="OLS leverage",
        ylabel="Cook's distance",
        title="Largest 1,000 observation influence scores",
    )
    fig.suptitle("Group B positive-tip trips, 2022-2025 | frozen B-Q2 specification")
    names = ["primary_diagnostics_full.png", "primary_validation_calibration_full.png"]
    fig.savefig(figure_dir / names[0], dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(
        calibration.predicted_mean_tip,
        calibration.actual_mean_tip,
        "o-",
        label="2025 decile means (49-parameter B-Q2)",
    )
    limit = max(calibration.actual_mean_tip.max(), calibration.predicted_mean_tip.max()) * 1.05
    ax.plot([0, limit], [0, limit], color="gray", label="Equal observed and predicted mean")
    ax.set(
        xlabel="Predicted mean positive tip (USD)",
        ylabel="Observed mean positive tip (USD)",
        title="2025 validation | fit and smearing from 2022-2024 only",
    )
    ax.legend(fontsize=8)
    fig.savefig(figure_dir / names[1], dpi=180)
    plt.close(fig)
    return names


def run_diagnostics(sample_dir: Path, output_dir: Path, figure_dir: Path) -> dict[str, Any]:
    import pyarrow.dataset as ds

    config_path = Path("configs/group_b/bq2_main_effects_v1.json")
    baseline_path = Path("reports/group_b/bq2/main_effects_full.json")
    effects_path = Path("reports/group_b/bq2/effect_table_full.csv")
    decision_path = Path("reports/group_b/b2/model_selection_decision.json")
    config = json.loads(config_path.read_text())
    baseline = json.loads(baseline_path.read_text())
    decision = json.loads(decision_path.read_text())
    if config["status"] != "FROZEN_BEFORE_MAIN_EFFECTS_FIT":
        raise ValueError("B-Q2 frozen status mismatch")
    if decision["selected_primary_model"] != "lognormal_ols_duan_smearing":
        raise ValueError("Frozen response family mismatch")
    if baseline["models"]["M1_primary_main_effects"]["formula"] != FORMULA:
        raise ValueError("Frozen formula mismatch")
    files = sorted(sample_dir.glob("model_sample_*.parquet"))
    if len(files) != 48:
        raise ValueError("Expected exactly 48 monthly sample Parquet files")
    dataset = ds.dataset([str(path) for path in files], format="parquet")
    population = (ds.field("valid_for_primary_model") == True) & (ds.field("tips") > 0)  # noqa: E712
    frame = prepare_frame(
        dataset.to_table(columns=list(SOURCE_COLUMNS), filter=population).to_pandas()
    )
    frame["year_month"] = frame["year"].astype(int) * 100 + frame["month"].astype(int)
    expected_months = {year * 100 + month for year in range(2022, 2026) for month in range(1, 13)}
    if len(frame) != 903434 or set(frame.year_month) != expected_months:
        raise ValueError("Full Group B population does not reconcile")
    result = fit_primary(frame)
    if int(result.nobs) != len(frame):
        raise ValueError("Model silently dropped eligible rows")
    effects = parameter_effect_table(result)
    expected = pd.read_csv(effects_path).set_index("term")
    observed = effects.set_index("term").reindex(expected.index)
    fields = ["estimate_log_scale", "cluster_robust_se", "ci_low_log_scale", "ci_high_log_scale"]
    if set(effects.term) != set(expected.index) or not np.allclose(
        observed[fields], expected[fields], rtol=1e-7, atol=1e-9
    ):
        raise ValueError("Frozen B-Q2 coefficient/inference reproduction failed")
    smearing = float(np.exp(result.resid).mean())
    if not np.isclose(smearing, baseline["smearing_factor"], rtol=1e-9, atol=1e-10):
        raise ValueError("Frozen B-Q2 smearing reproduction failed")
    leverage, cooks = influence_arrays(result)
    spread, qq = residual_tables(result)
    validation, calibration = validation_diagnostics(frame)
    n, p = int(result.nobs), len(result.params)
    cluster_table = (
        pd.DataFrame(
            {
                "year_month": frame.year_month.to_numpy(),
                "cooks_distance": cooks,
                "leverage": leverage,
                "residual_log": np.asarray(result.resid),
            }
        )
        .groupby("year_month")
        .agg(
            rows=("leverage", "size"),
            leverage_sum=("leverage", "sum"),
            cooks_sum=("cooks_distance", "sum"),
            cooks_max=("cooks_distance", "max"),
            residual_log_mean=("residual_log", "mean"),
        )
        .reset_index()
    )
    top = np.argsort(-cooks, kind="stable")[:100]
    influence = pd.DataFrame(
        {"row_position": top, "leverage": leverage[top], "cooks_distance": cooks[top]}
    )
    figures = create_figures(result, spread, qq, calibration, leverage, cooks, figure_dir)
    tables = {
        "residual_spread_full.csv": spread,
        "qq_quantiles_full.csv": qq,
        "influence_top100_full.csv": influence,
        "cluster_review_full.csv": cluster_table,
        "calibration_2025_primary_full.csv": calibration,
        "coefficients_full.csv": effects,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / name, index=False)
    report = {
        "execution_status": "PASS",
        "scientific_review": "PENDING_HUMAN_REVIEW",
        "run_mode": "FULL",
        "rows_used": n,
        "parameter_count": p,
        "formula": FORMULA,
        "cluster_variable": "year_month",
        "cluster_count": 48,
        "cov_type": result.cov_type,
        "use_correction": bool(result.cov_kwds["use_correction"]),
        "inference_use_t": bool(result.use_t),
        "bq2_reproduction": "PASS",
        "smearing_factor": smearing,
        "r_squared": float(result.rsquared),
        "residual_mean": float(np.mean(result.resid)),
        "residual_sd": float(np.sqrt(result.mse_resid)),
        "design_rank": int(result.model.rank),
        "leverage_sum": float(leverage.sum()),
        "leverage_max": float(leverage.max()),
        "cooks_max": float(cooks.max()),
        "leverage_above_2p_over_n": int((leverage > 2 * p / n).sum()),
        "cooks_above_4_over_n": int((cooks > 4 / n).sum()),
        "influence_interpretation": "OLS geometry; heuristic flags only, no deletion or refitting. "
        "These scores do not measure influence on cluster-robust covariance.",
        "plotting": {
            "seed": SEED,
            "rows": min(20000, n),
            "selection": "default_rng uniform row positions from sorted monthly files; plots only",
        },
        "validation": validation,
        "figures": figures,
        "table_sha256": {name: sha256(output_dir / name) for name in tables},
        "figure_sha256": {name: sha256(figure_dir / name) for name in figures},
        "input_sha256": {path.name: sha256(path) for path in files},
        "frozen_evidence_sha256": {
            str(path): sha256(path)
            for path in [config_path, baseline_path, effects_path, decision_path]
        },
        "runtime": {
            "python": platform.python_version(),
            **{
                name: importlib.metadata.version(name)
                for name in ["numpy", "pandas", "pyarrow", "scipy", "statsmodels", "matplotlib"]
            },
        },
        "observational_boundary": "Conditional associations among positive-tip trips only.",
    }
    (output_dir / "diagnostics_full.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/group_b/diagnostics"))
    parser.add_argument(
        "--figure-dir", type=Path, default=Path("reports/group_b/figures/diagnostics")
    )
    args = parser.parse_args()
    print(json.dumps(run_diagnostics(args.sample_dir, args.output_dir, args.figure_dir), indent=2))


if __name__ == "__main__":
    main()
