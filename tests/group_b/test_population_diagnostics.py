"""Check population diagnostics against independent in-memory calculations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence

import scripts.group_b.audit_population_diagnostics as acceptance
import src.group_b.population_diagnostics as diagnostics
from src.group_b.main_effects import parameter_effect_table
from src.group_b.population_pipeline import M1_NAMES, build_design


def test_influence_matches_independent_ols() -> None:
    rng = np.random.default_rng(31)
    design = sm.add_constant(rng.normal(size=(300, 4)))
    y = design @ np.arange(5) + rng.normal(size=300)
    fitted = sm.OLS(y, design).fit()
    expected = OLSInfluence(fitted)
    h, d = diagnostics.influence_values(
        design, fitted.resid, fitted.normalized_cov_params, fitted.mse_resid, 5
    )
    np.testing.assert_allclose(h, expected.hat_matrix_diag, atol=1e-12)
    np.testing.assert_allclose(d, expected.cooks_distance[0], atol=1e-12)
    top = np.empty((0, 3))
    for start in range(0, 300, 43):
        stop = min(start + 43, 300)
        top = diagnostics.retain_top(
            top, np.column_stack([np.arange(start, stop), h[start:stop], d[start:stop]]), limit=20
        )
    np.testing.assert_array_equal(top[:, 0], np.argsort(-d)[:20])


def test_binned_spread_and_calibration_match_pandas() -> None:
    rng = np.random.default_rng(37)
    x, residual = rng.normal(size=(2, 1000))
    spread = diagnostics.binned_summary(x, residual, 71)
    frame = pd.DataFrame({"x": x, "r": residual, "bin": pd.qcut(x, 20, labels=False)})
    expected = frame.groupby("bin").r.agg(["size", "mean", "std"])
    np.testing.assert_array_equal(spread.rows, expected["size"])
    np.testing.assert_allclose(spread.residual_log_mean, expected["mean"], atol=1e-12)
    np.testing.assert_allclose(spread.residual_log_sd, expected["std"], atol=1e-12)
    actual, predicted = np.exp(residual), np.exp(x)
    calibration = diagnostics.calibration_summary(actual, predicted, 73)
    expected_bins = pd.qcut(predicted, 10, labels=False)
    for index, row in calibration.iterrows():
        assert row.rows == (expected_bins == index).sum()
        assert np.isclose(row.actual_mean_tip, actual[expected_bins == index].mean())
        assert np.isclose(row.predicted_mean_tip, predicted[expected_bins == index].mean())


def test_population_run_reconciles_and_rejects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(20261130)
    months = [y * 100 + m for y in range(2022, 2026) for m in range(1, 13)]
    month_column = np.repeat(months, 80)
    n = len(month_column)
    frame = pd.DataFrame(
        {
            "year": month_column // 100,
            "month": month_column % 100,
            "pickup_hour": rng.integers(0, 24, n),
            "pickup_weekday": rng.choice(
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], n
            ),
            "pickup_borough_model": rng.choice(
                ["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island", "Other/Unknown"], n
            ),
            "platform": rng.choice(["Uber", "Lyft"], n),
            "base_passenger_fare": rng.uniform(5, 100, n),
            "trip_miles": rng.uniform(0.1, 40, n),
            "tips": np.ones(n),
            "valid_for_primary_model": True,
            "sample_weight": 1.0,
        }
    )
    matrix, _, _ = build_design(frame)
    x = matrix[:, : len(M1_NAMES)]
    truth = np.zeros(len(M1_NAMES))
    truth[0] = 0.5
    truth[M1_NAMES.index("log_fare")] = 0.3
    truth[M1_NAMES.index("log1p_miles")] = 0.1
    y = x @ truth + rng.normal(scale=0.35, size=n)
    frame["tips"] = np.exp(y)
    expected = sm.OLS(pd.Series(y), pd.DataFrame(x, columns=M1_NAMES)).fit(
        cov_type="cluster", cov_kwds={"groups": month_column, "use_correction": True}
    )
    inputs = tmp_path / "clean"
    inputs.mkdir()
    records = []
    for month in months:
        subset = frame.loc[(frame.year * 100 + frame.month) == month]
        path = inputs / f"model_full_{month // 100}-{month % 100:02d}.parquet"
        subset.to_parquet(path, index=False)
        records.append(
            {"file": path.name, "bytes": path.stat().st_size, "metadata_rows": len(subset)}
        )
    population = tmp_path / "population"
    (population / "bq2").mkdir(parents=True)
    parameter_effect_table(expected).to_csv(
        population / "bq2/effect_table_population.csv", index=False
    )
    accepted = {
        "run_mode": "POPULATION",
        "rows_used": n,
        "smearing_factor": float(np.exp(expected.resid).mean()),
        "models": {
            "M1_primary_main_effects": {
                "residual_standard_deviation_log_scale": float(np.sqrt(expected.mse_resid))
            }
        },
    }
    (population / "bq2/main_effects_population.json").write_text(json.dumps(accepted))
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {"status": "PASS", "counts": {"group_b_primary_rows": n}, "monthly_files": records}
        )
    )
    for module in [diagnostics, acceptance]:
        monkeypatch.setattr(module, "EXPECTED_ROWS", n)
        monkeypatch.setattr(module, "EXPECTED_DEVELOPMENT", int((frame.year <= 2024).sum()))
        monkeypatch.setattr(module, "EXPECTED_VALIDATION", int((frame.year == 2025).sum()))
    output, figures = tmp_path / "out", tmp_path / "figures"
    result = diagnostics.run_diagnostics(
        inputs, tmp_path / "work", output, figures, population, audit, batch_size=37
    )
    assert acceptance.audit(output, figures, population) == []
    dev_mask = frame.year <= 2024
    dev_fit = sm.OLS(y[dev_mask], x[dev_mask]).fit()
    dev_smearing = np.exp(dev_fit.resid).mean()
    predicted = np.exp(x[~dev_mask] @ dev_fit.params) * dev_smearing
    actual = frame.loc[~dev_mask, "tips"].to_numpy()
    assert np.isclose(result["development_smearing_factor"], dev_smearing, rtol=1e-9)
    assert np.isclose(
        result["validation_metrics_2025"]["rmse"],
        np.sqrt(np.mean((actual - predicted) ** 2)),
        rtol=1e-9,
    )
    qq = pd.read_csv(output / "qq_quantiles_population.csv")
    np.testing.assert_allclose(
        qq.standardized_residual_quantile,
        np.quantile(expected.resid, qq.probability) / np.sqrt(expected.mse_resid),
        atol=1e-8,
    )
    path = output / "influence_top100_population.csv"
    path.write_text(path.read_text() + "\n")
    assert any(
        "changed artifact" in error for error in acceptance.audit(output, figures, population)
    )


def test_reader_rejects_sample_weights(tmp_path: Path) -> None:
    path = tmp_path / "model_full_2022-01.parquet"
    frame = pd.DataFrame({name: [1] for name in diagnostics.SOURCE_COLUMNS})
    frame["year"], frame["month"] = 2022, 1
    frame["valid_for_primary_model"] = True
    frame["sample_weight"] = 200
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="unit weights"):
        list(diagnostics.iter_population([path], 100))
