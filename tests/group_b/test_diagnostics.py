import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence

from src.group_b import diagnostics


def test_chunked_influence_matches_statsmodels() -> None:
    rng = np.random.default_rng(6)
    design = sm.add_constant(rng.normal(size=(300, 4)))
    response = design @ np.arange(5) + rng.normal(size=300)
    result = sm.OLS(response, design).fit()
    expected = OLSInfluence(result)
    leverage, cooks = diagnostics.influence_arrays(result, chunk_size=17)
    np.testing.assert_allclose(leverage, expected.hat_matrix_diag, atol=1e-12)
    np.testing.assert_allclose(cooks, expected.cooks_distance[0], atol=1e-12)
    assert np.isclose(leverage.sum(), 5)
    clustered = sm.OLS(response, design).fit(
        cov_type="cluster", cov_kwds={"groups": np.repeat(np.arange(30), 10)}
    )
    clustered_leverage, clustered_cooks = diagnostics.influence_arrays(clustered)
    np.testing.assert_allclose(clustered_leverage, leverage)
    np.testing.assert_allclose(clustered_cooks, cooks)


def test_independent_manifest_check_rejects_tampering(tmp_path) -> None:
    import hashlib

    from scripts.group_b.audit_diagnostics_acceptance import check_hashes

    artifact = tmp_path / "table.csv"
    artifact.write_text("rows,mean\n100,5.0\n")
    manifest = {artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest()}
    assert check_hashes(tmp_path, manifest) == []
    artifact.write_text("rows,mean\n100,7.0\n")
    assert check_hashes(tmp_path, manifest)
    artifact.unlink()
    assert check_hashes(tmp_path, manifest)


def test_residual_tables_keep_every_row_and_tail_quantiles() -> None:
    rng = np.random.default_rng(42)
    x = sm.add_constant(rng.normal(size=400))
    result = sm.OLS(x @ [1, 2] + rng.normal(size=400), x).fit()
    spread, qq = diagnostics.residual_tables(result)
    assert spread.rows.sum() == 400
    assert len(spread) == 20
    assert qq.probability.min() == 0.0001
    assert qq.probability.max() == 0.9999
    assert (qq.standardized_residual_quantile.diff().dropna() >= 0).all()


def test_validation_fit_and_smearing_exclude_2025(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    class FakeResult:
        resid = np.log([1.0, 3.0])

        def predict(self, frame: pd.DataFrame) -> np.ndarray:
            assert set(frame.year) == {2025}
            return np.log(np.arange(1, len(frame) + 1))

    def fake_fit(frame: pd.DataFrame) -> FakeResult:
        seen.extend(frame.year)
        return FakeResult()

    monkeypatch.setattr(diagnostics, "fit_primary", fake_fit)
    frame = pd.DataFrame(
        {
            "year": [2022, 2023, 2024] + [2025] * 20,
            "year_month": [202201, 202301, 202401] + [202501] * 20,
            "tips": [1.0, 2.0, 3.0] + [999.0] * 20,
        }
    )
    report, calibration = diagnostics.validation_diagnostics(frame)
    assert seen == [2022, 2023, 2024]
    assert np.isclose(report["smearing_factor_development_only"], 2)
    assert calibration.rows.sum() == 20
    assert np.isclose(report["metrics_2025"]["predicted_mean"], 21)


def test_primary_inference_preserves_frozen_month_clusters() -> None:
    from src.group_b.model_candidates import BOROUGHS, WEEKDAYS, prepare_frame

    rng = np.random.default_rng(9)
    n = 3000
    frame = prepare_frame(
        pd.DataFrame(
            {
                "year": rng.integers(2022, 2026, n),
                "month": rng.integers(1, 13, n),
                "pickup_hour": rng.integers(0, 24, n),
                "pickup_weekday": rng.choice(WEEKDAYS, n),
                "pickup_borough_model": rng.choice(BOROUGHS, n),
                "platform": rng.choice(["Uber", "Lyft"], n),
                "base_passenger_fare": rng.uniform(5, 100, n),
                "trip_miles": rng.uniform(0, 40, n),
                "tips": np.exp(rng.normal(1.5, 0.4, n)),
            }
        )
    )
    frame["year_month"] = frame.year * 100 + frame.month
    result = diagnostics.fit_primary(frame)
    assert result.nobs == n
    assert len(result.params) == 49
    assert result.cov_type == "cluster"
    assert result.cov_kwds["use_correction"] is True
    assert result.use_t is False
    assert len(np.unique(result.cov_kwds["groups"])) == 48
