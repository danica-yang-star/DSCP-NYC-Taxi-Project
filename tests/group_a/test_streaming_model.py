"""Check relocated Group A fitting against an independent small-data solver."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "group_a_model", ROOT / "scripts/group_a/full/model.py"
)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


@pytest.mark.parametrize("full", [False, True])
def test_streamed_fit_matches_statsmodels_and_excludes_test_rows(tmp_path, full):
    rng = np.random.default_rng(405)
    n = 2400
    frame = pd.DataFrame({column: rng.choice(levels, n) for column, levels, _ in model.CATEGORIES})
    frame["base_passenger_fare"] = rng.uniform(5, 70, n)
    frame["trip_miles"] = rng.uniform(0.1, 20, n)
    design = model.build_matrix(frame, full=full)
    beta = rng.normal(0, 0.12, design.shape[1])
    beta[0] = -1
    frame["tip_positive"] = rng.binomial(1, expit(design @ beta)).astype(bool)
    frame["is_test"] = np.arange(n) % 5 == 0
    path = tmp_path / "prepared.parquet"
    frame.to_parquet(path, index=False)
    train = ~frame["is_test"]
    expected = sm.Logit(frame.loc[train, "tip_positive"].astype(int), design[train]).fit(disp=False)
    actual = model.fit_streaming(
        [path], full=full, batch_size=137, expected_nobs=int(train.sum()), verbose=False
    )
    np.testing.assert_allclose(actual["params"], expected.params, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(actual["covariance"], expected.cov_params(), atol=1e-8, rtol=1e-6)
