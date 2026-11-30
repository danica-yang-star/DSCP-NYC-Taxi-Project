"""Unit tests for streamed full-population Group B calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd

import src.group_b.population_pipeline as pipeline
from src.group_b.population_pipeline import (
    DISTANCE_ONLY_NAMES,
    M0_NAMES,
    M1_NAMES,
    M2_NAMES,
    SufficientStatistics,
    build_design,
    fit_ols,
    gamma_irls,
)


def synthetic_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "year": [2022, 2023, 2024, 2025, 2025, 2022],
            "month": [1, 2, 3, 4, 5, 6],
            "pickup_hour": [0, 1, 12, 23, 8, 17],
            "pickup_weekday": [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Sunday",
            ],
            "pickup_borough_model": [
                "Manhattan",
                "Bronx",
                "Brooklyn",
                "Queens",
                "Staten Island",
                "Other/Unknown",
            ],
            "platform": ["Uber", "Lyft", "Uber", "Lyft", "Uber", "Lyft"],
            "base_passenger_fare": [10.0, 12.0, 20.0, 30.0, 18.0, 15.0],
            "trip_miles": [1.0, 2.0, 5.0, 10.0, 3.0, 4.0],
            "tips": [2.0, 3.0, 4.0, 8.0, 5.0, 3.5],
            "valid_for_primary_model": [True] * 6,
        }
    )


def test_frozen_design_dimensions_and_reference_levels() -> None:
    frame = synthetic_frame()
    design, _fare, _miles = build_design(frame)
    assert len(M0_NAMES) == 44
    assert len(M1_NAMES) == 49
    assert len(M2_NAMES) == 54
    assert design.shape == (6, 54)
    assert np.all(design[:, 0] == 1.0)

    reference_row = design[0]
    categorical_columns = [
        index
        for index, name in enumerate(M2_NAMES)
        if name.startswith("C(") or name.startswith("lyft_x_")
    ]
    assert reference_row[categorical_columns].sum() == 0.0
    assert design[1, M2_NAMES.index('C(platform, Treatment(reference="Uber"))[T.Lyft]')]
    assert design[1, M2_NAMES.index("lyft_x_bronx")]
    assert design[5, M2_NAMES.index("lyft_x_year")] == 0.0


def test_sufficient_statistics_reproduce_ordinary_least_squares() -> None:
    rng = np.random.default_rng(20261130)
    design = np.column_stack([np.ones(500), rng.normal(size=(500, 4))])
    truth = np.asarray([0.5, 0.2, -0.3, 0.1, 0.7])
    outcome = design @ truth + rng.normal(scale=0.25, size=500)
    names = tuple(f"x{index}" for index in range(design.shape[1]))
    sufficient = SufficientStatistics.empty(names)
    sufficient.update(design[:211], outcome[:211])
    sufficient.update(design[211:], outcome[211:])
    fit = fit_ols("synthetic", sufficient)
    expected, *_ = np.linalg.lstsq(design, outcome, rcond=None)
    np.testing.assert_allclose(fit.beta, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        fit.sse,
        np.square(outcome - design @ expected).sum(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_log_tip_rate_statistics_are_algebraically_exact() -> None:
    frame = synthetic_frame()
    design, fare, _miles = build_design(frame)
    outcome = np.log(frame["tips"].to_numpy())
    sufficient = SufficientStatistics.empty(M2_NAMES)
    sufficient.update(design, outcome)
    derived = sufficient.subset(M1_NAMES).tip_rate_response()

    selected = np.asarray([M2_NAMES.index(name) for name in DISTANCE_ONLY_NAMES])
    direct_design = design[:, selected]
    direct_outcome = outcome - np.log(fare)
    np.testing.assert_allclose(derived.xtx, direct_design.T @ direct_design)
    np.testing.assert_allclose(derived.xty, direct_design.T @ direct_outcome)
    np.testing.assert_allclose(derived.yty, direct_outcome @ direct_outcome)
    np.testing.assert_allclose(derived.sum_y, direct_outcome.sum())


def test_cluster_covariance_is_finite_and_symmetric() -> None:
    rng = np.random.default_rng(123)
    design = np.column_stack([np.ones(240), rng.normal(size=(240, 2))])
    outcome = design @ np.asarray([1.0, 0.5, -0.25]) + rng.normal(size=240)
    sufficient = SufficientStatistics.empty(("Intercept", "x1", "x2"))
    sufficient.update(design, outcome)
    fit = fit_ols("clustered", sufficient)
    residual = outcome - design @ fit.beta
    for cluster in range(12):
        mask = np.arange(240) % 12 == cluster
        fit.add_cluster_score(cluster, design[mask].T @ residual[mask])
    fit.finalize_cluster_covariance()
    assert fit.covariance is not None
    assert np.isfinite(fit.covariance).all()
    np.testing.assert_allclose(fit.covariance, fit.covariance.T, atol=1e-12)


def test_streamed_gamma_irls_converges_to_score_equations() -> None:
    rng = np.random.default_rng(456)
    rows = 4000
    frame = pd.DataFrame(
        {
            "year": rng.integers(2022, 2026, rows),
            "month": rng.integers(1, 13, rows),
            "pickup_hour": rng.integers(0, 24, rows),
            "pickup_weekday": rng.choice(WEEKDAYS_FOR_TEST, rows),
            "pickup_borough_model": rng.choice(BOROUGHS_FOR_TEST, rows),
            "platform": rng.choice(["Uber", "Lyft"], rows),
            "base_passenger_fare": rng.lognormal(3.0, 0.4, rows),
            "trip_miles": rng.lognormal(1.2, 0.6, rows),
            "valid_for_primary_model": np.ones(rows, dtype=bool),
        }
    )
    design, _fare, _miles = build_design(frame)
    truth = np.zeros(len(M2_NAMES))
    truth[0] = 1.1
    truth[M2_NAMES.index("log_fare")] = 0.35
    truth[M2_NAMES.index("log1p_miles")] = 0.12
    truth[M2_NAMES.index('C(platform, Treatment(reference="Uber"))[T.Lyft]')] = 0.08
    mean = np.exp(design @ truth)
    frame["tips"] = rng.gamma(shape=5.0, scale=mean / 5.0)

    log_tips = np.log(frame["tips"].to_numpy())
    development_mask = frame["year"].to_numpy() <= 2024
    development_stats = SufficientStatistics.empty(M2_NAMES)
    development_stats.update(design[development_mask], log_tips[development_mask])
    all_stats = SufficientStatistics.empty(M1_NAMES)
    all_stats.update(design[:, : len(M1_NAMES)], log_tips)
    models = {
        "candidate_ols": fit_ols("candidate_ols", development_stats),
        "m1": fit_ols("m1", all_stats),
    }

    original = pipeline.iter_cache

    def fake_iter_cache(_cache_dir, _batch_size):
        for year in range(2022, 2026):
            subset = frame.loc[frame["year"] == year].reset_index(drop=True)
            yield year, 1, subset

    pipeline.iter_cache = fake_iter_cache
    try:
        candidate, sensitivity, iterations = gamma_irls(
            cache_dir=None,
            models=models,
            batch_size=1000,
            tolerance=1e-8,
            maximum_iterations=50,
        )
    finally:
        pipeline.iter_cache = original

    assert 1 <= iterations < 50
    assert np.isfinite(candidate.beta).all()
    assert np.isfinite(sensitivity.beta).all()
    development_design = design[development_mask]
    development_tips = frame.loc[development_mask, "tips"].to_numpy()
    fitted = np.exp(development_design @ candidate.beta)
    score = development_design.T @ (development_tips / fitted - 1.0)
    assert np.max(np.abs(score)) < 1e-4


WEEKDAYS_FOR_TEST = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
BOROUGHS_FOR_TEST = (
    "Manhattan",
    "Bronx",
    "Brooklyn",
    "Queens",
    "Staten Island",
)
