"""Verify that merged team components refer to the same population and model."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.group_b.population_pipeline import M1_FROM_M2, M1_NAMES, build_design

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "viz_predictions", ROOT / "scripts/viz/predict_fare_bands.py"
)
viz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viz)


def test_committed_populations_reconcile_across_groups():
    split = json.loads((ROOT / "reports/group_a/full/split_manifest.json").read_text())
    population = json.loads(
        (ROOT / "reports/group_b/full_population/population_run_summary.json").read_text()
    )
    zones = pd.read_csv(ROOT / "reports/viz/tables/zone_stats_full.csv")
    totals = split["totals"]
    assert totals["train"] + totals["test"] == totals["rows"] == int(zones["n_trips"].sum())
    assert population["group_b_rows"] == int(zones["n_tipped"].sum()) == totals["positive"]


def test_viz_predictor_matches_group_b_population_design():
    rng = np.random.default_rng(405)
    n = 336
    frame = pd.DataFrame(
        {
            "year": rng.integers(2022, 2026, n),
            "month": rng.integers(1, 13, n),
            "pickup_hour": rng.integers(0, 24, n),
            "pickup_weekday": rng.choice(viz.WEEKDAYS, n),
            "pickup_borough_model": rng.choice([*viz.BOROUGHS, "Other/Unknown"], n),
            "platform": rng.choice(["Uber", "Lyft"], n),
            "base_passenger_fare": rng.uniform(0.1, 200, n),
            "trip_miles": rng.uniform(0.1, 50, n),
        }
    )
    coef = viz.load_coefficients(
        ROOT / "reports/group_b/full_population/bq2/effect_table_population.csv"
    )
    design, _, _ = build_design(frame)
    expected = design[:, M1_FROM_M2] @ np.array([coef[term] for term in M1_NAMES])
    np.testing.assert_allclose(viz.linear_predictor(frame, coef), expected, atol=1e-12)
