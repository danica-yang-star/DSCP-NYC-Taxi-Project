"""Compare streamed MLE with statsmodels on a small validation data set only."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/group_a/full"))
from model import build_matrix, term_names
from scipy.special import expit


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, required=True)
args = parser.parse_args()
manifest = json.loads((args.root / "prepared/manifest.json").read_text())
if manifest["totals"]["rows"] > 5_000_000:
    raise ValueError("Validation only: do not load the full 927-million-row data here")
parts = []
for entry in manifest["files"]:
    frame = pd.read_parquet(args.root / "prepared" / entry["file"])
    parts.append(frame.loc[~frame["is_test"]].drop(columns=["source_file", "source_row", "is_test"]))
data = pd.concat(parts, ignore_index=True)
del parts, frame
data["tip_positive"] = data["tip_positive"].astype(int)
data["fare_10"] = data["base_passenger_fare"] / 10
data["miles_5"] = data["trip_miles"] / 5
baseline = (
    "tip_positive ~ fare_10 + miles_5"
    " + C(platform, Treatment(reference='Uber'))"
    " + C(year, Treatment(reference=2022))"
    " + C(month, Treatment(reference=1))"
)
full = baseline + (
    " + C(pickup_borough_model, Treatment(reference='Manhattan'))"
    " + C(pickup_hour, Treatment(reference=12))"
    " + C(pickup_weekday, Treatment(reference='Monday'))"
)
saved = np.load(args.root / "results/models.npz", allow_pickle=False)
report = {"validation_training_rows": len(data), "models": {}}
for name, formula in [("baseline", baseline), ("full", full)]:
    reference = smf.logit(formula, data=data, missing="raise").fit(maxiter=100, disp=False)
    if not reference.mle_retvals["converged"]:
        raise RuntimeError("Reference did not converge")
    assert reference.params.index.tolist() == term_names(name == "full")
    coef = saved[name + "_params"]
    cov = saved[name + "_cov"]
    np.testing.assert_allclose(coef, reference.params, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(cov, reference.cov_params(), atol=1e-9, rtol=1e-6)
    subset = data.iloc[:10000]
    probability = expit(build_matrix(subset, name == "full") @ coef)
    np.testing.assert_allclose(probability, reference.predict(subset), atol=1e-8, rtol=1e-7)
    report["models"][name] = {
        "max_coefficient_difference": float(np.max(np.abs(coef - reference.params))),
        "max_standard_error_difference": float(np.max(np.abs(np.sqrt(np.diag(cov)) - reference.bse))),
        "max_probability_difference": float(np.max(np.abs(probability - reference.predict(subset)))),
        "status": "PASS"
    }
    print(name, report["models"][name], flush=True)
    del reference
(args.root / "results/statsmodels_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
