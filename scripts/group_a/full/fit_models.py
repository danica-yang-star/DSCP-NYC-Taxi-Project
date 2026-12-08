"""Fit the baseline and full models to all prepared training records."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from model import fit_streaming


def coefficient_table(result):
    coefficient = result["params"]
    standard_error = np.sqrt(np.diag(result["covariance"]))
    margin = norm.ppf(0.975) * standard_error
    lower = coefficient - margin
    upper = coefficient + margin
    return pd.DataFrame({
        "coefficient": coefficient,
        "std_error": standard_error,
        "p_value": 2 * norm.sf(np.abs(coefficient / standard_error)),
        "coef_ci_lower": lower,
        "coef_ci_upper": upper,
        "odds_ratio": np.exp(coefficient),
        "or_ci_lower": np.exp(lower),
        "or_ci_upper": np.exp(upper),
    }, index=pd.Index(result["terms"], name="term"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--expected-months", type=int, default=48)
    parser.add_argument("--maxiter", type=int, default=30)
    args = parser.parse_args()
    if min(args.batch_size, args.expected_months, args.maxiter) < 1:
        parser.error("batch-size, expected-months, and maxiter must be positive")

    manifest_path = args.root / "prepared" / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("status") != "success":
        raise ValueError("Prepared data are incomplete")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    names = [entry["file"] for entry in manifest["files"]]
    if len(names) != args.expected_months or len(set(names)) != len(names):
        raise ValueError("Unexpected number of monthly files in manifest")
    if any(Path(name).name != name or not name.endswith(".parquet") for name in names):
        raise ValueError("Manifest must contain monthly Parquet filenames")
    paths = [args.root / "prepared" / name for name in names]
    train_rows = manifest["totals"]["train"]
    if train_rows <= 0:
        raise ValueError("Manifest has no training rows")
    output = args.root / "results"
    output.mkdir(parents=True, exist_ok=True)
    for name in ["models.npz", "fit_summary.json", "baseline_coefficients.csv", "full_coefficients.csv"]:
        if (output / name).exists():
            raise FileExistsError(f"Existing model output: {output / name}; use a new run root")

    fits = {}
    for name, full in [("baseline", False), ("full", True)]:
        print(f"MODEL: {name}; expected training rows: {train_rows}", flush=True)
        result = fit_streaming(
            paths, full=full, batch_size=args.batch_size,
            maxiter=args.maxiter, expected_nobs=train_rows,
        )
        if result["positive"] != manifest["totals"]["train_positive"]:
            raise ValueError("Training positive count does not match manifest")
        fits[name] = result
    if manifest_path.read_bytes() != manifest_bytes:
        raise RuntimeError("Manifest changed during fitting")

    saved_arrays = {"nobs": np.array(train_rows), "manifest_sha256": np.array(manifest_sha256)}
    summary = {"manifest_sha256": manifest_sha256, "models": {}}
    for name, result in fits.items():
        table = coefficient_table(result)
        if not np.isfinite(table.to_numpy()).all():
            raise RuntimeError(f"Nonfinite coefficient summary for {name}")
        table.to_csv(output / f"{name}_coefficients.csv")
        saved_arrays[name + "_params"] = result["params"]
        saved_arrays[name + "_cov"] = result["covariance"]
        saved_arrays[name + "_terms"] = np.array(result["terms"])
        summary["models"][name] = {
            key: value for key, value in result.items()
            if key not in ("params", "covariance", "terms")
        }
    temporary = output / "models.tmp.npz"
    np.savez(temporary, **saved_arrays)
    temporary.replace(output / "models.npz")
    (output / "fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved models and coefficient tables: {output}", flush=True)


if __name__ == "__main__":
    main()
