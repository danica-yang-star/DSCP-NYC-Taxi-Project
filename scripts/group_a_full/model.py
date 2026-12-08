"""Ordinary logistic regression using bounded-size Parquet batches."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit


MODEL_COLUMNS = [
    "tip_positive", "base_passenger_fare", "trip_miles", "platform",
    "pickup_borough_model", "pickup_hour", "pickup_weekday", "year", "month",
]

# Match the category order and reference groups in the original Patsy formulas.
CATEGORIES = [
    ("platform", ["Lyft", "Uber"], "Uber"),
    ("year", [2022, 2023, 2024, 2025], 2022),
    ("month", list(range(1, 13)), 1),
    ("pickup_borough_model", [
        "Bronx", "Brooklyn", "Manhattan", "Other/Unknown", "Queens",
        "Staten Island",
    ], "Manhattan"),
    ("pickup_hour", list(range(24)), 12),
    ("pickup_weekday", [
        "Friday", "Monday", "Saturday", "Sunday", "Thursday", "Tuesday",
        "Wednesday",
    ], "Monday"),
]


def term_names(full=False):
    names = ["Intercept"]
    for column, levels, reference in CATEGORIES[:6 if full else 3]:
        for level in levels:
            if level != reference:
                names.append(
                    f"C({column}, Treatment(reference={reference!r}))[T.{level}]"
                )
    return names + ["fare_10", "miles_5"]


def build_matrix(frame, full=False):
    """Encode a batch with fixed columns, including absent category levels."""
    matrix = np.ones((len(frame), len(term_names(full))), dtype=np.float64)
    index = 1
    for column, levels, reference in CATEGORIES[:6 if full else 3]:
        values = frame[column]
        if not values.isin(levels).all():
            raise ValueError(f"Missing or unknown category in {column}")
        for level in levels:
            if level != reference:
                matrix[:, index] = (values == level).to_numpy()
                index += 1
    for column, divisor in [("base_passenger_fare", 10), ("trip_miles", 5)]:
        values = frame[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Expected finite positive values in {column}")
        matrix[:, index] = values / divisor
        index += 1
    return matrix


def iter_training_batches(paths, batch_size):
    for path in paths:
        parquet = pq.ParquetFile(Path(path))
        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=MODEL_COLUMNS + ["is_test"],
            use_threads=False,
        ):
            frame = batch.to_pandas()
            if frame["is_test"].dtype != bool or frame["is_test"].isna().any():
                raise ValueError(f"is_test must be nonmissing boolean: {path}")
            frame = frame.loc[~frame["is_test"]]
            if len(frame):
                yield frame


def _statistics(paths, params, full, batch_size):
    score = np.zeros(len(params))
    information = np.zeros((len(params), len(params)))
    loglik = 0.0
    nobs = 0
    positive = 0
    for frame in iter_training_batches(paths, batch_size):
        if not frame["tip_positive"].isin([0, 1]).all():
            raise ValueError("tip_positive must contain only 0 and 1")
        y = frame["tip_positive"].to_numpy(dtype=np.float64)
        x = build_matrix(frame, full=full)
        eta = x @ params
        if not np.isfinite(eta).all():
            raise FloatingPointError("Nonfinite linear predictor")
        probability = expit(eta)
        weight = probability * (1 - probability)
        loglik -= np.logaddexp(0, np.where(y == 1, -eta, eta)).sum()
        score += x.T @ (y - probability)
        information += x.T @ (weight[:, None] * x)
        nobs += len(y)
        positive += int(y.sum())
    if nobs == 0 or positive in (0, nobs):
        raise ValueError("Training data must contain both response classes")
    if not (
        np.isfinite(loglik)
        and np.isfinite(score).all()
        and np.isfinite(information).all()
    ):
        raise FloatingPointError("Nonfinite likelihood, score, or information")
    return loglik, score, information, nobs, positive


def fit_streaming(
    paths, full=False, batch_size=100_000, maxiter=30, tol=1e-8,
    expected_nobs=None, verbose=True,
):
    """Maximize one joint, unpenalized likelihood across all training files."""
    if batch_size < 1 or maxiter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("batch_size, maxiter, and tol must be positive")
    paths = list(paths)
    params = np.zeros(len(term_names(full)))
    stats = _statistics(paths, params, full, batch_size)
    nobs, positive = stats[3:]
    if expected_nobs is not None and nobs != expected_nobs:
        raise ValueError(f"Training rows {nobs} != manifest {expected_nobs}")

    for iteration in range(maxiter + 1):
        loglik, score, information = stats[:3]
        try:
            np.linalg.cholesky(information)
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError as error:
            raise RuntimeError(
                "Singular information matrix: check absent categories, "
                "collinearity, or separation"
            ) from error
        step_size = float(np.max(np.abs(step)))
        score_size = float(np.max(np.abs(score)) / nobs)
        if not np.isfinite(step_size):
            raise FloatingPointError("Nonfinite Newton step")
        if verbose:
            print(
                f"iteration={iteration} loglik={loglik:.9f} "
                f"max_step={step_size:.3g} score_per_row={score_size:.3g}",
                flush=True,
            )
        if (
            step_size <= tol * (1 + np.max(np.abs(params)))
            and score_size <= tol
        ):
            covariance = np.linalg.inv(information)
            if not np.isfinite(covariance).all() or (np.diag(covariance) <= 0).any():
                raise RuntimeError("Invalid coefficient covariance matrix")
            return {
                "params": params,
                "covariance": covariance,
                "terms": term_names(full),
                "nobs": nobs,
                "positive": positive,
                "loglik": float(loglik),
                "iterations": iteration,
                "converged": True,
                "max_step": step_size,
                "score_per_row": score_size,
            }
        if iteration == maxiter:
            break

        # Accepted statistics are reused at the next iteration. Usually this
        # requires one new scan per Newton update, rather than two scans.
        rounding = 32 * np.finfo(float).eps * max(1.0, abs(loglik))
        for backtrack in range(21):
            candidate = params + (0.5 ** backtrack) * step
            candidate_stats = _statistics(paths, candidate, full, batch_size)
            if candidate_stats[3:] != (nobs, positive):
                raise RuntimeError("Training data changed during fitting")
            if candidate_stats[0] >= loglik - rounding:
                params, stats = candidate, candidate_stats
                break
        else:
            raise RuntimeError("Newton line search failed to improve likelihood")

    raise RuntimeError(f"Logistic regression did not converge within {maxiter} updates")
