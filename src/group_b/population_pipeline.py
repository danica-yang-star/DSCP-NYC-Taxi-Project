"""Run the frozen Group B analyses on the audited full cleaned population.

The sample implementation intentionally uses pandas and statsmodels directly.
This module preserves the frozen estimands while replacing the in-memory fit
with streamed sufficient statistics, clustered score aggregation, and streamed
Gamma IRLS. No fitted value or scientific result is embedded in this code.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.group_b.interactions import create_figures as create_bq3_figures
from src.group_b.main_effects import create_figures as create_bq2_figures
from src.group_b.main_effects import main_effect_formula
from src.group_b.model_candidates import create_calibration_figure, model_formula
from src.group_b.sensitivity import create_figures as create_bq4_figures
from src.group_b.sensitivity import sensitivity_formulas

plt.switch_backend("Agg")


SOURCE_COLUMNS = (
    "year",
    "month",
    "pickup_hour",
    "pickup_weekday",
    "pickup_borough_model",
    "platform",
    "base_passenger_fare",
    "trip_miles",
    "tips",
    "valid_for_primary_model",
)

WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
BOROUGHS = ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")
PLATFORM_TERM = 'C(platform, Treatment(reference="Uber"))[T.Lyft]'
BOROUGH_PREFIX = 'C(borough_for_model, Treatment(reference="Manhattan"))[T.'


def _hour_name(hour: int) -> str:
    return f"C(pickup_hour, Treatment(reference=0))[T.{hour}]"


def _weekday_name(day: str) -> str:
    return f'C(pickup_weekday, Treatment(reference="Monday"))[T.{day}]'


def _month_name(month: int) -> str:
    return f"C(month, Treatment(reference=1))[T.{month}]"


def _borough_name(borough: str) -> str:
    return f"{BOROUGH_PREFIX}{borough}]"


M1_NAMES = (
    "Intercept",
    *(_hour_name(hour) for hour in range(1, 24)),
    *(_weekday_name(day) for day in WEEKDAYS[1:]),
    *(_month_name(month) for month in range(2, 13)),
    *(_borough_name(borough) for borough in BOROUGHS[1:]),
    PLATFORM_TERM,
    "log_fare",
    "log1p_miles",
    "year_centered",
)
INTERACTION_NAMES = (
    "lyft_x_bronx",
    "lyft_x_brooklyn",
    "lyft_x_queens",
    "lyft_x_staten_island",
    "lyft_x_year",
)
M2_NAMES = (*M1_NAMES, *INTERACTION_NAMES)
M0_NAMES = tuple(
    name for name in M1_NAMES if not name.startswith(BOROUGH_PREFIX) and name != PLATFORM_TERM
)
FARE_ONLY_NAMES = tuple(name for name in M1_NAMES if name != "log1p_miles")
DISTANCE_ONLY_NAMES = tuple(name for name in M1_NAMES if name != "log_fare")


def _indices(source: tuple[str, ...], selected: tuple[str, ...]) -> np.ndarray:
    return np.asarray([source.index(name) for name in selected], dtype=int)


M1_FROM_M2 = _indices(M2_NAMES, M1_NAMES)
M0_FROM_M2 = _indices(M2_NAMES, M0_NAMES)
FARE_ONLY_FROM_M2 = _indices(M2_NAMES, FARE_ONLY_NAMES)
DISTANCE_ONLY_FROM_M2 = _indices(M2_NAMES, DISTANCE_ONLY_NAMES)


@dataclasses.dataclass
class SufficientStatistics:
    """Additive normal-equation statistics for one response and design."""

    names: tuple[str, ...]
    n: int
    xtx: np.ndarray
    xty: np.ndarray
    yty: float
    sum_y: float

    @classmethod
    def empty(cls, names: tuple[str, ...]) -> SufficientStatistics:
        size = len(names)
        return cls(
            names=names,
            n=0,
            xtx=np.zeros((size, size), dtype=np.float64),
            xty=np.zeros(size, dtype=np.float64),
            yty=0.0,
            sum_y=0.0,
        )

    def update(self, design: np.ndarray, outcome: np.ndarray) -> None:
        if len(outcome) == 0:
            return
        self.n += len(outcome)
        self.xtx += design.T @ design
        self.xty += design.T @ outcome
        self.yty += float(outcome @ outcome)
        self.sum_y += float(outcome.sum())

    def __add__(self, other: SufficientStatistics) -> SufficientStatistics:
        if self.names != other.names:
            raise ValueError("Cannot add statistics with different designs")
        return SufficientStatistics(
            names=self.names,
            n=self.n + other.n,
            xtx=self.xtx + other.xtx,
            xty=self.xty + other.xty,
            yty=self.yty + other.yty,
            sum_y=self.sum_y + other.sum_y,
        )

    def __sub__(self, other: SufficientStatistics) -> SufficientStatistics:
        if self.names != other.names:
            raise ValueError("Cannot subtract statistics with different designs")
        return SufficientStatistics(
            names=self.names,
            n=self.n - other.n,
            xtx=self.xtx - other.xtx,
            xty=self.xty - other.xty,
            yty=self.yty - other.yty,
            sum_y=self.sum_y - other.sum_y,
        )

    def subset(self, selected: tuple[str, ...]) -> SufficientStatistics:
        index = _indices(self.names, selected)
        return SufficientStatistics(
            names=selected,
            n=self.n,
            xtx=self.xtx[np.ix_(index, index)],
            xty=self.xty[index],
            yty=self.yty,
            sum_y=self.sum_y,
        )

    def tip_rate_response(self) -> SufficientStatistics:
        """Derive log(tips/fare) statistics without another data pass."""
        if "log_fare" not in self.names:
            raise ValueError("log_fare is required to derive log tip rate")
        selected = DISTANCE_ONLY_NAMES
        index = _indices(self.names, selected)
        fare_index = self.names.index("log_fare")
        return SufficientStatistics(
            names=selected,
            n=self.n,
            xtx=self.xtx[np.ix_(index, index)],
            xty=self.xty[index] - self.xtx[index, fare_index],
            yty=(
                self.yty
                + float(self.xtx[fare_index, fare_index])
                - 2.0 * float(self.xty[fare_index])
            ),
            sum_y=self.sum_y - float(self.xtx[0, fare_index]),
        )


@dataclasses.dataclass
class LinearFit:
    """One streamed fit plus optional month-clustered covariance."""

    name: str
    statistics: SufficientStatistics
    beta: np.ndarray
    sse: float
    covariance: np.ndarray | None = None
    cluster_scores: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    smearing_sum: float = 0.0
    smearing_rows: int = 0

    @property
    def names(self) -> tuple[str, ...]:
        return self.statistics.names

    @property
    def n(self) -> int:
        return self.statistics.n

    def index(self, term: str) -> int:
        return self.names.index(term)

    def coefficient(self, term: str) -> float:
        return float(self.beta[self.index(term)])

    def interval(self, term: str) -> tuple[float, float, float]:
        if self.covariance is None:
            raise ValueError(f"Clustered covariance is unavailable for {self.name}")
        index = self.index(term)
        estimate = float(self.beta[index])
        standard_error = float(math.sqrt(max(self.covariance[index, index], 0.0)))
        critical = float(stats.norm.ppf(0.975))
        return (
            estimate,
            estimate - critical * standard_error,
            estimate + critical * standard_error,
        )

    def add_cluster_score(self, cluster: int, score: np.ndarray) -> None:
        if cluster not in self.cluster_scores:
            self.cluster_scores[cluster] = np.zeros(len(self.names), dtype=float)
        self.cluster_scores[cluster] += score

    def finalize_cluster_covariance(self) -> None:
        cluster_count = len(self.cluster_scores)
        parameter_count = len(self.names)
        if cluster_count < 2 or self.n <= parameter_count:
            raise ValueError(f"Insufficient clusters or rows for {self.name}")
        meat = np.zeros((parameter_count, parameter_count), dtype=float)
        for score in self.cluster_scores.values():
            meat += np.outer(score, score)
        bread = np.linalg.pinv(self.statistics.xtx, hermitian=True)
        correction = (cluster_count / (cluster_count - 1.0)) * (
            (self.n - 1.0) / (self.n - parameter_count)
        )
        self.covariance = correction * (bread @ meat @ bread)

    def smearing_factor(self) -> float:
        if self.smearing_rows == 0:
            raise ValueError(f"Smearing factor was not accumulated for {self.name}")
        return self.smearing_sum / self.smearing_rows


def fit_ols(name: str, sufficient: SufficientStatistics) -> LinearFit:
    beta = np.linalg.pinv(sufficient.xtx, hermitian=True) @ sufficient.xty
    sse = float(sufficient.yty - 2.0 * beta @ sufficient.xty + beta @ sufficient.xtx @ beta)
    return LinearFit(name=name, statistics=sufficient, beta=beta, sse=max(sse, 0.0))


def model_metrics(fit: LinearFit) -> dict[str, float | int]:
    n = fit.n
    p = len(fit.names)
    centered_tss = fit.statistics.yty - (fit.statistics.sum_y**2 / n)
    r_squared = 1.0 - fit.sse / centered_tss
    adjusted = 1.0 - (1.0 - r_squared) * ((n - 1.0) / (n - p))
    sigma2_mle = fit.sse / n
    minus_two_log_likelihood = n * (math.log(2.0 * math.pi * sigma2_mle) + 1.0)
    return {
        "nobs": n,
        "parameter_count": p,
        "r_squared": r_squared,
        "adjusted_r_squared": adjusted,
        "aic": minus_two_log_likelihood + 2.0 * p,
        "bic": minus_two_log_likelihood + math.log(n) * p,
        "residual_standard_deviation_log_scale": math.sqrt(fit.sse / (n - p)),
    }


def build_design(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the frozen M2 matrix in the same reference-level coding."""
    rows = len(frame)
    design = np.zeros((rows, len(M2_NAMES)), dtype=np.float64)
    design[:, 0] = 1.0

    hours = frame["pickup_hour"].to_numpy(dtype=np.int16, copy=False)
    for hour in range(1, 24):
        design[:, M2_NAMES.index(_hour_name(hour))] = hours == hour

    weekdays = frame["pickup_weekday"].astype(str).to_numpy()
    for day in WEEKDAYS[1:]:
        design[:, M2_NAMES.index(_weekday_name(day))] = weekdays == day

    months = frame["month"].to_numpy(dtype=np.int16, copy=False)
    for month in range(2, 13):
        design[:, M2_NAMES.index(_month_name(month))] = months == month

    borough_raw = frame["pickup_borough_model"].astype(str).to_numpy()
    borough = np.where(np.isin(borough_raw, BOROUGHS), borough_raw, "Manhattan")
    for value in BOROUGHS[1:]:
        design[:, M2_NAMES.index(_borough_name(value))] = borough == value

    platform = frame["platform"].astype(str).to_numpy()
    is_lyft = platform == "Lyft"
    design[:, M2_NAMES.index(PLATFORM_TERM)] = is_lyft

    fare = frame["base_passenger_fare"].to_numpy(dtype=np.float64, copy=False)
    miles = frame["trip_miles"].to_numpy(dtype=np.float64, copy=False)
    year = frame["year"].to_numpy(dtype=np.int16, copy=False)
    year_centered = year.astype(np.float64) - 2022.0
    design[:, M2_NAMES.index("log_fare")] = np.log(fare)
    design[:, M2_NAMES.index("log1p_miles")] = np.log1p(miles)
    design[:, M2_NAMES.index("year_centered")] = year_centered

    interaction_boroughs = BOROUGHS[1:]
    for value, name in zip(interaction_boroughs, INTERACTION_NAMES[:4], strict=True):
        design[:, M2_NAMES.index(name)] = is_lyft & (borough == value)
    design[:, M2_NAMES.index("lyft_x_year")] = is_lyft * year_centered
    return design, fare, miles


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(source_dir: Path) -> list[dict[str, Any]]:
    files = sorted(source_dir.glob("model_full_*.parquet"))
    if len(files) != 48:
        raise ValueError(f"Expected 48 full-clean files; found {len(files)}")
    return [
        {
            "name": path.name,
            "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in files
    ]


def build_population_cache(
    source_dir: Path,
    cache_dir: Path,
    expected_rows: int,
    batch_size: int,
) -> dict[str, Any]:
    """Materialize only eligible positive-tip rows, one file per month."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "cache_manifest.json"
    sources = source_manifest(source_dir)
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        outputs_exist = all(
            (cache_dir / item["cache_file"]).is_file() for item in existing["files"]
        )
        if existing.get("sources") == sources and outputs_exist:
            if existing.get("group_b_rows") != expected_rows:
                raise ValueError("Cached Group B rows do not match the audited count")
            return existing

    records: list[dict[str, Any]] = []
    total_rows = 0
    for source_record in sources:
        source = source_dir / source_record["name"]
        output_name = source.name.replace("model_full_", "group_b_population_")
        output = cache_dir / output_name
        temporary = output.with_suffix(".parquet.tmp")
        temporary.unlink(missing_ok=True)
        writer: Any = None
        rows = 0
        parquet_file = pq.ParquetFile(source)
        try:
            for batch in parquet_file.iter_batches(
                columns=list(SOURCE_COLUMNS), batch_size=batch_size
            ):
                valid = pc.fill_null(batch.column("valid_for_primary_model"), False)
                positive = pc.greater(batch.column("tips"), 0.0)
                filtered = pa.Table.from_batches([batch]).filter(pc.and_(valid, positive))
                if filtered.num_rows == 0:
                    continue
                if writer is None:
                    writer = pq.ParquetWriter(
                        temporary,
                        filtered.schema,
                        compression="zstd",
                        use_dictionary=True,
                    )
                writer.write_table(filtered, row_group_size=batch_size)
                rows += filtered.num_rows
        finally:
            if writer is not None:
                writer.close()
        if writer is None:
            raise ValueError(f"No eligible Group B rows found in {source.name}")
        temporary.replace(output)
        total_rows += rows
        records.append(
            {
                "source_file": source.name,
                "cache_file": output.name,
                "rows": rows,
                "bytes": output.stat().st_size,
            }
        )
        print(f"cache_file={output.name} rows={rows}", flush=True)

    if total_rows != expected_rows:
        raise ValueError(
            f"Cache rows {total_rows} do not reconcile to audited rows {expected_rows}"
        )
    manifest = {
        "status": "PASS",
        "sources": sources,
        "files": records,
        "group_b_rows": total_rows,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def iter_cache(cache_dir: Path, batch_size: int) -> Iterator[tuple[int, int, pd.DataFrame]]:
    import pyarrow.parquet as pq

    for path in sorted(cache_dir.glob("group_b_population_*.parquet")):
        match = path.stem.removeprefix("group_b_population_").split("-")
        year, month = int(match[0]), int(match[1])
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=batch_size):
            yield year, month, batch.to_pandas()


def collect_tip_summary(
    cache_dir: Path,
    work_dir: Path,
    expected_rows: int,
    batch_size: int,
) -> tuple[float, float, float, pd.DataFrame]:
    work_dir.mkdir(parents=True, exist_ok=True)
    values_path = work_dir / "positive_tips.float64.dat"
    values = np.memmap(values_path, dtype="float64", mode="w+", shape=(expected_rows,))
    offset = 0
    monthly_rows: list[dict[str, Any]] = []
    current_key: tuple[int, int] | None = None
    current_values: list[np.ndarray] = []

    def finish_month(key: tuple[int, int] | None, arrays: list[np.ndarray]) -> None:
        if key is None:
            return
        combined = np.concatenate(arrays)
        monthly_rows.append(
            {
                "year": key[0],
                "month": key[1],
                "rows": len(combined),
                "median_tip": float(np.median(combined)),
            }
        )

    for year, month, frame in iter_cache(cache_dir, batch_size):
        key = (year, month)
        if current_key is not None and key != current_key:
            finish_month(current_key, current_values)
            current_values = []
        current_key = key
        tips = frame["tips"].to_numpy(dtype=np.float64, copy=False)
        values[offset : offset + len(tips)] = tips
        offset += len(tips)
        current_values.append(np.asarray(tips).copy())
    finish_month(current_key, current_values)
    values.flush()
    if offset != expected_rows:
        raise ValueError("Tip summary row count does not reconcile")
    p999 = float(np.quantile(values, 0.999))
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    del values
    return p999, minimum, maximum, pd.DataFrame(monthly_rows)


def collect_crossproducts(
    cache_dir: Path,
    p999: float,
    batch_size: int,
) -> dict[str, SufficientStatistics]:
    by_year = {year: SufficientStatistics.empty(M2_NAMES) for year in range(2022, 2026)}
    excluded_p999 = SufficientStatistics.empty(M1_NAMES)
    excluded_rate = SufficientStatistics.empty(M1_NAMES)
    for year, _month, frame in iter_cache(cache_dir, batch_size):
        design, fare, _miles = build_design(frame)
        tips = frame["tips"].to_numpy(dtype=np.float64, copy=False)
        outcome = np.log(tips)
        by_year[year].update(design, outcome)
        design_m1 = design[:, M1_FROM_M2]
        high_tip = tips > p999
        high_rate = tips / fare > 1.0
        excluded_p999.update(design_m1[high_tip], outcome[high_tip])
        excluded_rate.update(design_m1[high_rate], outcome[high_rate])
        print(f"crossproducts={year}-{_month:02d}", flush=True)
    result: dict[str, SufficientStatistics] = {
        f"year_{year}": value for year, value in by_year.items()
    }
    result["excluded_p999"] = excluded_p999
    result["excluded_rate"] = excluded_rate
    return result


def add_many(items: list[SufficientStatistics]) -> SufficientStatistics:
    result = items[0]
    for item in items[1:]:
        result = result + item
    return result


def prepare_ols_models(
    sufficient: dict[str, SufficientStatistics],
) -> dict[str, LinearFit]:
    years = {year: sufficient[f"year_{year}"] for year in range(2022, 2026)}
    all_m2 = add_many(list(years.values()))
    development_m2 = add_many([years[2022], years[2023], years[2024]])
    all_m1 = all_m2.subset(M1_NAMES)
    models = {
        "m0": fit_ols("m0", all_m2.subset(M0_NAMES)),
        "m1": fit_ols("m1", all_m1),
        "m2": fit_ols("m2", all_m2),
        "candidate_ols": fit_ols("candidate_ols", development_m2),
        "exclude_p999": fit_ols("exclude_p999", all_m1 - sufficient["excluded_p999"]),
        "exclude_rate": fit_ols("exclude_rate", all_m1 - sufficient["excluded_rate"]),
        "fare_only": fit_ols("fare_only", all_m2.subset(FARE_ONLY_NAMES)),
        "distance_only": fit_ols("distance_only", all_m2.subset(DISTANCE_ONLY_NAMES)),
        "tip_rate": fit_ols("tip_rate", all_m1.tip_rate_response()),
    }
    for omitted in range(2022, 2026):
        loo = all_m2 - years[omitted]
        models[f"loo_{omitted}"] = fit_ols(f"loo_{omitted}", loo.subset(M1_NAMES))
    return models


def select_design(design_m2: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    return design_m2[:, _indices(M2_NAMES, names)]


def model_mask(name: str, year: int, tips: np.ndarray, fare: np.ndarray, p999: float) -> np.ndarray:
    mask = np.ones(len(tips), dtype=bool)
    if name == "candidate_ols":
        mask &= year <= 2024
    elif name == "exclude_p999":
        mask &= tips <= p999
    elif name == "exclude_rate":
        mask &= tips / fare <= 1.0
    elif name.startswith("loo_"):
        mask &= year != int(name.removeprefix("loo_"))
    return mask


def residual_pass(
    cache_dir: Path,
    work_dir: Path,
    models: dict[str, LinearFit],
    p999: float,
    batch_size: int,
) -> dict[str, np.memmap]:
    work_dir.mkdir(parents=True, exist_ok=True)
    development_rows = models["candidate_ols"].n
    validation_rows = models["m2"].n - development_rows
    residuals = np.memmap(
        work_dir / "candidate_ols_residuals.dat",
        dtype="float64",
        mode="w+",
        shape=(development_rows,),
    )
    validation_actual = np.memmap(
        work_dir / "validation_actual.dat",
        dtype="float64",
        mode="w+",
        shape=(validation_rows,),
    )
    validation_ols_log = np.memmap(
        work_dir / "validation_ols_log.dat",
        dtype="float64",
        mode="w+",
        shape=(validation_rows,),
    )
    development_offset = 0
    validation_offset = 0
    covariance_models = {
        "m1",
        "m2",
        "exclude_p999",
        "exclude_rate",
        "fare_only",
        "distance_only",
        "tip_rate",
        "loo_2022",
        "loo_2023",
        "loo_2024",
        "loo_2025",
    }
    smear_models = {"m1", "m2", "candidate_ols"}

    for year, month, frame in iter_cache(cache_dir, batch_size):
        design_m2, fare, _miles = build_design(frame)
        tips = frame["tips"].to_numpy(dtype=np.float64, copy=False)
        log_tips = np.log(tips)
        cluster = year * 100 + month
        for name, fit in models.items():
            mask = model_mask(name, year, tips, fare, p999)
            if not mask.any():
                continue
            design = select_design(design_m2[mask], fit.names)
            outcome = log_tips[mask]
            if name == "tip_rate":
                outcome = outcome - np.log(fare[mask])
            fitted = design @ fit.beta
            model_residuals = outcome - fitted
            if name in covariance_models:
                fit.add_cluster_score(cluster, design.T @ model_residuals)
            if name in smear_models:
                fit.smearing_sum += float(np.exp(model_residuals).sum())
                fit.smearing_rows += len(model_residuals)
            if name == "candidate_ols":
                next_offset = development_offset + len(model_residuals)
                residuals[development_offset:next_offset] = model_residuals
                development_offset = next_offset

        if year == 2025:
            prediction = design_m2 @ models["candidate_ols"].beta
            next_offset = validation_offset + len(tips)
            validation_actual[validation_offset:next_offset] = tips
            validation_ols_log[validation_offset:next_offset] = prediction
            validation_offset = next_offset
        print(f"ols_residuals={year}-{month:02d}", flush=True)

    if development_offset != development_rows or validation_offset != validation_rows:
        raise ValueError("Candidate residual or validation rows do not reconcile")
    for name in covariance_models:
        models[name].finalize_cluster_covariance()
    for array in (residuals, validation_actual, validation_ols_log):
        array.flush()
    return {
        "development_residuals": residuals,
        "validation_actual": validation_actual,
        "validation_ols_log": validation_ols_log,
    }


def gamma_irls(
    cache_dir: Path,
    models: dict[str, LinearFit],
    batch_size: int,
    tolerance: float = 1e-10,
    maximum_iterations: int = 50,
) -> tuple[LinearFit, LinearFit, int]:
    candidate_stats = models["candidate_ols"].statistics
    sensitivity_stats = models["m1"].statistics
    candidate_beta = models["candidate_ols"].beta.copy()
    sensitivity_beta = models["m1"].beta.copy()
    candidate_inverse = np.linalg.pinv(candidate_stats.xtx, hermitian=True)
    sensitivity_inverse = np.linalg.pinv(sensitivity_stats.xtx, hermitian=True)

    converged = False
    iteration = 0
    for iteration in range(1, maximum_iterations + 1):
        candidate_xz = np.zeros_like(candidate_beta)
        sensitivity_xz = np.zeros_like(sensitivity_beta)
        for year, month, frame in iter_cache(cache_dir, batch_size):
            design_m2, _fare, _miles = build_design(frame)
            tips = frame["tips"].to_numpy(dtype=np.float64, copy=False)
            design_m1 = design_m2[:, M1_FROM_M2]
            eta = design_m1 @ sensitivity_beta
            mean = np.exp(np.clip(eta, -30.0, 30.0))
            working = eta + tips / mean - 1.0
            sensitivity_xz += design_m1.T @ working
            if year <= 2024:
                candidate_eta = design_m2 @ candidate_beta
                candidate_mean = np.exp(np.clip(candidate_eta, -30.0, 30.0))
                candidate_working = candidate_eta + tips / candidate_mean - 1.0
                candidate_xz += design_m2.T @ candidate_working
            print(f"gamma_iteration={iteration} month={year}-{month:02d}", flush=True)
        new_candidate = candidate_inverse @ candidate_xz
        new_sensitivity = sensitivity_inverse @ sensitivity_xz
        change = max(
            float(np.max(np.abs(new_candidate - candidate_beta))),
            float(np.max(np.abs(new_sensitivity - sensitivity_beta))),
        )
        candidate_beta = new_candidate
        sensitivity_beta = new_sensitivity
        print(f"gamma_iteration={iteration} maximum_change={change:.12g}", flush=True)
        if change < tolerance:
            converged = True
            break
    if not converged:
        raise ValueError("Streamed Gamma IRLS failed to converge")
    candidate = LinearFit(
        name="candidate_gamma",
        statistics=candidate_stats,
        beta=candidate_beta,
        sse=float("nan"),
    )
    sensitivity = LinearFit(
        name="sensitivity_gamma",
        statistics=sensitivity_stats,
        beta=sensitivity_beta,
        sse=float("nan"),
    )
    return candidate, sensitivity, iteration


def gamma_final_pass(
    cache_dir: Path,
    work_dir: Path,
    candidate: LinearFit,
    sensitivity: LinearFit,
    validation_rows: int,
    batch_size: int,
) -> tuple[np.memmap, float]:
    validation_prediction = np.memmap(
        work_dir / "validation_gamma_prediction.dat",
        dtype="float64",
        mode="w+",
        shape=(validation_rows,),
    )
    offset = 0
    pearson_chi2 = 0.0
    for year, month, frame in iter_cache(cache_dir, batch_size):
        design_m2, _fare, _miles = build_design(frame)
        design_m1 = design_m2[:, M1_FROM_M2]
        tips = frame["tips"].to_numpy(dtype=np.float64, copy=False)
        sensitivity_mean = np.exp(np.clip(design_m1 @ sensitivity.beta, -30.0, 30.0))
        sensitivity_score = design_m1.T @ (tips / sensitivity_mean - 1.0)
        sensitivity.add_cluster_score(year * 100 + month, sensitivity_score)
        if year <= 2024:
            candidate_mean = np.exp(np.clip(design_m2 @ candidate.beta, -30.0, 30.0))
            pearson_chi2 += float(np.square((tips - candidate_mean) / candidate_mean).sum())
        else:
            candidate_mean = np.exp(np.clip(design_m2 @ candidate.beta, -30.0, 30.0))
            next_offset = offset + len(tips)
            validation_prediction[offset:next_offset] = candidate_mean
            offset = next_offset
        print(f"gamma_final={year}-{month:02d}", flush=True)
    if offset != validation_rows:
        raise ValueError("Gamma validation rows do not reconcile")
    sensitivity.finalize_cluster_covariance()
    validation_prediction.flush()
    return validation_prediction, pearson_chi2


def prediction_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    residual = np.asarray(actual) - np.asarray(predicted)
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "mean_error_actual_minus_predicted": float(np.mean(residual)),
        "median_absolute_error": float(np.median(np.abs(residual))),
        "actual_mean": float(np.mean(actual)),
        "predicted_mean": float(np.mean(predicted)),
    }


def calibration_table(
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    order = np.argsort(np.asarray(predicted), kind="mergesort")
    rows: list[dict[str, Any]] = []
    for decile, indices in enumerate(np.array_split(order, 10), start=1):
        rows.append(
            {
                "model": model_name,
                "prediction_decile": decile,
                "rows": len(indices),
                "actual_mean_tip": float(np.mean(np.asarray(actual)[indices])),
                "predicted_mean_tip": float(np.mean(np.asarray(predicted)[indices])),
                "actual_median_tip": float(np.median(np.asarray(actual)[indices])),
            }
        )
    return pd.DataFrame(rows)


def percent(coefficient: float) -> float:
    return 100.0 * math.expm1(coefficient)


def direct_effects(fit: LinearFit) -> dict[str, float | None]:
    output: dict[str, float | None] = {}
    if "log_fare" in fit.names:
        estimate, low, high = fit.interval("log_fare")
        change = math.log(1.1)
        output.update(
            {
                "fare_10_percent": percent(estimate * change),
                "fare_ci_low": percent(low * change),
                "fare_ci_high": percent(high * change),
            }
        )
    else:
        output.update({"fare_10_percent": None, "fare_ci_low": None, "fare_ci_high": None})
    for prefix, term in (
        ("one_year", "year_centered"),
        ("lyft_vs_uber", PLATFORM_TERM),
    ):
        estimate, low, high = fit.interval(term)
        output.update(
            {
                f"{prefix}_percent": percent(estimate),
                f"{prefix}_ci_low": percent(low),
                f"{prefix}_ci_high": percent(high),
            }
        )
    return output


def distance_terms(fit: LinearFit) -> tuple[float, float, float] | None:
    if "log1p_miles" not in fit.names:
        return None
    return fit.interval("log1p_miles")


def final_standardization_pass(
    cache_dir: Path,
    models: dict[str, LinearFit],
    gamma: LinearFit,
    p999: float,
    minimum_tip: float,
    maximum_tip: float,
    batch_size: int,
) -> dict[str, Any]:
    distance_models = {
        name: fit
        for name, fit in {**models, "gamma": gamma}.items()
        if name
        in {
            "m1",
            "exclude_p999",
            "exclude_rate",
            "distance_only",
            "tip_rate",
            "gamma",
            "loo_2022",
            "loo_2023",
            "loo_2024",
            "loo_2025",
        }
    }
    distance_sums = {
        name: {"weight": 0.0, "changes": np.zeros(3, dtype=float)} for name in distance_models
    }
    m1 = models["m1"]
    m2 = models["m2"]
    m1_smear = m1.smearing_factor()
    m2_smear = m2.smearing_factor()
    fitted_dollar_sum = 0.0
    platform_base_sum = 0.0
    borough_base_sum = 0.0
    interaction_base_sum = 0.0
    total_rows = 0
    linear_edges = np.linspace(0.0, p999, 61)
    log_edges = np.linspace(math.log(minimum_tip), math.log(maximum_tip), 61)
    linear_counts = np.zeros(60, dtype=np.int64)
    log_counts = np.zeros(60, dtype=np.int64)

    borough_coefficients_m1 = {"Manhattan": 0.0}
    borough_coefficients_m2 = {"Manhattan": 0.0}
    interaction_coefficients = {"Manhattan": 0.0}
    for borough in BOROUGHS[1:]:
        borough_coefficients_m1[borough] = m1.coefficient(_borough_name(borough))
        borough_coefficients_m2[borough] = m2.coefficient(_borough_name(borough))
        interaction_coefficients[borough] = m2.coefficient(
            f"lyft_x_{borough.lower().replace(' ', '_')}"
        )

    for year, _month, frame in iter_cache(cache_dir, batch_size):
        design_m2, fare, miles = build_design(frame)
        tips = frame["tips"].to_numpy(dtype=np.float64, copy=False)
        design_m1 = design_m2[:, M1_FROM_M2]
        eta_m1 = design_m1 @ m1.beta
        eta_m2 = design_m2 @ m2.beta
        fitted_dollars = np.exp(eta_m1) * m1_smear
        fitted_dollar_sum += float(fitted_dollars.sum())
        total_rows += len(tips)

        platform = frame["platform"].astype(str).to_numpy()
        current_platform = (platform == "Lyft") * m1.coefficient(PLATFORM_TERM)
        platform_base_sum += float(np.exp(eta_m1 - current_platform).sum()) * m1_smear

        borough_raw = frame["pickup_borough_model"].astype(str).to_numpy()
        borough = np.where(np.isin(borough_raw, BOROUGHS), borough_raw, "Manhattan")
        current_borough_m1 = np.zeros(len(borough), dtype=float)
        current_borough_m2 = np.zeros(len(borough), dtype=float)
        current_interaction = np.zeros(len(borough), dtype=float)
        for value in BOROUGHS[1:]:
            borough_mask = borough == value
            current_borough_m1[borough_mask] = borough_coefficients_m1[value]
            current_borough_m2[borough_mask] = borough_coefficients_m2[value]
            current_interaction[borough_mask] = interaction_coefficients[value]
        borough_base_sum += float(np.exp(eta_m1 - current_borough_m1).sum()) * m1_smear

        year_centered = year - 2022
        current_platform_m2 = (platform == "Lyft") * (
            m2.coefficient(PLATFORM_TERM)
            + m2.coefficient("lyft_x_year") * year_centered
            + current_interaction
        )
        base_eta = (
            eta_m2
            - m2.coefficient("year_centered") * year_centered
            - current_borough_m2
            - current_platform_m2
        )
        interaction_base_sum += float(np.exp(base_eta).sum()) * m2_smear

        delta = np.log1p(miles + 1.0) - np.log1p(miles)
        for name, fit in distance_models.items():
            mask = model_mask(name, year, tips, fare, p999)
            if name == "gamma":
                mask = np.ones(len(tips), dtype=bool)
            if not mask.any():
                continue
            design = select_design(design_m2[mask], fit.names)
            eta = design @ fit.beta
            weight = np.exp(np.clip(eta, -30.0, 30.0))
            coefficients = distance_terms(fit)
            if coefficients is None:
                continue
            changes = np.vstack(
                [np.expm1(coefficient * delta[mask]) for coefficient in coefficients]
            )
            distance_sums[name]["weight"] += float(weight.sum())
            distance_sums[name]["changes"] += changes @ weight

        linear_counts += np.histogram(np.minimum(tips, p999), bins=linear_edges)[0]
        log_counts += np.histogram(np.log(tips), bins=log_edges)[0]

    distance = {
        name: 100.0 * item["changes"] / item["weight"] for name, item in distance_sums.items()
    }
    return {
        "rows": total_rows,
        "fitted_dollar_mean": fitted_dollar_sum / total_rows,
        "platform_base_mean": platform_base_sum / total_rows,
        "borough_base_mean": borough_base_sum / total_rows,
        "interaction_base_mean": interaction_base_sum / total_rows,
        "distance": distance,
        "linear_edges": linear_edges,
        "linear_counts": linear_counts,
        "log_edges": log_edges,
        "log_counts": log_counts,
    }


def effect_table(fit: LinearFit) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if fit.covariance is None:
        raise ValueError("Effect table requires clustered covariance")
    for index, term in enumerate(fit.names):
        estimate, low, high = fit.interval(term)
        standard_error = math.sqrt(max(float(fit.covariance[index, index]), 0.0))
        p_value = float(2.0 * stats.norm.sf(abs(estimate / standard_error)))
        if term == "Intercept":
            kind = "intercept"
            transformed = transformed_low = transformed_high = np.nan
        elif term == "log_fare":
            kind = "elasticity_fare"
            transformed, transformed_low, transformed_high = estimate, low, high
        elif term == "log1p_miles":
            kind = "elasticity_log1p_miles"
            transformed, transformed_low, transformed_high = estimate, low, high
        else:
            kind = "percent_difference"
            transformed, transformed_low, transformed_high = (
                percent(estimate),
                percent(low),
                percent(high),
            )
        rows.append(
            {
                "term": term,
                "effect_kind": kind,
                "estimate_log_scale": estimate,
                "cluster_robust_se": standard_error,
                "ci_low_log_scale": low,
                "ci_high_log_scale": high,
                "p_value": p_value,
                "reported_effect": transformed,
                "reported_ci_low": transformed_low,
                "reported_ci_high": transformed_high,
            }
        )
    return pd.DataFrame(rows)


def bq2_effects(fit: LinearFit, standard: dict[str, Any]) -> dict[str, Any]:
    fare, fare_low, fare_high = fit.interval("log_fare")
    year, year_low, year_high = fit.interval("year_centered")
    platform, platform_low, platform_high = fit.interval(PLATFORM_TERM)
    distance = standard["distance"]["m1"]
    average_mean = standard["fitted_dollar_mean"]
    change = math.log(1.1)
    return {
        "fare_10_percent": {
            "label": "10% increase in base passenger fare",
            "percent_change": percent(fare * change),
            "ci_low": percent(fare_low * change),
            "ci_high": percent(fare_high * change),
        },
        "distance_plus_one_mile": {
            "label": "add one trip mile",
            "average_dollar_change": average_mean * distance[0] / 100.0,
            "average_dollar_ci_low": average_mean * distance[1] / 100.0,
            "average_dollar_ci_high": average_mean * distance[2] / 100.0,
            "average_percent_change": float(distance[0]),
            "average_percent_ci_low": float(distance[1]),
            "average_percent_ci_high": float(distance[2]),
        },
        "one_year_trend": {
            "label": "one-calendar-year increase",
            "percent_change": percent(year),
            "ci_low": percent(year_low),
            "ci_high": percent(year_high),
        },
        "lyft_vs_uber": {
            "label": "Lyft versus Uber",
            "percent_change": percent(platform),
            "ci_low": percent(platform_low),
            "ci_high": percent(platform_high),
        },
    }


def adjusted_predictions(fit: LinearFit, standard: dict[str, Any]) -> pd.DataFrame:
    platform = fit.coefficient(PLATFORM_TERM)
    platform_base = standard["platform_base_mean"]
    rows: list[dict[str, Any]] = [
        {
            "family": "platform",
            "level": "Uber",
            "reference": "Uber",
            "adjusted_mean_tip": platform_base,
            "ratio_to_reference": 1.0,
        },
        {
            "family": "platform",
            "level": "Lyft",
            "reference": "Uber",
            "adjusted_mean_tip": platform_base * math.exp(platform),
            "ratio_to_reference": math.exp(platform),
        },
    ]
    borough_base = standard["borough_base_mean"]
    for borough in BOROUGHS:
        coefficient = 0.0 if borough == "Manhattan" else fit.coefficient(_borough_name(borough))
        rows.append(
            {
                "family": "borough",
                "level": borough,
                "reference": "Manhattan",
                "adjusted_mean_tip": borough_base * math.exp(coefficient),
                "ratio_to_reference": math.exp(coefficient),
            }
        )
    return pd.DataFrame(rows)


def linear_contrast(fit: LinearFit, weights: dict[str, float]) -> dict[str, float]:
    if fit.covariance is None:
        raise ValueError("Contrast requires clustered covariance")
    vector = np.zeros(len(fit.names), dtype=float)
    for term, weight in weights.items():
        vector[fit.index(term)] = weight
    estimate = float(vector @ fit.beta)
    standard_error = float(math.sqrt(max(vector @ fit.covariance @ vector, 0.0)))
    critical = float(stats.norm.ppf(0.975))
    low, high = estimate - critical * standard_error, estimate + critical * standard_error
    return {
        "estimate_log_scale": estimate,
        "cluster_robust_se": standard_error,
        "ci_low_log_scale": low,
        "ci_high_log_scale": high,
        "percent_difference": percent(estimate),
        "percent_ci_low": percent(low),
        "percent_ci_high": percent(high),
    }


def interaction_outputs(
    fit: LinearFit,
    standard: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    contrast_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    base = standard["interaction_base_mean"]
    for year in range(2022, 2026):
        centered = year - 2022
        for borough in BOROUGHS:
            borough_term = None if borough == "Manhattan" else _borough_name(borough)
            interaction_term = (
                None if borough == "Manhattan" else f"lyft_x_{borough.lower().replace(' ', '_')}"
            )
            weights = {PLATFORM_TERM: 1.0, "lyft_x_year": float(centered)}
            if interaction_term is not None:
                weights[interaction_term] = 1.0
            contrast_rows.append(
                {
                    "year": year,
                    "borough": borough,
                    "comparison": "Lyft versus Uber",
                    **linear_contrast(fit, weights),
                }
            )
            borough_value = 0.0 if borough_term is None else fit.coefficient(borough_term)
            year_value = fit.coefficient("year_centered") * centered
            uber_mean = base * math.exp(year_value + borough_value)
            prediction_rows.append(
                {
                    "year": year,
                    "borough": borough,
                    "platform": "Uber",
                    "adjusted_mean_tip": uber_mean,
                }
            )
            lyft_addition = (
                fit.coefficient(PLATFORM_TERM) + fit.coefficient("lyft_x_year") * centered
            )
            if interaction_term is not None:
                lyft_addition += fit.coefficient(interaction_term)
            prediction_rows.append(
                {
                    "year": year,
                    "borough": borough,
                    "platform": "Lyft",
                    "adjusted_mean_tip": uber_mean * math.exp(lyft_addition),
                }
            )

    def joint(terms: tuple[str, ...]) -> dict[str, Any]:
        if fit.covariance is None:
            raise ValueError("Joint test requires clustered covariance")
        index = [fit.index(term) for term in terms]
        beta = fit.beta[index]
        covariance = fit.covariance[np.ix_(index, index)]
        statistic = float(beta @ np.linalg.pinv(covariance, hermitian=True) @ beta)
        return {
            "statistic": statistic,
            "degrees_of_freedom": len(index),
            "p_value": float(stats.chi2.sf(statistic, len(index))),
        }

    tests = {
        "platform_by_borough": joint(INTERACTION_NAMES[:4]),
        "platform_by_year": joint(("lyft_x_year",)),
    }
    return pd.DataFrame(contrast_rows), pd.DataFrame(prediction_rows), tests


def scenario_effects(
    fit: LinearFit,
    distance: np.ndarray | None,
) -> dict[str, float | None]:
    output = direct_effects(fit)
    if distance is None:
        output.update(
            {
                "distance_plus_one_mile_percent": None,
                "distance_ci_low": None,
                "distance_ci_high": None,
            }
        )
    else:
        output.update(
            {
                "distance_plus_one_mile_percent": float(distance[0]),
                "distance_ci_low": float(distance[1]),
                "distance_ci_high": float(distance[2]),
            }
        )
    return output


def range_summary(frame: pd.DataFrame) -> dict[str, Any]:
    fields = (
        "fare_10_percent",
        "distance_plus_one_mile_percent",
        "one_year_percent",
        "lyft_vs_uber_percent",
    )
    output: dict[str, Any] = {}
    for field in fields:
        values = pd.to_numeric(frame[field], errors="coerce").dropna()
        output[field] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "direction_stable": bool((values > 0).all() or (values < 0).all()),
            "scenario_count": len(values),
        }
    return output


def create_b2_descriptive_figures(
    standard: dict[str, Any],
    monthly: pd.DataFrame,
    figure_dir: Path,
) -> list[str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    distribution_path = figure_dir / "b2_tip_distribution_population.png"
    monthly_path = figure_dir / "b2_monthly_median_tip_population.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    linear_edges = standard["linear_edges"]
    log_edges = standard["log_edges"]
    axes[0].stairs(standard["linear_counts"], linear_edges, fill=True, color="#35618f")
    axes[0].set_title("Positive tips are strongly right-skewed")
    axes[0].set_xlabel("Tip amount, capped at pooled p99.9 ($)")
    axes[0].set_ylabel("Trips")
    axes[1].stairs(standard["log_counts"], log_edges, fill=True, color="#b45f06")
    axes[1].set_title("Log transform reduces but does not remove right skew")
    axes[1].set_xlabel("log(tip amount)")
    axes[1].set_ylabel("Trips")
    fig.tight_layout()
    fig.savefig(distribution_path, dpi=160)
    plt.close(fig)

    dates = pd.to_datetime({"year": monthly["year"], "month": monthly["month"], "day": 1})
    fig, axis = plt.subplots(figsize=(10.5, 4.5))
    axis.plot(dates, monthly["median_tip"], marker="o", markersize=3)
    axis.set_title("Median positive tip across the 48 full-population months")
    axis.set_xlabel("Pickup month")
    axis.set_ylabel("Median positive tip ($)")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(monthly_path, dpi=160)
    plt.close(fig)
    return [distribution_path.name, monthly_path.name]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS":
        raise ValueError("The full cleaned dataset audit is not PASS")
    expected_rows = int(audit["counts"]["group_b_primary_rows"])
    if expected_rows <= 1_000_000:
        raise ValueError("Audited Group B population is unexpectedly small")

    population_config = json.loads(args.population_config.read_text(encoding="utf-8"))
    if population_config.get("status") != "FROZEN_BEFORE_POPULATION_FIT":
        raise ValueError("The population run configuration was not frozen before fitting")
    if population_config.get("new_predictors") != []:
        raise ValueError("The population rerun may not introduce new predictors")
    decision = json.loads(args.model_decision.read_text(encoding="utf-8"))
    if decision.get("status") != "FROZEN_AFTER_FULL_HPC_REVIEW":
        raise ValueError("The B2 response-model decision is not frozen")
    if decision.get("selected_primary_model") != "lognormal_ols_duan_smearing":
        raise ValueError("The population rerun must preserve the frozen response model")

    config_paths = {
        "b2": args.b2_config,
        "bq2": args.bq2_config,
        "bq3": args.bq3_config,
        "bq4": args.bq4_config,
    }
    configs = {
        name: json.loads(path.read_text(encoding="utf-8")) for name, path in config_paths.items()
    }
    expected_status = {
        "b2": "FROZEN_BEFORE_CANDIDATE_FIT",
        "bq2": "FROZEN_BEFORE_MAIN_EFFECTS_FIT",
        "bq3": "FROZEN_BEFORE_INTERACTION_FIT",
        "bq4": "FROZEN_BEFORE_SENSITIVITY_FITS",
    }
    for name, status in expected_status.items():
        if configs[name].get("status") != status:
            raise ValueError(f"Frozen configuration status mismatch: {name}")

    output = args.output_dir
    work = args.work_dir
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    cache_manifest = build_population_cache(
        args.input_dir, args.cache_dir, expected_rows, args.batch_size
    )
    p999, minimum_tip, maximum_tip, monthly = collect_tip_summary(
        args.cache_dir, work, expected_rows, args.batch_size
    )
    sufficient = collect_crossproducts(args.cache_dir, p999, args.batch_size)
    models = prepare_ols_models(sufficient)
    arrays = residual_pass(args.cache_dir, work, models, p999, args.batch_size)
    candidate_gamma, sensitivity_gamma, gamma_iterations = gamma_irls(
        args.cache_dir, models, args.batch_size
    )
    gamma_prediction, pearson_chi2 = gamma_final_pass(
        args.cache_dir,
        work,
        candidate_gamma,
        sensitivity_gamma,
        len(arrays["validation_actual"]),
        args.batch_size,
    )
    standard = final_standardization_pass(
        args.cache_dir,
        models,
        sensitivity_gamma,
        p999,
        minimum_tip,
        maximum_tip,
        args.batch_size,
    )
    if standard["rows"] != expected_rows:
        raise ValueError("Final standardization rows do not reconcile")

    figure_root = output / "figures"
    b2_figure_dir = figure_root / "b2"
    bq2_figure_dir = figure_root / "bq2"
    bq3_figure_dir = figure_root / "bq3"
    bq4_figure_dir = figure_root / "bq4"

    actual = arrays["validation_actual"]
    ols_prediction = (
        np.exp(arrays["validation_ols_log"]) * models["candidate_ols"].smearing_factor()
    )
    gamma_metrics = prediction_metrics(actual, gamma_prediction)
    ols_metrics = prediction_metrics(actual, ols_prediction)
    calibration = pd.concat(
        [
            calibration_table(actual, ols_prediction, "lognormal_ols_duan_smearing"),
            calibration_table(actual, gamma_prediction, "gamma_glm_log_link"),
        ],
        ignore_index=True,
    )
    calibration_path = output / "b2" / "calibration_2025_population.csv"
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration.to_csv(calibration_path, index=False)
    b2_figures = create_b2_descriptive_figures(standard, monthly, b2_figure_dir)
    calibration_name = "b2_validation_calibration_population.png"
    original_name = create_calibration_figure(calibration, b2_figure_dir)
    (b2_figure_dir / original_name).replace(b2_figure_dir / calibration_name)
    b2_figures.append(calibration_name)

    development = models["candidate_ols"].statistics
    fare_index = development.names.index("log_fare")
    miles_index = development.names.index("log1p_miles")
    covariance = development.xtx / development.n
    fare_variance = (
        covariance[fare_index, fare_index] - (development.xtx[0, fare_index] / development.n) ** 2
    )
    miles_variance = (
        covariance[miles_index, miles_index]
        - (development.xtx[0, miles_index] / development.n) ** 2
    )
    cross = covariance[fare_index, miles_index] - (
        development.xtx[0, fare_index] / development.n
    ) * (development.xtx[0, miles_index] / development.n)
    correlation = float(cross / math.sqrt(fare_variance * miles_variance))
    residual_quantiles = np.quantile(arrays["development_residuals"], [0.01, 0.5, 0.99])
    metric_leader = (
        "lognormal_ols_duan_smearing"
        if ols_metrics["rmse"] <= gamma_metrics["rmse"]
        else "gamma_glm_log_link"
    )
    b2_report = {
        "status": "PASS",
        "model_spec_id": configs["b2"]["model_spec_id"],
        "model_spec_status": configs["b2"]["status"],
        "run_mode": "POPULATION",
        "input_directory_name": args.input_dir.name,
        "group_b_rows": expected_rows,
        "development_rows_available": models["candidate_ols"].n,
        "validation_rows_available": len(actual),
        "development_rows_used": models["candidate_ols"].n,
        "validation_rows_used": len(actual),
        "maximum_development_rows": None,
        "maximum_validation_rows": None,
        "figures": b2_figures,
        "candidate_selection_status": "AWAITING_DIAGNOSTIC_REVIEW",
        "metric_leader_by_rmse_only": metric_leader,
        "formulas": {
            "lognormal_ols_duan_smearing": model_formula("log_tips"),
            "gamma_glm_log_link": model_formula("tips"),
        },
        "collinearity": {
            "log_fare_vs_log1p_miles_pearson": correlation,
            "two_predictor_vif": 1.0 / (1.0 - correlation**2),
            "ols_design_condition_number": float(math.sqrt(np.linalg.cond(development.xtx))),
        },
        "models": {
            "lognormal_ols_duan_smearing": {
                "metrics_2025": ols_metrics,
                "smearing_factor": models["candidate_ols"].smearing_factor(),
                "parameter_count": len(M2_NAMES),
                "log_residual_quantiles": {
                    "0.01": float(residual_quantiles[0]),
                    "0.5": float(residual_quantiles[1]),
                    "0.99": float(residual_quantiles[2]),
                },
            },
            "gamma_glm_log_link": {
                "metrics_2025": gamma_metrics,
                "converged": True,
                "iterations": gamma_iterations,
                "parameter_count": len(M2_NAMES),
                "pearson_chi2_per_residual_df": pearson_chi2 / (candidate_gamma.n - len(M2_NAMES)),
            },
        },
        "calibration_output": str(calibration_path),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    b2_path = output / "b2" / "candidate_comparison_population.json"
    write_json(b2_path, b2_report)

    primary_effect = bq2_effects(models["m1"], standard)
    effects = effect_table(models["m1"])
    predictions = adjusted_predictions(models["m1"], standard)
    effects_path = output / "bq2" / "effect_table_population.csv"
    predictions_path = output / "bq2" / "adjusted_predictions_population.csv"
    effects_path.parent.mkdir(parents=True, exist_ok=True)
    effects.to_csv(effects_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    bq2_figures = create_bq2_figures(primary_effect, predictions, bq2_figure_dir, "population")
    bq2_report = {
        "status": "PASS",
        "analysis_id": configs["bq2"]["analysis_id"],
        "analysis_status": configs["bq2"]["status"],
        "run_mode": "POPULATION",
        "observational_boundary": (
            "Conditional associations among valid trips with recorded positive tips; "
            "no causal interpretation."
        ),
        "input_directory_name": args.input_dir.name,
        "group_b_rows_available": expected_rows,
        "rows_used": expected_rows,
        "cluster_variable": "year_month",
        "cluster_count": 48,
        "smearing_factor": models["m1"].smearing_factor(),
        "models": {
            "M0_trip_time": {
                "formula": main_effect_formula("M0_trip_time"),
                **model_metrics(models["m0"]),
            },
            "M1_primary_main_effects": {
                "formula": main_effect_formula("M1_primary_main_effects"),
                **model_metrics(models["m1"]),
            },
        },
        "incremental_fit": {
            "m1_minus_m0_r_squared": model_metrics(models["m1"])["r_squared"]
            - model_metrics(models["m0"])["r_squared"],
            "m1_minus_m0_adjusted_r_squared": model_metrics(models["m1"])["adjusted_r_squared"]
            - model_metrics(models["m0"])["adjusted_r_squared"],
        },
        "primary_effects": primary_effect,
        "effect_table_output": str(effects_path),
        "adjusted_predictions_output": str(predictions_path),
        "figures": bq2_figures,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    bq2_path = output / "bq2" / "main_effects_population.json"
    write_json(bq2_path, bq2_report)

    contrasts, interaction_predictions, joint_tests = interaction_outputs(models["m2"], standard)
    contrasts_path = output / "bq3" / "platform_contrasts_population.csv"
    interaction_predictions_path = output / "bq3" / "standardized_predictions_population.csv"
    contrasts_path.parent.mkdir(parents=True, exist_ok=True)
    contrasts.to_csv(contrasts_path, index=False)
    interaction_predictions.to_csv(interaction_predictions_path, index=False)
    bq3_figures = create_bq3_figures(
        contrasts,
        interaction_predictions,
        bq3_figure_dir,
        "population",
    )
    bq3_report = {
        "status": "PASS",
        "analysis_id": configs["bq3"]["analysis_id"],
        "analysis_status": configs["bq3"]["status"],
        "run_mode": "POPULATION",
        "observational_boundary": (
            "Conditional platform heterogeneity among valid trips with recorded "
            "positive tips; no causal interpretation."
        ),
        "input_directory_name": args.input_dir.name,
        "group_b_rows_available": expected_rows,
        "rows_used": expected_rows,
        "cluster_count": 48,
        "smearing_factor": models["m2"].smearing_factor(),
        "models": {
            "M1_primary_main_effects": {
                "formula": main_effect_formula("M1_primary_main_effects"),
                **model_metrics(models["m1"]),
            },
            "M2_prespecified_interactions": {
                "formula": model_formula("log_tips"),
                **model_metrics(models["m2"]),
            },
        },
        "incremental_fit": {
            "m2_minus_m1_r_squared": model_metrics(models["m2"])["r_squared"]
            - model_metrics(models["m1"])["r_squared"],
            "m2_minus_m1_adjusted_r_squared": model_metrics(models["m2"])["adjusted_r_squared"]
            - model_metrics(models["m1"])["adjusted_r_squared"],
        },
        "joint_tests": joint_tests,
        "contrast_count": len(contrasts),
        "prediction_count": len(interaction_predictions),
        "contrasts_output": str(contrasts_path),
        "predictions_output": str(interaction_predictions_path),
        "figures": bq3_figures,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    bq3_path = output / "bq3" / "interactions_population.json"
    write_json(bq3_path, bq3_report)

    scenario_map = {
        "primary": (models["m1"], "absolute_tip", "ols_log_response", "m1"),
        "exclude_tips_above_p99_9": (
            models["exclude_p999"],
            "absolute_tip",
            "ols_log_response",
            "exclude_p999",
        ),
        "exclude_tip_rate_above_1": (
            models["exclude_rate"],
            "absolute_tip",
            "ols_log_response",
            "exclude_rate",
        ),
        "fare_only": (
            models["fare_only"],
            "absolute_tip",
            "ols_log_response",
            "fare_only",
        ),
        "distance_only": (
            models["distance_only"],
            "absolute_tip",
            "ols_log_response",
            "distance_only",
        ),
        "gamma_log_link": (
            sensitivity_gamma,
            "absolute_tip",
            "gamma_glm_log_link",
            "gamma",
        ),
        "log_tip_rate_without_fare_predictor": (
            models["tip_rate"],
            "relative_tip_rate",
            "ols_log_response",
            "tip_rate",
        ),
    }
    scenario_rows: list[dict[str, Any]] = []
    formulas = sensitivity_formulas()
    for scenario in configs["bq4"]["sensitivity_scenarios"]:
        fit, estimand, family, distance_key = scenario_map[scenario]
        distance = standard["distance"].get(distance_key)
        scenario_rows.append(
            {
                "scenario": scenario,
                "estimand": estimand,
                "model_family": family,
                "formula": formulas[scenario],
                "rows": fit.n,
                "cluster_count": len(fit.cluster_scores),
                "parameter_count": len(fit.names),
                **scenario_effects(fit, distance),
            }
        )
    scenario_frame = pd.DataFrame(scenario_rows)
    loo_rows: list[dict[str, Any]] = []
    for omitted in range(2022, 2026):
        fit = models[f"loo_{omitted}"]
        loo_rows.append(
            {
                "omitted_year": omitted,
                "rows": fit.n,
                "cluster_count": len(fit.cluster_scores),
                **scenario_effects(fit, standard["distance"][f"loo_{omitted}"]),
            }
        )
    loo_frame = pd.DataFrame(loo_rows)
    scenario_path = output / "bq4" / "sensitivity_scenarios_population.csv"
    loo_path = output / "bq4" / "leave_one_year_out_population.csv"
    scenario_path.parent.mkdir(parents=True, exist_ok=True)
    scenario_frame.to_csv(scenario_path, index=False)
    loo_frame.to_csv(loo_path, index=False)
    bq4_figures = create_bq4_figures(scenario_frame, loo_frame, bq4_figure_dir, "population")
    comparable = scenario_frame.loc[scenario_frame["estimand"] == "absolute_tip"]
    bq4_report = {
        "status": "PASS",
        "analysis_id": configs["bq4"]["analysis_id"],
        "analysis_status": configs["bq4"]["status"],
        "run_mode": "POPULATION",
        "observational_boundary": (
            "Sensitivity checks for conditional associations; no causal interpretation."
        ),
        "group_b_rows_available": expected_rows,
        "primary_rows_used": expected_rows,
        "pooled_tip_p99_9": p999,
        "full_population_tip_rate_above_1": sufficient["excluded_rate"].n,
        "scenario_count": len(scenario_frame),
        "leave_one_year_out_count": len(loo_frame),
        "stability_summary": range_summary(comparable),
        "leave_one_year_out_stability": range_summary(loo_frame),
        "scenarios_output": str(scenario_path),
        "leave_one_year_out_output": str(loo_path),
        "figures": bq4_figures,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    bq4_path = output / "bq4" / "sensitivity_population.json"
    write_json(bq4_path, bq4_report)

    for array in arrays.values():
        del array
    del gamma_prediction

    report_paths = [b2_path, bq2_path, bq3_path, bq4_path]
    checksums_path = output / "checksums.sha256"
    artifact_paths = sorted(
        path for path in output.rglob("*") if path.is_file() and path != checksums_path
    )
    checksums_path.write_text(
        "".join(f"{sha256(path)}  {path.relative_to(output)}\n" for path in artifact_paths),
        encoding="utf-8",
    )
    summary = {
        "status": "PASS",
        "analysis_scope": "Group B conditional positive-tip amount",
        "analysis_id": population_config["analysis_id"],
        "analysis_status": population_config["status"],
        "run_mode": "POPULATION",
        "input_directory": str(args.input_dir),
        "audit_report": str(args.audit_report),
        "group_b_rows": expected_rows,
        "development_rows": models["candidate_ols"].n,
        "validation_rows": len(actual),
        "cluster_count": 48,
        "cache_manifest": cache_manifest,
        "reports": [str(path) for path in report_paths],
        "checksums": str(checksums_path),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "git_commit": os.environ.get("GROUP_B_GIT_COMMIT"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    summary_path = output / "population_run_summary.json"
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--population-config", type=Path, required=True)
    parser.add_argument("--model-decision", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--b2-config", type=Path, required=True)
    parser.add_argument("--bq2-config", type=Path, required=True)
    parser.add_argument("--bq3-config", type=Path, required=True)
    parser.add_argument("--bq4-config", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=250_000)
    return parser.parse_args()


def main() -> None:
    report = run_pipeline(parse_args())
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
