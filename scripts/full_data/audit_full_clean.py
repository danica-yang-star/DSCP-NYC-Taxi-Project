"""Stream-audit the 48-month full cleaned NYC HVFHV dataset."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REQUIRED_COLUMNS = (
    "year",
    "month",
    "pickup_datetime",
    "pickup_hour",
    "pickup_weekday",
    "PULocationID",
    "DOLocationID",
    "pickup_borough_model",
    "platform",
    "base_passenger_fare",
    "trip_miles",
    "tips",
    "tip_positive",
    "fare_zero_flag",
    "miles_zero_flag",
    "valid_for_primary_model",
    "sample_weight",
)

SCAN_COLUMNS = (
    "year",
    "month",
    "pickup_hour",
    "pickup_weekday",
    "PULocationID",
    "DOLocationID",
    "pickup_borough_model",
    "platform",
    "base_passenger_fare",
    "trip_miles",
    "tips",
    "tip_positive",
    "fare_zero_flag",
    "miles_zero_flag",
    "valid_for_primary_model",
    "sample_weight",
)

EXPECTED_MONTHS = tuple(
    f"{year}-{month:02d}" for year in range(2022, 2026) for month in range(1, 13)
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=500_000)
    return parser.parse_args()


def schema_signature(schema: pa.Schema, include_metadata: bool) -> str:
    """Hash one Arrow schema with or without file metadata."""
    selected = schema if include_metadata else schema.remove_metadata()
    return hashlib.sha256(str(selected).encode()).hexdigest()[:12]


def count_values(values: np.ndarray, counter: collections.Counter[str]) -> None:
    """Update a string counter without retaining batch values."""
    unique, counts = np.unique(values.astype(str), return_counts=True)
    counter.update(dict(zip(unique.tolist(), counts.astype(int).tolist(), strict=True)))


def finite_mask(values: np.ndarray) -> np.ndarray:
    """Return a finite-value mask for one numeric column."""
    return np.isfinite(values.astype(float, copy=False))


def compatible_logical_schemas(schemas: list[pa.Schema]) -> tuple[bool, dict[str, Any]]:
    """Allow only the known safe PULocationID int32/int64 storage difference."""
    if not schemas:
        return False, {"reason": "no schemas found"}

    reference = schemas[0]
    differences: list[dict[str, Any]] = []
    compatible = True

    for schema_index, schema in enumerate(schemas[1:], start=2):
        if schema.names != reference.names:
            compatible = False
            differences.append(
                {
                    "schema_index": schema_index,
                    "field": "__column_order__",
                    "reference": reference.names,
                    "observed": schema.names,
                    "allowed": False,
                }
            )
            continue

        for reference_field, observed_field in zip(reference, schema, strict=True):
            same_definition = (
                reference_field.type == observed_field.type
                and reference_field.nullable == observed_field.nullable
                and reference_field.metadata == observed_field.metadata
            )
            if same_definition:
                continue

            allowed = (
                reference_field.name == "PULocationID"
                and observed_field.name == "PULocationID"
                and {str(reference_field.type), str(observed_field.type)}
                <= {"int32", "int64"}
                and reference_field.nullable == observed_field.nullable
                and reference_field.metadata == observed_field.metadata
            )
            differences.append(
                {
                    "schema_index": schema_index,
                    "field": reference_field.name,
                    "reference_type": str(reference_field.type),
                    "observed_type": str(observed_field.type),
                    "reference_nullable": reference_field.nullable,
                    "observed_nullable": observed_field.nullable,
                    "allowed": allowed,
                }
            )
            compatible = compatible and allowed

    return compatible, {
        "policy": (
            "Schemas must otherwise match exactly; PULocationID may be int32 or "
            "int64 because valid TLC location identifiers are restricted to 1-265."
        ),
        "differences": differences,
    }


def audit_file(
    path: Path,
    batch_size: int,
    totals: collections.Counter[str],
    null_counts: collections.Counter[str],
    platform_counts: collections.Counter[str],
    borough_counts: collections.Counter[str],
) -> dict[str, Any]:
    """Stream one monthly file and return its reconciliation record."""
    match = re.search(r"(202[2-5])-(0[1-9]|1[0-2])", path.name)
    if match is None:
        raise ValueError(f"Cannot determine year-month from {path.name}")
    expected_year = int(match.group(1))
    expected_month = int(match.group(2))

    parquet_file = pq.ParquetFile(path)
    metadata_rows = parquet_file.metadata.num_rows
    scanned_rows = 0
    month_mismatch = 0

    for batch in parquet_file.iter_batches(
        columns=list(SCAN_COLUMNS), batch_size=batch_size
    ):
        frame = batch.to_pandas()
        rows = len(frame)
        scanned_rows += rows

        for column in SCAN_COLUMNS:
            null_counts[column] += int(frame[column].isna().sum())

        year = frame["year"].to_numpy()
        month = frame["month"].to_numpy()
        fare = frame["base_passenger_fare"].to_numpy(dtype=float)
        miles = frame["trip_miles"].to_numpy(dtype=float)
        tips = frame["tips"].to_numpy(dtype=float)
        tip_positive = frame["tip_positive"].to_numpy(dtype=bool)
        fare_zero = frame["fare_zero_flag"].to_numpy(dtype=bool)
        miles_zero = frame["miles_zero_flag"].to_numpy(dtype=bool)
        primary = frame["valid_for_primary_model"].to_numpy(dtype=bool)
        weights = frame["sample_weight"].to_numpy(dtype=float)

        finite_numeric = finite_mask(fare) & finite_mask(miles) & finite_mask(tips)
        derived_tip_positive = tips > 0
        derived_fare_zero = fare == 0
        derived_miles_zero = miles == 0
        derived_primary = finite_numeric & (fare > 0) & (miles > 0)

        totals["rows"] += rows
        totals["tips_positive"] += int(derived_tip_positive.sum())
        totals["tips_zero"] += int((tips == 0).sum())
        totals["tips_negative"] += int((tips < 0).sum())
        totals["fare_zero"] += int(derived_fare_zero.sum())
        totals["miles_zero"] += int(derived_miles_zero.sum())
        totals["fare_negative"] += int((fare < 0).sum())
        totals["miles_negative"] += int((miles < 0).sum())
        totals["nonfinite_numeric"] += int((~finite_numeric).sum())
        totals["primary_model_eligible"] += int(primary.sum())
        totals["group_b_primary_rows"] += int((primary & derived_tip_positive).sum())
        totals["tip_positive_flag_mismatch"] += int(
            (tip_positive != derived_tip_positive).sum()
        )
        totals["fare_zero_flag_mismatch"] += int((fare_zero != derived_fare_zero).sum())
        totals["miles_zero_flag_mismatch"] += int(
            (miles_zero != derived_miles_zero).sum()
        )
        totals["primary_flag_mismatch"] += int((primary != derived_primary).sum())
        totals["sample_weight_not_one"] += int((weights != 1.0).sum())
        totals["pickup_hour_outside_0_23"] += int(
            ((frame["pickup_hour"] < 0) | (frame["pickup_hour"] > 23)).sum()
        )
        totals["pickup_location_outside_1_265"] += int(
            ((frame["PULocationID"] < 1) | (frame["PULocationID"] > 265)).sum()
        )
        totals["dropoff_location_outside_1_265"] += int(
            ((frame["DOLocationID"] < 1) | (frame["DOLocationID"] > 265)).sum()
        )

        month_mismatch += int(
            ((year != expected_year) | (month != expected_month)).sum()
        )
        count_values(frame["platform"].to_numpy(), platform_counts)
        count_values(frame["pickup_borough_model"].to_numpy(), borough_counts)

    if scanned_rows != metadata_rows:
        raise ValueError(
            f"Row reconciliation failed for {path.name}: "
            f"{scanned_rows} scanned versus {metadata_rows} metadata"
        )
    totals["month_mismatch"] += month_mismatch
    return {
        "file": path.name,
        "year": expected_year,
        "month": expected_month,
        "metadata_rows": metadata_rows,
        "scanned_rows": scanned_rows,
        "row_groups": parquet_file.metadata.num_row_groups,
        "bytes": path.stat().st_size,
        "month_mismatch": month_mismatch,
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    files = sorted(args.input_dir.glob("model_full_*.parquet"))
    if len(files) != 48:
        raise ValueError(f"Expected 48 monthly Parquet files; found {len(files)}")

    months: list[str] = []
    metadata_schema_counts: collections.Counter[str] = collections.Counter()
    logical_schema_counts: collections.Counter[str] = collections.Counter()
    missing_columns: dict[str, list[str]] = {}
    schemas: dict[str, str] = {}
    logical_schemas: dict[str, pa.Schema] = {}

    for path in files:
        match = re.search(r"(202[2-5])-(0[1-9]|1[0-2])", path.name)
        if match is None:
            raise ValueError(f"Invalid monthly filename: {path.name}")
        months.append(f"{match.group(1)}-{match.group(2)}")
        schema = pq.ParquetFile(path).schema_arrow
        metadata_id = schema_signature(schema, include_metadata=True)
        logical_id = schema_signature(schema, include_metadata=False)
        metadata_schema_counts[metadata_id] += 1
        logical_schema_counts[logical_id] += 1
        schemas.setdefault(logical_id, str(schema.remove_metadata()))
        logical_schemas.setdefault(logical_id, schema.remove_metadata())
        missing = sorted(set(REQUIRED_COLUMNS) - set(schema.names))
        if missing:
            missing_columns[path.name] = missing

    if tuple(months) != EXPECTED_MONTHS:
        raise ValueError("Monthly manifest does not cover 2022-01 through 2025-12")

    totals: collections.Counter[str] = collections.Counter()
    null_counts: collections.Counter[str] = collections.Counter()
    platform_counts: collections.Counter[str] = collections.Counter()
    borough_counts: collections.Counter[str] = collections.Counter()
    file_records = [
        audit_file(
            path,
            args.batch_size,
            totals,
            null_counts,
            platform_counts,
            borough_counts,
        )
        for path in files
    ]

    expected = {
        "rows": 927_632_367,
        "primary_model_eligible": 927_013_004,
        "tips_positive": 180_550_299,
    }
    expected_count_matches = {
        key: totals[key] == value for key, value in expected.items()
    }
    schemas_compatible, schema_compatibility = compatible_logical_schemas(
        list(logical_schemas.values())
    )
    structural_checks = {
        "file_count_48": len(files) == 48,
        "month_manifest_complete": tuple(months) == EXPECTED_MONTHS,
        "logical_schemas_compatible": schemas_compatible,
        "required_columns_present": not missing_columns,
        "metadata_row_reconciliation": all(
            record["metadata_rows"] == record["scanned_rows"] for record in file_records
        ),
        "month_values_match_files": totals["month_mismatch"] == 0,
        "no_required_nulls": sum(null_counts.values()) == 0,
        "no_nonfinite_numeric": totals["nonfinite_numeric"] == 0,
        "no_negative_tips": totals["tips_negative"] == 0,
        "no_negative_fare": totals["fare_negative"] == 0,
        "no_negative_miles": totals["miles_negative"] == 0,
        "tip_flag_consistent": totals["tip_positive_flag_mismatch"] == 0,
        "zero_flags_consistent": (
            totals["fare_zero_flag_mismatch"] == 0
            and totals["miles_zero_flag_mismatch"] == 0
        ),
        "primary_flag_consistent": totals["primary_flag_mismatch"] == 0,
        "full_data_weight_is_one": totals["sample_weight_not_one"] == 0,
        "pickup_hours_valid": totals["pickup_hour_outside_0_23"] == 0,
        "pickup_locations_valid": totals["pickup_location_outside_1_265"] == 0,
        "dropoff_locations_valid": totals["dropoff_location_outside_1_265"] == 0,
        "platforms_supported": set(platform_counts) == {"Lyft", "Uber"},
    }
    passed = (
        all(structural_checks.values())
        and all(expected_count_matches.values())
        and len(file_records) == 48
    )

    report = {
        "status": "PASS" if passed else "FAIL",
        "input_directory_name": args.input_dir.name,
        "scope": "2022-01 through 2025-12",
        "file_count": len(files),
        "total_bytes": sum(record["bytes"] for record in file_records),
        "total_gib": sum(record["bytes"] for record in file_records) / (1024**3),
        "total_row_groups": sum(record["row_groups"] for record in file_records),
        "metadata_schema_counts": dict(metadata_schema_counts),
        "logical_schema_counts": dict(logical_schema_counts),
        "logical_schemas": schemas,
        "schema_compatibility": schema_compatibility,
        "missing_columns": missing_columns,
        "expected_counts": expected,
        "expected_count_matches": expected_count_matches,
        "counts": dict(totals),
        "null_counts": dict(null_counts),
        "platform_counts": dict(platform_counts),
        "borough_counts": dict(borough_counts),
        "structural_checks": structural_checks,
        "monthly_files": file_records,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
