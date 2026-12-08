"""Audit full monthly data and save one global, stratified train/test split."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SEED = 405
TEST_FRACTION = 0.2
MODEL_COLUMNS = [
    "tip_positive", "base_passenger_fare", "trip_miles", "platform",
    "pickup_borough_model", "pickup_hour", "pickup_weekday", "year", "month",
]
READ_COLUMNS = MODEL_COLUMNS + ["tips", "valid_for_primary_model"]
OUTPUT_SCHEMA = pa.schema([
    ("tip_positive", pa.bool_()),
    ("base_passenger_fare", pa.float64()),
    ("trip_miles", pa.float64()),
    ("platform", pa.string()),
    ("pickup_borough_model", pa.string()),
    ("pickup_hour", pa.int64()),
    ("pickup_weekday", pa.string()),
    ("year", pa.int64()),
    ("month", pa.int64()),
    ("source_file", pa.string()),
    ("source_row", pa.int64()),
    ("is_test", pa.bool_()),
])
ALLOWED = {
    "platform": ["Uber", "Lyft"],
    "pickup_borough_model": [
        "Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island",
        "Other/Unknown",
    ],
    "pickup_hour": list(range(24)),
    "pickup_weekday": [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
        "Sunday",
    ],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonnegative_int(value, name):
    require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{name} must be a nonnegative integer",
    )
    return value


def discover_files(root, expected_months):
    files = sorted((root / "clean").glob("model_full_*.parquet"))
    require(len(files) == expected_months,
            f"Expected {expected_months} full monthly files; found {len(files)}")
    result = []
    for path in files:
        match = re.fullmatch(r"model_full_(\d{4})-(\d{2})\.parquet", path.name)
        require(match is not None, f"Unexpected source filename: {path.name}")
        year, month = map(int, match.groups())
        require(2022 <= year <= 2025 and 1 <= month <= 12,
                f"Source is outside January 2022--December 2025: {path.name}")
        result.append((path, year, month))
    if expected_months == 48:
        expected = [(y, m) for y in range(2022, 2026) for m in range(1, 13)]
        require([(y, m) for _, y, m in result] == expected,
                "Full data must cover every month from 2022-01 through 2025-12")
    return result


def audit_month(root, path, year, month, batch_size):
    audit_path = root / "audits" / f"cleaning_audit_{year}-{month:02d}.json"
    audit = json.loads(audit_path.read_text())
    counts = audit["counts"]
    required_counts = [
        "raw_rows", "shared_valid_rows", "sample_rows",
        "primary_model_eligible_rows", "shared_positive_tip_rows",
    ]
    for name in required_counts:
        nonnegative_int(counts[name], f"{audit_path.name}: counts.{name}")
    raw_rows = nonnegative_int(audit["input_metadata_rows"], "input_metadata_rows")
    rejected = nonnegative_int(audit["rejected_total"], "rejected_total")
    require(audit["status"] == "PASS" and audit["row_reconciliation_pass"] is True,
            f"Cleaner audit did not pass: {audit_path.name}")
    require(audit["sample_fraction"] == 1,
            f"Not full data: {audit_path.name} has sample_fraction != 1")
    require((audit["year"], audit["month"]) == (year, month),
            f"Wrong year/month in {audit_path.name}")
    require(raw_rows == counts["raw_rows"],
            f"Raw metadata and audit counts differ: {audit_path.name}")
    require(raw_rows == rejected + counts["shared_valid_rows"],
            f"Raw/rejected/shared counts do not reconcile: {audit_path.name}")

    stat_before = path.stat()
    parquet = pq.ParquetFile(path)
    require(set(READ_COLUMNS).issubset(parquet.schema_arrow.names),
            f"Required columns are missing: {path.name}")
    for name in ["tip_positive", "valid_for_primary_model"]:
        require(pa.types.is_boolean(parquet.schema_arrow.field(name).type),
                f"{path.name}: {name} must have Boolean type")
    require(
        parquet.metadata.num_rows == counts["sample_rows"] == counts["shared_valid_rows"],
        f"Full output row count differs from the cleaner audit: {path.name}",
    )
    if "sample_output_bytes" in audit:
        require(audit["sample_output_bytes"] == stat_before.st_size,
                f"Full output size differs from the cleaner audit: {path.name}")
    if "sample_output" in audit:
        require(Path(audit["sample_output"]).name == path.name,
                f"Audit describes another output file: {audit_path.name}")

    shared_rows = eligible_rows = positive_rows = shared_positive_rows = 0
    for batch in parquet.iter_batches(
        batch_size=batch_size, columns=READ_COLUMNS, use_threads=False,
    ):
        frame = batch.to_pandas(use_threads=False)
        require(not frame[READ_COLUMNS].isna().any().any(),
                f"Missing values in {path.name}, starting at row {shared_rows}")
        numeric = frame[["tips", "base_passenger_fare", "trip_miles"]].to_numpy()
        require(np.isfinite(numeric).all() and (numeric >= 0).all(),
                f"Nonfinite or negative numeric values in {path.name}")
        require(((frame["year"] == year) & (frame["month"] == month)).all(),
                f"File-month mismatch in {path.name}")
        for name, values in ALLOWED.items():
            require(frame[name].isin(values).all(),
                    f"Unexpected category in {path.name}: {name}")
        require((frame["tip_positive"] == (frame["tips"] > 0)).all(),
                f"Tip labels disagree with tips > 0 in {path.name}")
        valid = (frame["base_passenger_fare"] > 0) & (frame["trip_miles"] > 0)
        require((frame["valid_for_primary_model"] == valid).all(),
                f"Primary-model flags disagree with fare/miles in {path.name}")
        shared_rows += len(frame)
        shared_positive_rows += int(frame["tip_positive"].sum())
        eligible_rows += int(valid.sum())
        positive_rows += int(frame.loc[valid, "tip_positive"].sum())

    require(shared_rows == parquet.metadata.num_rows,
            f"Not all source rows were read: {path.name}")
    require(eligible_rows == counts["primary_model_eligible_rows"],
            f"Eligible count differs from cleaner audit: {path.name}")
    require(shared_positive_rows == counts["shared_positive_tip_rows"],
            f"Positive count differs from cleaner audit: {path.name}")
    stat_after = path.stat()
    require((stat_before.st_size, stat_before.st_mtime_ns) ==
            (stat_after.st_size, stat_after.st_mtime_ns),
            f"Source changed while auditing: {path.name}")
    print(f"Audited {year}-{month:02d}: shared={shared_rows:,}, "
          f"eligible={eligible_rows:,}, positive={positive_rows:,}", flush=True)
    return {
        "path": path, "year": year, "month": month,
        "source_rows": shared_rows, "source_size_bytes": stat_after.st_size,
        "source_mtime_ns": stat_after.st_mtime_ns,
        "rows": eligible_rows, "positive": positive_rows,
    }


def select_test_rows(labels, remaining, test_remaining, rng):
    """Select an exact global stratified sample, without storing global indices."""
    is_test = np.zeros(len(labels), dtype=bool)
    for label in [0, 1]:
        positions = np.flatnonzero(labels == bool(label))
        count = len(positions)
        require(count <= remaining[label], "Response counts changed between passes")
        if count == 0:
            continue
        if count == remaining[label]:
            take = test_remaining[label]
        elif test_remaining[label] == 0:
            take = 0
        else:
            # Random chunk quotas preserve uniform sampling within each response
            # class. Fixed 20% quotas per month would add a new stratification.
            take = int(rng.hypergeometric(
                count, remaining[label] - count, test_remaining[label],
            ))
        if take:
            chosen = rng.choice(positions, size=take, replace=False)
            is_test[chosen] = True
        remaining[label] -= count
        test_remaining[label] -= take
        require(0 <= test_remaining[label] <= remaining[label],
                "Invalid remaining test quota")
    return is_test


def prepare_month(info, prepared, batch_size, remaining, test_remaining, rng):
    path = info["path"]
    stat = path.stat()
    require((stat.st_size, stat.st_mtime_ns) ==
            (info["source_size_bytes"], info["source_mtime_ns"]),
            f"Source changed after its audit: {path.name}")
    filename = f"{info['year']}-{info['month']:02d}.parquet"
    output = prepared / filename
    temporary = prepared / f"{filename}.tmp"
    require(not output.exists() and not temporary.exists(),
            f"Refusing to overwrite prepared data: {output}")
    rows = positive = test = test_positive = offset = 0
    parquet = pq.ParquetFile(path)
    try:
        with temporary.open("xb") as sink:
            with pq.ParquetWriter(sink, OUTPUT_SCHEMA, compression="zstd") as writer:
                for batch in parquet.iter_batches(
                    batch_size=batch_size,
                    columns=MODEL_COLUMNS + ["valid_for_primary_model"],
                    use_threads=False,
                ):
                    frame = batch.to_pandas(use_threads=False)
                    valid = frame["valid_for_primary_model"].to_numpy(dtype=bool)
                    # The offset counts every source row, including ineligible rows.
                    source_rows = offset + np.flatnonzero(valid)
                    offset += len(frame)
                    selected = frame.loc[valid, MODEL_COLUMNS].copy()
                    if selected.empty:
                        continue
                    labels = selected["tip_positive"].to_numpy(dtype=bool)
                    flags = select_test_rows(labels, remaining, test_remaining, rng)
                    selected["source_file"] = path.name
                    selected["source_row"] = source_rows
                    selected["is_test"] = flags
                    writer.write_table(pa.Table.from_pandas(
                        selected, schema=OUTPUT_SCHEMA, preserve_index=False,
                    ))
                    rows += len(selected)
                    positive += int(labels.sum())
                    test += int(flags.sum())
                    test_positive += int((flags & labels).sum())
        require(offset == info["source_rows"] and rows == info["rows"] and
                positive == info["positive"],
                f"Source counts changed between passes: {path.name}")
        stat = path.stat()
        require((stat.st_size, stat.st_mtime_ns) ==
                (info["source_size_bytes"], info["source_mtime_ns"]),
                f"Source changed while preparing: {path.name}")
        require(pq.ParquetFile(temporary).metadata.num_rows == rows,
                f"Prepared output row count is incorrect: {filename}")
        temporary.rename(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print(f"Prepared {filename}: train={rows - test:,}, test={test:,}", flush=True)
    return {
        "file": filename, "rows": rows, "train": rows - test, "test": test,
        "positive": positive, "train_positive": positive - test_positive,
        "test_positive": test_positive, "source_file": path.name,
        "source_rows": info["source_rows"],
        "source_size_bytes": info["source_size_bytes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--expected-months", type=int, default=48)
    args = parser.parse_args()
    require(args.batch_size > 0, "batch-size must be positive")
    require(1 <= args.expected_months <= 48, "expected-months must be between 1 and 48")
    root = args.root.resolve()
    prepared = root / "prepared"
    if prepared.exists() and any(prepared.iterdir()):
        raise FileExistsError(
            f"Refusing to replace {prepared}. Use a new root; an existing split "
            "must not be overwritten. A directory without manifest.json is incomplete."
        )

    inputs = discover_files(root, args.expected_months)
    audited = [audit_month(root, path, year, month, args.batch_size)
               for path, year, month in inputs]
    total_rows = sum(info["rows"] for info in audited)
    total_positive = sum(info["positive"] for info in audited)
    require(total_rows > 0, "There are no primary-model-eligible records")
    class_counts = [total_rows - total_positive, total_positive]
    # NumPy's hypergeometric generator supports the current full data population;
    # reject larger classes explicitly instead of silently changing the split.
    require(max(class_counts) < 1_000_000_000,
            "A response class is too large for this hypergeometric implementation")
    test_quotas = [int(round(TEST_FRACTION * n)) for n in class_counts]
    remaining = class_counts.copy()
    test_remaining = test_quotas.copy()
    rng = np.random.default_rng(SEED)
    prepared.mkdir(parents=True, exist_ok=True)
    files = [prepare_month(info, prepared, args.batch_size, remaining, test_remaining, rng)
             for info in audited]
    require(remaining == [0, 0] and test_remaining == [0, 0],
            "Global split quotas were not satisfied")
    keys = ["rows", "train", "test", "positive", "train_positive", "test_positive"]
    totals = {name: sum(item[name] for item in files) for name in keys}
    require(totals["rows"] == total_rows and totals["positive"] == total_positive and
            totals["test"] == sum(test_quotas) and
            totals["test_positive"] == test_quotas[1],
            "Final split totals are inconsistent")
    manifest = {
        "status": "success", "files": files, "totals": totals,
        "seed": SEED, "test_fraction": TEST_FRACTION,
        "expected_months": args.expected_months, "batch_size": args.batch_size,
        "split_method": "global-response-stratified hypergeometric chunk quotas",
        "source_row_definition": "zero-based position in the unfiltered full monthly file",
    }
    temporary = prepared / "manifest.json.tmp"
    with temporary.open("x") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    temporary.rename(prepared / "manifest.json")
    print("Completed:", json.dumps(totals), flush=True)
    print("Saved:", prepared / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
