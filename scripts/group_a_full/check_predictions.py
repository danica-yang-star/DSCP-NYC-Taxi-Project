import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


KEYS = ["source_file", "source_row", "tip_positive"]


def frames(path, batch_size, expected=False):
    columns = KEYS + ["is_test"] if expected else None
    last_row = -1
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_size, columns=columns, use_threads=False
    ):
        data = batch.to_pandas()
        if expected:
            data = data.loc[data["is_test"], KEYS]
        if data.empty:
            continue
        if data.isna().any().any():
            raise ValueError("Missing values in " + str(path))
        rows = data["source_row"].to_numpy()
        if rows[0] <= last_row or not (np.diff(rows) > 0).all():
            raise ValueError("Duplicate or out-of-order record IDs in " + str(path))
        last_row = int(rows[-1])
        if not expected:
            for name in ["baseline_probability", "full_probability"]:
                values = data[name].to_numpy()
                if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
                    raise ValueError("Invalid probabilities in " + str(path))
        yield data.reset_index(drop=True)


def compare(expected, actual):
    left, right = next(expected, None), next(actual, None)
    i, j, total, positive = 0, 0, 0, 0
    while left is not None and right is not None:
        n = min(len(left) - i, len(right) - j)
        for column in KEYS:
            if not np.array_equal(
                left[column].to_numpy()[i:i+n], right[column].to_numpy()[j:j+n]
            ):
                raise ValueError("Prediction records or labels differ: " + column)
        total += n
        positive += int(right["tip_positive"].iloc[j:j+n].sum())
        i += n
        j += n
        if i == len(left):
            left, i = next(expected, None), 0
        if j == len(right):
            right, j = next(actual, None), 0
    if left is not None or right is not None:
        raise ValueError("Missing or extra prediction rows")
    return total, positive


def check(root, batch_size, expected_months):
    split_path = root / "prepared/manifest.json"
    manifest = json.loads(split_path.read_text())
    if manifest.get("status") != "success":
        raise ValueError("Prepared data are incomplete")
    (root / "results/predictions_check.json").unlink(missing_ok=True)
    prediction_dir = root / "results/predictions"
    saved = json.loads((prediction_dir / "manifest.json").read_text())
    if saved["split_manifest_sha256"] != hashlib.sha256(split_path.read_bytes()).hexdigest():
        raise ValueError("Predictions use a different split")
    if saved["models_sha256"] != hashlib.sha256((root / "results/models.npz").read_bytes()).hexdigest():
        raise ValueError("Predictions use different models")
    filenames = [entry["file"] for entry in manifest["files"]]
    if len(filenames) != expected_months or len(set(filenames)) != expected_months:
        raise ValueError("Unexpected or duplicated month files")
    if sorted(path.name for path in prediction_dir.glob("*.parquet")) != sorted(filenames):
        raise ValueError("Missing or extra monthly prediction files")
    total, positive = 0, 0
    for entry in manifest["files"]:
        filename = entry["file"]
        n, p = compare(
            frames(root / "prepared" / filename, batch_size, expected=True),
            frames(prediction_dir / filename, batch_size)
        )
        if n != entry["test"] or p != entry["test_positive"]:
            raise ValueError("Monthly test counts differ: " + filename)
        total += n
        positive += p
        print(filename, "PASS", n, flush=True)
    if total != manifest["totals"]["test"] or positive != manifest["totals"]["test_positive"]:
        raise ValueError("Total test counts differ")
    report = {
        "status": "PASS", "rows": total, "positive": positive,
        "records_and_labels_match": True, "missing_values": 0,
        "valid_probabilities": True, "split_manifest_sha256": saved["split_manifest_sha256"],
        "models_sha256": saved["models_sha256"]
    }
    (root / "results/predictions_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=100000)
    parser.add_argument("--expected-months", type=int, default=48)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    check(args.root, args.batch_size, args.expected_months)
