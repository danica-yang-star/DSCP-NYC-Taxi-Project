import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit

from model import build_matrix, term_names


def predict(root, batch_size, expected_months):
    manifest_path = root / "prepared/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "success":
        raise ValueError("Prepared data are incomplete")
    split_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    fit = json.loads((root / "results/fit_summary.json").read_text())
    if fit["manifest_sha256"] != split_hash:
        raise ValueError("Models and prepared data use different splits")
    if len(manifest["files"]) != expected_months:
        raise ValueError("Unexpected number of prepared monthly files")

    model_path = root / "results/models.npz"
    with np.load(model_path, allow_pickle=False) as saved:
        if str(saved["manifest_sha256"].item()) != split_hash:
            raise ValueError("Saved model arrays use a different split")
        parameters = {}
        for name, full in [("baseline", False), ("full", True)]:
            if saved[name + "_terms"].tolist() != term_names(full):
                raise ValueError("Model term order does not match: " + name)
            parameters[name] = saved[name + "_params"].copy()
        if int(saved["nobs"]) != manifest["totals"]["train"]:
            raise ValueError("Training count does not match the saved split")

    output_dir = root / "results/predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError("Prediction directory must be empty: " + str(output_dir))
    schema = pa.schema([
        ("source_file", pa.string()), ("source_row", pa.int64()),
        ("tip_positive", pa.int8()),
        ("baseline_probability", pa.float64()), ("full_probability", pa.float64())
    ])
    counts = []
    for entry in manifest["files"]:
        filename = entry["file"]
        output_path = output_dir / filename
        temporary = output_path.with_suffix(".tmp.parquet")
        n, positive = 0, 0
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for batch in pq.ParquetFile(root / "prepared" / filename).iter_batches(
                batch_size=batch_size, use_threads=False
            ):
                data = batch.to_pandas()
                data = data.loc[data["is_test"]].copy()
                if data.empty:
                    continue
                output = data[["source_file", "source_row", "tip_positive"]].copy()
                output["tip_positive"] = output["tip_positive"].astype("int8")
                for name, full in [("baseline", False), ("full", True)]:
                    eta = build_matrix(data, full) @ parameters[name]
                    if not np.isfinite(eta).all():
                        raise ValueError("Nonfinite linear predictor")
                    probability = expit(eta)
                    if not np.isfinite(probability).all():
                        raise ValueError("Nonfinite predicted probability")
                    output[name + "_probability"] = probability
                writer.write_table(pa.Table.from_pandas(output, schema=schema, preserve_index=False))
                n += len(output)
                positive += int(output["tip_positive"].sum())
        if n != entry["test"] or positive != entry["test_positive"]:
            raise ValueError("Test counts differ: " + filename)
        temporary.replace(output_path)
        counts.append({"file": filename, "rows": n, "positive": positive})
        print(filename, "test rows:", n, flush=True)

    report = {
        "split_manifest_sha256": split_hash,
        "models_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "files": counts,
        "rows": sum(entry["rows"] for entry in counts),
        "positive": sum(entry["positive"] for entry in counts)
    }
    if report["rows"] != manifest["totals"]["test"]:
        raise ValueError("Total test count differs")
    (output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Saved all test predictions:", report["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=100000)
    parser.add_argument("--expected-months", type=int, default=48)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    predict(args.root, args.batch_size, args.expected_months)
