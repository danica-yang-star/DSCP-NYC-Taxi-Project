"""Recovered evaluation with portable input/output arguments; see evaluation.md."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description="Evaluate saved Group A test predictions.")
parser.add_argument("--predictions-dir", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True, help="New CSV path; must not exist.")
args = parser.parse_args()
folder = args.predictions_dir
output = args.output
if output.exists():
    raise FileExistsError(f"Output already exists: {output}")
models = ["baseline", "full"]
columns = ["tip_positive"] + [f"{model}_probability" for model in models]
bins = 10_000
hist = np.zeros((2, 2, bins), dtype=np.int64)
confusion = np.zeros((2, 2, 2), dtype=np.int64)
brier = np.zeros(2)
log_loss = np.zeros(2)
total = positives = 0

for year in range(2022, 2026):
    for month in range(1, 13):
        path = folder / f"{year}-{month:02d}.parquet"

        for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=columns):
            label = batch.column(batch.schema.get_field_index("tip_positive"))
            y = label.to_numpy(zero_copy_only=False)
            if label.null_count or not np.isin(y, [0, 1]).all():
                raise ValueError(f"Invalid labels in {path}")
            y = y.astype(np.int64)
            total += len(y)
            positives += int(y.sum())

            for i, model in enumerate(models):
                column = batch.schema.get_field_index(f"{model}_probability")
                p = batch.column(column).to_numpy(zero_copy_only=False)
                if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
                    raise ValueError(f"Invalid {model} probability in {path}")

                score_bin = np.minimum((p * bins).astype(np.int64), bins - 1)
                hist[i] += np.bincount(y * bins + score_bin, minlength=2 * bins).reshape(2, bins)
                confusion[i] += np.bincount(y * 2 + (p >= 0.5), minlength=4).reshape(2, 2)
                brier[i] += np.square(p - y).sum()
                q = np.clip(p, 1e-15, 1 - 1e-15)
                log_loss[i] -= (y * np.log(q) + (1 - y) * np.log1p(-q)).sum()

        print(f"Finished {year}-{month:02d}", flush=True)

if (total, positives) != (185_402_600, 36_106_542):
    raise ValueError(f"Unexpected test counts: {total:,} rows, {positives:,} positive labels")

output.parent.mkdir(parents=True, exist_ok=True)
with output.open("x", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["model", "test_rows", "positive_labels", "roc_auc_binned",
                     "brier", "log_loss", "tn", "fp", "fn", "tp",
                     "accuracy", "precision", "recall"])
    for i, model in enumerate(models):
        neg, pos = hist[i]
        auc = np.dot(pos, np.cumsum(neg) - 0.5 * neg) / (positives * (total - positives))
        tn, fp, fn, tp = confusion[i].ravel()
        precision = tp / (tp + fp) if tp + fp else ""
        writer.writerow([model, total, positives, auc, brier[i] / total,
                         log_loss[i] / total, tn, fp, fn, tp,
                         (tn + tp) / total, precision, tp / positives])

print(f"Verified {total:,} test rows and {positives:,} positive labels.")
print(f"Saved {output}")
