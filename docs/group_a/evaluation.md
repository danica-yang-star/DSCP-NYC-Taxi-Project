# Group A held-out model evaluation

The evaluator and its results were recovered from the project HPC files
on 2026-12-08. They evaluate the baseline and full logistic
models on the same saved 185,402,600 test trips, including 36,106,542 positive
labels. No models were refitted during recovery.

## Results

[The original CSV](../../reports/group_a/full/model_evaluation.csv) retains the
full precision output and confusion matrices. Values rounded for the report:

| Metric | Baseline | Full |
|---|---:|---:|
| Approximate ROC-AUC | 0.5946 | 0.6240 |
| Brier score | 0.1548 | 0.1524 |
| Log loss | 0.4865 | 0.4782 |
| Accuracy at 0.50 | 80.40% | 80.44% |
| Precision at 0.50 | 34.89% | 35.00% |
| Recall at 0.50 | 0.74% | 0.53% |

The full model improves ranking and probability scores. Both models identify
fewer than 1% of tipped trips at the 0.50 cutoff. These are held-out trip
results from the existing seed-405 random split, not a future-year forecast.

## Computation

[The recovered script](../../scripts/group_a/full/evaluate_full.py), adapted to
accept input/output arguments, reads all
48 monthly prediction files in batches of 100,000 rows. It validates binary
labels and finite probabilities in [0, 1], then requires the exact saved total
and positive-label counts before writing results.

Brier score and log loss are accumulated across individual trips, not averaged
equally across months. Log loss clips probabilities to [1e-15, 1 - 1e-15].
The 0.50 decision rule uses probability >= 0.50.

ROC-AUC pools positive and negative counts in 10,000 equal-width probability
bins across all months. Scores within a bin are treated as tied. This is a
global approximate AUC, not an average of monthly AUCs or exact ranking of the
original continuous probabilities.

## Recovered run evidence

- Original script: `evaluate_full.py`.
- Original result: `results/model_evaluation.csv`.
- Job: `114548`, state `COMPLETED`, exit code `0:0`.
- Recorded run: 2026-11-30 04:31:41 to 04:32:08; elapsed 27 seconds.
  These timestamps are preserved as returned by the cluster, without assigning
  a timezone that the output did not specify.
- Allocated CPUs: 1; requested memory: 2G.
- [Original stdout](../../reports/group_a/full/logs/evaluate_full_114548.out)
  records every month and the final verified counts.
- [Recovered sacct output](../../reports/group_a/full/logs/evaluate_full_114548_sacct.txt)
  records the job and batch step, with the User column omitted. The batch
  MaxRSS is 3380K; this record alone
  does not establish the Python evaluator's peak memory.
- `evaluate_full_114548.err` was absent at recovery. No replacement or empty
  error log was fabricated.
- The original environment snapshot contains machine-local package URLs and
  is not published. Install with `requirements-group-a.txt`.

All four original SHA-256 values from the read-only HPC extraction were
verified locally. The published stdout retains its original bytes. The CSV retains all original
numeric text and fields; the GitHub web editor normalized CRLF line endings to LF. The published script replaces the two
fixed paths with required arguments, creates the output parent directory and
refuses to overwrite an existing CSV. Metric calculations, the 48-month scan,
batch size and expected population counts are unchanged.
[The recovery manifest](../../reports/group_a/full/evaluation_recovery.json)
records the original checksums, published-file checksums, adaptations, missing
error file and verification limits. The sacct file is a captured accounting
query, not an original on-disk log.

## Verify locally

```bash
python -m pytest -q tests/group_a/test_recovered_evaluation.py
```

Recovery verification: 10 tests passed on Python 3.12. This is a local synthetic
and artifact check, not a new full-data HPC run.

Tests reconcile the archived counts with the saved split and prediction-check
manifests, recalculate accuracy/precision/recall from confusion counts, check
the report's rounding, verify all recovered file hashes and all 48 log months,
and compare the recovered calculation on synthetic Parquet fixtures against
direct pairwise AUC and full-array probability-score calculations. Fixtures
include unequal monthly sizes, multiple batches, ties, probability endpoints
and invalid inputs. An additional check verifies that existing output is preserved.

Fixture paths use the public CLI; only batch size and expected counts are
substituted in memory for testing. Full-population
AUC, Brier and log loss were not recomputed during recovery because the
row-level predictions were not available in the recovery environment.

## Reproduce on HPC without overwriting the original output

The recovered run used saved monthly test predictions and a fixed output path.
The public script accepts explicit paths so it can be used from any checkout.
It requires readable `2022-01.parquet` through `2025-12.parquet` predictions
and a new output file. From the repository root on HPC, activate the environment
installed with `requirements-group-a.txt` and set the path below:

```bash
export GROUP_A_PREDICTIONS_DIR=/path/to/full_run/results/predictions
evaluation_dir="$(mktemp -d ./evaluation_check.XXXXXX)"
srun --partition=short --cpus-per-task=1 --mem=2G --time=00:30:00 \
  python scripts/group_a/full/evaluate_full.py \
  --predictions-dir "$GROUP_A_PREDICTIONS_DIR" \
  --output "$evaluation_dir/model_evaluation.csv"
```

This is a reproduction command, not a recovered submission command for job
114548. It reuses the saved test predictions and does not clean, split, fit or
regenerate them.
