> Historical HPC installation notes: steps 1–2 describe completed runs. For the integrated checkout, install from the root README and use current script paths directly; the old conversation archive is not needed.

# Group A: full-data workflow

The completed HPC run and teammate entry point are documented in
[group_a_full_handoff.md](group_a_full_handoff.md). The commands below describe
the workflow; do not rerun them over the completed shared outputs.

This version uses every eligible trip from January 2022 through December 2025.
The earlier `scripts/group_a/sample/*.py`, `reports/group_a/sample/`, and Group A running instructions describe
the 0.5% sample analysis. They are preserved and are not full-data results.

## Scope and implementation

- Shared cleaning rules are unchanged. `scripts/group_a/full/clean_month.py`
  comes from `youming/shared-monthly-cleaning`, Git blob
  `70436403ab9e59eaa6a7ea233fa8969dc9482e2f`. Its entry point additionally limits
  Arrow threads to one and fails if row counts do not reconcile. The optional
  `--include-dropoff` switch reads and retains nullable `DOLocationID`; it does
  not add drop-off missingness to the original validity rules.
- `--sample-fraction 1` saves all shared-valid rows, including zero-fare/miles
  flags. Group A then retains `valid_for_primary_model == True` and both tip classes.
- The baseline/full formulas, reference groups, fare divided by 10, and miles
  divided by 5 are unchanged from `group_a_plan.md`.
- All eligible rows are assigned to training or testing. The split is globally
  stratified by `tip_positive`: each response class contributes `round(0.2*N)`
  test rows. Seed 405 is fixed. Two scans and random batch quotas avoid a giant
  index array; this does not add month stratification. The new split is not the
  old sample split. Its batch size and method are recorded in its manifest.
- `prepared/YYYY-MM.parquet` stores the model variables, `source_file`,
  `source_row`, and `is_test`. `source_row` is the zero-based physical position
  before filtering in the NEW full monthly file. Both models and both teammates
  must use these same files. Keep this completed data version unchanged.
- Fitting maximizes one ordinary, unpenalized logistic likelihood over all
  training records. It accumulates the score and information matrix in batches
  and uses Newton updates. Standard errors use the inverse information matrix.
  This is new numerical code, not an unchanged classroom example. It is checked
  against statsmodels in `group_a_full_validation.md`. No monthly coefficient
  averaging, SGD, regularization, or resampling is used.
- Test records are used for prediction, checks and held-out evaluation, not fitting or tuning.

## Files

| Script | Purpose |
|---|---|
| `clean_month.sbatch` | Submit all 48 full months, two at a time; retain DOLocationID and replace matching full_v1 outputs |
| `clean_month.py` | Existing shared cleaning implementation |
| `prepare_data.py` | Check all clean files, then create the fixed global split |
| `model.py` | Fixed variable encoding and batch logistic MLE |
| `fit_models.py` | Fit both models and export coefficients, SEs, p-values, ORs and CIs |
| `predict.py` | Export both probabilities for every held-out record, by month |
| `check_predictions.py` | Check record identities, labels, counts and probability validity |
| `evaluate_full.py` | Recovered original evaluator: pooled binned AUC, probability scores and threshold metrics; see [evaluation.md](evaluation.md) |
| `run.sh` | Small shell wrapper using the existing Python environment |

No new Python packages are needed on HPC. Use the existing `.venv-a` environment.
Code and instructions belong in Git; large data and prediction files stay outside
the repository.

## 1. Install the current full_v1 update

The user requested all 48 months in one submission and replacement of the
existing full_v1 outputs. The earlier one-month check has already succeeded
(job 114305_1: 14,732,564 shared-valid rows, 14,723,577 primary-eligible rows,
38 seconds total job time and about 450 MiB peak Python RSS). No second pilot
is required for this update. No whole array is currently running according to
the user's last clarification; do not launch duplicate jobs for the same months.

Download `group_a_full_update.tar.gz` from the conversation to Mac Downloads.
In a Mac Terminal window, upload it:

```bash
scp -J xyang666@public04.stat.wisc.edu ~/Downloads/group_a_full_update.tar.gz \
  xyang666@slurm-submit-00.cs.wisc.edu:/workspace/xyang666/nyc_tipping_A/
```

In the existing HPC session:

```bash
cd /workspace/xyang666/nyc_tipping_A/repo
tar -xzf ../group_a_full_update.tar.gz
rm -f scripts/group_a/full/clean_month_dropoff.sbatch docs/group_a_dropoff_column.md
mkdir -p ../full_v1/logs
```

The archive replaces only the cleaner, its existing Slurm script and this
running document. It works whether or not the earlier drop-off patch was
applied. The two removed files are the superseded full_v2 entry point and its
instructions. Existing sample files and full_v1 data are not deleted by
installation. The earlier full workflow files must already be installed.

All output is under `/workspace/xyang666/nyc_tipping_A/full_v1`.
The teammate's `/workspace/yli2955/.../v1` is only a historical sample source;
these scripts never write there. Downloading public TLC files and writing to
your writable workspace does not require sudo or your teammate's write access.

Observed on the user's HPC on November 29: own directory writable; shared
filesystem about 3.9 TB free; `short` time limit 4 days; node memory 126735 MB.
Shared free space is not proof of a personal quota. `quota` is unavailable;
do not install it with sudo. The first full month used about 126 MiB before adding DOLocationID. Shared
free space is not proof of a personal quota; investigate any quota errors.

## 2. Submit all 48 full months

```bash
sbatch --array=1-48%2 scripts/group_a/full/clean_month.sbatch
squeue -u xyang666
```

All months from January 2022 through December 2025 are submitted together,
with at most two tasks running concurrently. Each task retains DOLocationID
and passes `--sample-fraction 1 --include-dropoff --force`. It writes to the
existing full_v1/clean, full_v1/audits and full_v1/summaries directories,
replacing same-month files rather than creating full_v2. Temporary raw files
are removed when the task exits. A replacement Parquet is written to a
temporary file before replacing the old output.

The current dataset has not yet been split or fitted. Finish the whole array
before preparing or analysing these files: during replacement, old and new
months may temporarily coexist. After completion require `COMPLETED`, exit
code `0:0`, `status: PASS`, `sample_fraction: 1`, `dropoff_column_saved: true`,
and `sample_rows == shared_valid_rows` for every month. New job-specific logs
are kept for resource reporting; these are small, not duplicate datasets.

Replace JOB_ID with the new array ID when checking:

```bash
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS
du -sh ../full_v1/clean
```

Compare the new cleaner totals to the historical full audit: 927,632,367
shared-valid and 927,013,004 primary-eligible rows. Investigate discrepancies
rather than forcing old counts. DOLocationID is retained in the clean files;
the model-ready table still includes only the agreed model variables.

## 3. Audit the full files and save the split

```bash
sbatch --partition=short --cpus-per-task=1 --mem=2G --time=04:00:00 \
  --output=../full_v1/logs/prepare_%j.out --error=../full_v1/logs/prepare_%j.err \
  scripts/group_a/full/run.sh prepare_data
```

Proceed only after successful completion and
`../full_v1/prepared/manifest.json` with `status: success`. It records all monthly
and overall counts. A prepared directory without that manifest is incomplete.
Use the default full_v1 root for the commands below; if a previous session
set GROUP_A_FULL_ROOT to full_v2, unset that variable first.
The script refuses to overwrite a saved split. Do not regenerate it during model
comparison. With default arguments, a missing month or a 0.5% input audit fails.

## 4. Fit the two models

```bash
sbatch --partition=short --ntasks=1 --cpus-per-task=16 --mem-per-cpu=1G --time=2-00:00:00 \
  --output=../full_v1/logs/models_%j.out --error=../full_v1/logs/models_%j.err \
  scripts/group_a/full/run.sh fit_models
```

Job 114469 completed both full-data fits in 03:35:54, with 16 allocated CPUs
and batch MaxRSS 665424K. The two-day request is a limit, not an expected
runtime. Memory use is bounded by batch size. Each iteration scans all training records. Check
convergence and `nobs` against the manifest before prediction. A failure does
not publish a successful fit summary. Model outputs are not silently replaced.

## 5. Export and check all test predictions

After a successful fit:

```bash
sbatch --partition=short --ntasks=1 --cpus-per-task=2 --mem-per-cpu=2G --time=04:00:00 \
  --output=../full_v1/logs/predict_%j.out --error=../full_v1/logs/predict_%j.err \
  scripts/group_a/full/run.sh predict
```

After successful prediction:

```bash
sbatch --partition=short --ntasks=1 --cpus-per-task=1 --mem=2G --time=04:00:00 \
  --output=../full_v1/logs/check_%j.out --error=../full_v1/logs/check_%j.err \
  scripts/group_a/full/run.sh check_predictions
```

Read `../full_v1/results/predictions_check.json`; it must say `PASS` and match
the saved test counts. Checks raise errors on failure, so Slurm completion can
be used for sequencing. Review output and resource logs after every stage;
do not launch downstream jobs while an upstream stage is still running.

## 6. Evaluate the saved test predictions

The follow-up evaluation completed as Slurm job 114548. Its recovered standalone
script, adapted to accept input/output arguments, is now `scripts/group_a/full/evaluate_full.py`, with archived results in
`reports/group_a/full/model_evaluation.csv`. It uses the existing prediction
files and does not refit either model. Follow [evaluation.md](evaluation.md)
for its input/output arguments and a fresh output directory; the `run.sh` stage wrapper
is not used for this historical evaluator.

## Final outputs and handoff

- `results/baseline_coefficients.csv`, `results/full_coefficients.csv`:
  same statistical columns as the earlier sample result tables.
- `results/models.npz`, `results/fit_summary.json`: small model arrays and fitting
  metadata tied to the prepared split manifest.
- `results/predictions/YYYY-MM.parquet`: `source_file`, `source_row`,
  `tip_positive`, `baseline_probability`, `full_probability`.
- `results/predictions/manifest.json`, `results/predictions_check.json`:
  completeness and validation results.
- `prepared/manifest.json`: the common split and its counts.

The teammate's metrics/plots must read prediction files incrementally too;
concatenating approximately 185 million test rows can exhaust memory. Exact
ranking metrics such as AUC need an appropriate large-data calculation, not
an unannounced average of monthly AUCs. The recovered evaluator pools 10,000
probability-bin counts over all months, as documented in [evaluation.md](evaluation.md).

Keep old sample outputs labelled as sample results. Copy the small new tables,
manifests and actual resource summaries into a separate report directory in
the repository when the full HPC run succeeds, then commit and push them.
Do not report local validation measurements as full-data HPC measurements.

Course HPC instructions: https://pages.stat.wisc.edu/~jgillett/DSCP/HPC/
