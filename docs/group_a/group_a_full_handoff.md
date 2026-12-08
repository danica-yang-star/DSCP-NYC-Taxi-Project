> Integrated checkout: use the root README for current paths. The branch and HPC run records below identify the original analysis.

# Group A Full-Data Analysis Handoff

This analysis covers **January 2022 through December 2025, a total of 48 months**. Both models have been fitted, predictions for the entire test set are complete, and record-level prediction checks returned PASS.

## 1. Start Here

- Branch: [`xingyou/group-a-full-data`](https://github.com/danica-yang-star/DSCP-NYC-Taxi-Project/tree/xingyou/group-a-full-data).
- Full-data code: [`scripts/group_a/full/`](../../scripts/group_a/full). Earlier top-level scripts such as `scripts/group_a/sample/fit_models.py` and older results in `reports/` belong to the previous 0.5% sample analysis.
- Small result files and run records: [`reports/group_a/full/`](../../reports/group_a/full).
- HPC repository: `/workspace/xyang666/nyc_tipping_A/repo`.
- HPC data root: `/workspace/xyang666/nyc_tipping_A/full_v1`.
- Python: `/workspace/xyang666/nyc_tipping_A/.venv-a/bin/python`.

To create a new working copy:

```bash
git clone \
  git@github.com:danica-yang-star/DSCP-NYC-Taxi-Project.git
```

For an existing clone, save uncommitted changes before fetching and switching branches. Preserve other teammates' work. The push output and GitHub history identify the exact commit. `reports/group_a/full/code_sha256.txt` records checksums of the collected scripts.

## 2. Materials for the Agreed Division of Work

| Teammate's responsibility | Materials provided |
|---|---|
| Confirm the analysis population and review data checks | All 48 `cleaning_audits/` files, `split_manifest.json`, and cleaning/preparation scripts |
| Specify variables, coding, and reference categories | Section 4 and `model.py`; both models' variable sets are fixed |
| Produce descriptive analyses and plots | HPC `prepared/` contains all eligible Group A records; use `clean/` filtered by `valid_for_primary_model` when tip amounts or pickup/drop-off location IDs are needed |
| Define and share the training/test split | Saved `prepared/` files and `split_manifest.json`; use `is_test` rather than generate another split |
| Specify baseline and full model predictors | Section 4 and `model.py`; no interactions or additional filtering are included |
| Interpret odds ratios and confidence intervals; plot results | `baseline_coefficients.csv` and `full_coefficients.csv`, including coefficients, SEs, p-values, ORs, and 95% CIs |
| Calculate metrics, plot results, and compare models | All 48 HPC `results/predictions/` files; the subsequent evaluation script, metrics and job 114548 evidence are now archived in [evaluation.md](evaluation.md) |
| Define and interpret robustness checks | Pending the group's agreed plan; Xingyou will rerun models accordingly. These checks are not claimed complete |
| Organize analysis, plotting, and evaluation scripts | Use this branch as the starting point and retain your own scripts; this handoff provides data-processing code, model code, and run records |

## 3. Data Population, Paths, and Fixed Split

| Population | Records | Positive-tip records |
|---|---:|---:|
| All eligible Group A records | 927,013,004 | 180,532,712 |
| Training set | 741,610,404 | 144,426,170 |
| Test set | 185,402,600 | 36,106,542 |

The relative HPC paths below use `/workspace/xyang666/nyc_tipping_A/full_v1` as their root.

| HPC path | Contents |
|---|---|
| `clean/model_full_YYYY-MM.parquet` | All shared-cleaned records, including `DOLocationID`, tip amounts, and eligibility flags |
| `audits/cleaning_audit_YYYY-MM.json` | Monthly raw, rejected, shared-valid, and Group A eligible counts and checks |
| `summaries/monthly_summary_YYYY-MM.csv` | Grouped summaries of shared-valid records within each month; see the population distinction below |
| `prepared/YYYY-MM.parquet` | Eligible Group A records, model variables, record IDs, and fixed `is_test` indicator |
| `prepared/manifest.json` | Split method, random seed, monthly/overall counts, and source-file metadata |
| `results/baseline_coefficients.csv` | Baseline model results |
| `results/full_coefficients.csv` | Full model results |
| `results/models.npz` | Parameters, covariance matrices, parameter order, and split verification information |
| `results/fit_summary.json` | Training counts, iteration counts, and convergence diagnostics |
| `results/predictions/YYYY-MM.parquet` | Monthly test labels and probabilities from both models |
| `results/predictions/manifest.json` | Prediction file list, counts, and model/split checksums |
| `results/predictions_check.json` | Checks of all test records and predictions; PASS |
| `logs/` | Slurm stdout, stderr, and `/usr/bin/time -v` resource records |

**Filtering rules.** Shared cleaning removes missing required fields, nonfinite numeric values, negative fares/miles/tips, pickup dates outside the expected month, invalid pickup location IDs, unsupported platforms, and unmatched pickup locations. It retains and flags zero-fare or zero-mile records. Group A uses `valid_for_primary_model == True`, requiring positive fares and miles while retaining both zero-tip and positive-tip trips. No additional trimming by high tip amount or long distance is applied.

`DOLocationID` is retained in the full cleaned files. Missing drop-off locations do not introduce another exclusion rule. This variable is not currently included in the models or prepared files. Special pickup borough labels map to `Other/Unknown` and remain in the models.

Audits may retain `rules_status: PROVISIONAL_PENDING_GROUP_APPROVAL`. PASS means that file and count checks succeeded; it does not establish group approval of the cleaning rules. The report should consistently describe the rules adopted by the group.

**Summary population.** The CSV files in `shared_summaries/` summarize shared-valid records by year, month, platform, pickup borough, weekday, and hour. They include `trip_count`, `positive_tip_count`, sums of tip amounts/fares/miles, zero-value counts, and `primary_model_eligible_count`. Because they include zero-fare/miles records retained at the shared-cleaning stage, they are not directly interchangeable with Group A descriptive results. In particular, do not divide the shared `positive_tip_count` by `primary_model_eligible_count`. Calculate Group A proportions, means, and quantiles from prepared data or appropriately filtered clean data.

**Fixed split.** The split is stratified by `tip_positive` across all eligible Group A records: approximately 80% training and 20% testing, with random seed 405. Each response class contributes `round(0.2 * class_count)` test records. Batch quotas satisfy the global counts exactly, rather than selecting 20% independently within each month. The implementation and batch size are recorded in `prepare_data.py` and the manifest. `is_test=True` means test; False means training. This is not the old sample's `group_a_split.parquet`.

`source_file` is the full clean filename, such as `model_full_2022-01.parquet`. `source_row` is its zero-based physical row position before Group A filtering. Together they identify a record. It is neither an original TLC row number nor an old sample row number. To attach `tips` or `DOLocationID`, preserve this unfiltered position before filtering and matching clean records.

## 4. Variables, Models, and Interpretation

The response is `tip_positive = (tips > 0)`: 0 means no tip and 1 means a positive tip.

| Variable | Coding or reference category |
|---|---|
| `fare_10` | `base_passenger_fare / 10`; OR per $10 increase in fare |
| `miles_5` | `trip_miles / 5`; OR per 5-mile increase in distance |
| `platform` | Categorical; reference Uber, other category Lyft |
| `year` | Categorical; reference 2022, other categories 2023–2025 |
| `month` | Categorical; reference January (1), other categories 2–12 |
| `pickup_borough_model` | Categorical; reference Manhattan; other categories Bronx, Brooklyn, Queens, Staten Island, Other/Unknown |
| `pickup_hour` | Categorical; reference 12, categories 0–23 |
| `pickup_weekday` | Categorical; reference Monday, with the other six weekdays included |

Baseline: `tip_positive ~ fare_10 + miles_5 + platform + year + month`, with 18 parameters including the intercept.

Full: baseline predictors plus `pickup_borough_model + pickup_hour + pickup_weekday`, with 52 parameters including the intercept.

Both are unpenalized logistic regressions, without interactions, log transformations, resampling, or sample weights. All training records jointly estimate one model; monthly coefficients are not averaged. The program accumulates the score and information matrix by batch and uses Newton updates, avoiding an entire design matrix in memory.

The result CSVs contain `term`, `coefficient`, `std_error`, `p_value`, `coef_ci_lower`, `coef_ci_upper`, `odds_ratio`, `or_ci_lower`, and `or_ci_upper`. Reference categories have no separate estimated coefficient. If a plot includes them at OR=1, label them as reference values. ORs describe conditional odds ratios, not probability ratios or percentage increases in probability.

The 95% CIs are Wald intervals using model-based standard errors from the inverse information matrix. Cluster-robust standard errors were not used. Discuss model assumptions, including independence. Interpret results as associations, not causal effects. The random split evaluates held-out trips within 2022–2025, not prediction of a future year.

The batch solver is a numerical implementation added for this data scale, rather than an unchanged classroom example. It was compared against statsmodels using the same small training dataset locally; see [`group_a_full_validation.md`](group_a_full_validation.md). Local validation timings are not full-data HPC timings.

## 5. Prediction Files and Model Evaluation

| Column | Meaning |
|---|---|
| `source_file`, `source_row` | Record identifier in the full cleaned data |
| `tip_positive` | Observed test label, 0 or 1 |
| `baseline_probability` | Baseline model probability of a positive tip |
| `full_probability` | Full model probability of a positive tip |

Across 48 months, the predictions contain 185,402,600 records and 36,106,542 positive labels. Checks confirmed exact agreement of IDs and labels with the fixed test set, no missing values or duplicate/out-of-order IDs, and finite probabilities within [0,1]. These identity checks do not calculate model performance. The subsequent
held-out evaluation ran as job 114548; its evaluation computation, original metrics CSV and
run evidence were recovered on 2026-12-08. See [evaluation.md](evaluation.md)
for results, method and reproduction. This recovery does not add calibration
or robustness analysis.

Run evaluation and plotting computations on compute nodes through Slurm, reading by month or batch. This illustrates the reading pattern:

```python
from pathlib import Path
import pyarrow.parquet as pq

folder = Path('/workspace/xyang666/nyc_tipping_A/full_v1/results/predictions')
for path in sorted(folder.glob('*.parquet')):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100000):
        data = batch.to_pandas()
        # Accumulate evaluation metrics or statistics for plots here.
```

Confusion matrices, Brier scores, and log loss can be accumulated by batch and combined. Weight monthly means by record count when combining them. Overall AUC requires ranking probabilities across months; a simple or weighted average of monthly AUCs is not the overall AUC. Compare both models on identical test records under the same evaluation rules. Avoid repeatedly selecting thresholds on the test set. This document does not prescribe additional metrics or robustness checks for the group.

## 6. Actual Run Records and Commands

| Stage | Job ID | Actual elapsed time | Allocated CPUs | Slurm batch MaxRSS |
|---|---|---|---:|---|
| Full cleaning of 48 months, at most 2 tasks concurrently | 114306_1–114306_48 | Per-task values in job_resources.txt | 1 per task | See job_resources.txt |
| Data checks and fixed split | 114404 | See job_resources.txt | See job_resources.txt | See job_resources.txt |
| Fitting both models | 114469 | 03:35:54 | 16 | 665424K (approximately 650 MiB) |
| All test predictions | 114543 | 00:15:48 | 2 | 435992K (approximately 426 MiB) |
| All prediction checks | 114544 | 00:02:40 | 1 | 382812K (approximately 374 MiB) |

Fitting, prediction, and checking jobs all have state `COMPLETED` and exit code `0:0`. The models converged after 4 and 5 updates, respectively. Allocated CPUs are not average CPU utilization. Actual `TotalCPU`, requested memory, and job states are in [`job_resources.txt`](../../reports/group_a/full/job_resources.txt); disk usage is in `disk_usage.txt`.

**These commands document completed runs; do not resubmit them against the completed output directories.** Cleaning replaces the corresponding clean files, while prepare/fit/predict refuse to overwrite existing outputs. Complete Slurm `SubmitLine` records, including preparation job 114404, are exported directly from sacct to [`actual_submit_commands.txt`](../../reports/group_a/full/actual_submit_commands.txt). That file is the authoritative command record.

Submission working directory: `/workspace/xyang666/nyc_tipping_A/repo`. This run used the default `full_v1` root.

```bash
sbatch --array=1-48%2 scripts/group_a/full/clean_month.sbatch

sbatch --partition=short --ntasks=1 --cpus-per-task=16 --mem-per-cpu=1G \
  --time=2-00:00:00 \
  --output=../full_v1/logs/models_%j.out --error=../full_v1/logs/models_%j.err \
  scripts/group_a/full/run.sh fit_models

sbatch --partition=short --ntasks=1 --cpus-per-task=2 --mem-per-cpu=2G \
  --time=04:00:00 \
  --output=../full_v1/logs/predict_%j.out --error=../full_v1/logs/predict_%j.err \
  scripts/group_a/full/run.sh predict

sbatch --partition=short --ntasks=1 --cpus-per-task=1 --mem=2G \
  --time=04:00:00 \
  --output=../full_v1/logs/check_%j.out --error=../full_v1/logs/check_%j.err \
  scripts/group_a/full/run.sh check_predictions
```

The cleaning script requests 1 CPU, 2G memory, and a 30-minute limit. It calls the cleaner with `--sample-fraction 1 --include-dropoff --force --batch-size 100000`. Although fields such as `sample_output` and `sample_rows` retain their names, fraction 1 saves all shared-valid records in this run.

Small stdout and stderr files for preparation, fitting, prediction, and checking are in [`reports/group_a/full/logs/`](../../reports/group_a/full/logs); originals remain on HPC. Actual HPC package versions are exported to `requirements.txt`, and the interpreter version is in `environment.txt`. Collection does not install or upgrade packages.

## 7. File Access and Next Steps

GitHub stores code, documentation, small model files, coefficient tables, manifests, audits, shared summaries, and run records. Row-level data and predictions remain on HPC and are not uploaded to GitHub.

Teammates should test read access with their own HPC accounts:

```bash
test -r /workspace/xyang666/nyc_tipping_A/full_v1/prepared/2022-01.parquet && echo 'Prepared readable'
test -r /workspace/xyang666/nyc_tipping_A/full_v1/results/predictions/2022-01.parquet && echo 'Predictions readable'
test -r /workspace/xyang666/nyc_tipping_A/full_v1/clean/model_full_2022-01.parquet && echo 'Clean readable'
```

Access has not yet been verified from a teammate's account. If a command produces no output, provide the actual HPC username so read-only access can be arranged for the necessary directories. Workspace-wide permissions have not been changed for this handoff.

The recovered evaluation supplies the agreed performance metrics; descriptive
analyses, interpretation and plots remain separate work. Robustness checks await the group's agreed plan; no additional model reruns have been performed or claimed complete for that task. Keep clean files, prepared data, fitted models, and predictions consistent. Agree on output locations before implementing a new plan to avoid overwriting shared data.
