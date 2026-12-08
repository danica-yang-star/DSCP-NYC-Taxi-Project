> This document describes the earlier **0.5% sample analysis**. For the full-data workflow, use [group_a_full_running.md](group_a_full_running.md). The sample results below are retained for reference.

# Group A: running instructions and outputs

## Environment

- Run commands from /workspace/xyang666/nyc_tipping_A/repo.
- Python 3.10; dependencies are recorded in requirements-group-a.txt.
- The shell scripts use:
  /workspace/xyang666/nyc_tipping_A/.venv-a/bin/python
- Model definitions and reference groups are in group_a_plan.md.

## Inputs

- Shared v1 samples:
  /workspace/yli2955/dscp_nyc_taxi_shared/v1/samples
- Fixed split:
  /workspace/xyang666/nyc_tipping_A/data/group_a_split.parquet
- Use the saved split for both models.
- sample_file and sample_row identify a record.
- sample_row is the zero-based row position in the unfiltered
  monthly shared-sample file.
- Keep the input files and saved split unchanged when reproducing this run.

## Run the models

```bash
sbatch --partition short --cpus-per-task=8 --mem-per-cpu=2G \
  --time=00:30:00 --output=../logs/models_%j.out \
  scripts/group_a/sample/fit_models.sh
```

After the model job finishes successfully, check the exported predictions:

```bash
sbatch --partition short --cpus-per-task=1 --mem-per-cpu=2G \
  --time=00:05:00 --output=../logs/predictions_check_%j.out \
  scripts/group_a/sample/check_predictions.sh
```

## Outputs

- reports/group_a/sample/group_a_baseline_results.csv
- reports/group_a/sample/group_a_full_results.csv

These tables contain coefficients, coefficient standard errors,
p-values, coefficient confidence intervals, odds ratios, and
odds-ratio confidence intervals.

Test predictions are saved on HPC at:
 /workspace/xyang666/nyc_tipping_A/results/group_a_test_predictions.parquet

Prediction columns:
- sample_file
- sample_row
- tip_positive: actual label, 0 or 1
- baseline_probability
- full_probability

The prediction Parquet file is outside the Git repository and
is not included in a Git push.

## Verified run

- Model job: 114299.
- Training rows: 3,708,753 for each model.
- Both models converged.
- Test prediction rows: 927,189.
- Test positive labels: 180,687.
- Program wall time: 170.40 seconds.
- Peak memory from /usr/bin/time -v: approximately 5.73 GiB.
- Prediction check job: 114300.
- Exported records and labels match the saved test set.
- No missing values; both probability columns are within [0, 1].

## Remaining work

- Teammate: interpretation, plots, evaluation, and model comparison.
- Robustness analysis: follow the rules agreed by the whole group.
