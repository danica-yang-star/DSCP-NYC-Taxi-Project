# Group B full-population rerun protocol

## Purpose

This rerun replaces the 0.5% shared modeling sample with every audited trip that
satisfies `valid_for_primary_model == True` and `tips > 0`. It does not introduce a
new research question, predictor, estimand, model-selection rule, or causal claim.

The prior files whose names end in `_full` are complete fits to the shared 0.5%
sample. They remain provenance records and are not overwritten. Population outputs
are written under `reports/group_b/full_population` and use the suffix `population`.

## Frozen scope

The population pipeline reproduces only analyses already completed by Group B:

1. B2 candidate comparison using 2022-2024 for development and 2025 for validation.
2. B-Q2 nested main-effects models M0 and M1.
3. B-Q3 prespecified platform-by-borough and platform-by-year interactions.
4. B-Q4 frozen sensitivity scenarios and four leave-one-year-out fits.

`DOLocationID` is required and validated in the full cleaned-data audit, but it is
not added to these frozen models. New drop-off analyses, additional diagnostics,
results narrative, and the final technical report remain handoff work.

## Computational change

The sample implementation materializes all rows in pandas and calls statsmodels.
That approach is not safe for the full population. The population implementation:

- makes a resumable, month-partitioned cache containing only eligible positive-tip
  rows;
- constructs the same treatment-coded design columns and reference levels;
- fits OLS exactly from additive `X'X`, `X'y`, and `y'y` statistics;
- computes month-clustered sandwich covariance from 48 streamed cluster scores;
- fits the Gamma log-link models with streamed IRLS;
- performs empirical standardization and validation metrics in additional streamed
  passes; and
- derives the accepted Group B row count from the independent full-data audit.

No coefficient, confidence interval, p-value, validation metric, row count, or
scientific conclusion is stored in the configuration or source code.

## One-job execution

`slurm/group_b_population_pipeline.sbatch` is one consolidated long-partition job.
The internal passes are checkpoints within that job, not separate user submissions.
The cache is retained under ignored `data/interim` storage so a failed job does not
need to scan the original 927-million-row dataset again.

The job requires the full cleaned-data audit to be `PASS` before model fitting. It
writes candidate-model evidence, main effects, interactions, sensitivities, figures,
checksums, runtime provenance, and an independently checked acceptance record.

## Output contract

```text
reports/group_b/full_population/
├── b2/
│   ├── candidate_comparison_population.json
│   └── calibration_2025_population.csv
├── bq2/
│   ├── main_effects_population.json
│   ├── effect_table_population.csv
│   └── adjusted_predictions_population.csv
├── bq3/
│   ├── interactions_population.json
│   ├── platform_contrasts_population.csv
│   └── standardized_predictions_population.csv
├── bq4/
│   ├── sensitivity_population.json
│   ├── sensitivity_scenarios_population.csv
│   └── leave_one_year_out_population.csv
├── figures/
├── population_run_summary.json
├── hpc_run_summary.json
└── checksums.sha256
```

## Acceptance requirements

- The upstream audit is `PASS`.
- Every population row count reconciles to the audited Group B count.
- Both B2 candidates and ten 2025 calibration deciles are present.
- M0, M1, and M2 retain the frozen formulas and reference levels.
- All 20 interaction contrasts and 40 standardized predictions are present.
- All seven sensitivity scenarios and four omitted-year fits are present.
- B-Q2 and the B-Q4 primary row agree to numerical tolerance.
- All figures are nonempty and recorded checksums validate.
- Execution provenance identifies the Git commit and Slurm job.
