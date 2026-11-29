# Group B final diagnostics

These checks use the frozen B-Q2 main-effects specification. No candidate models
were added, terms selected or observations removed. The original B2, B-Q2, B-Q3
and B-Q4 results are unchanged.

## Data and reconstruction

The existing shared-v1 package was reused. Its archive checksum and all 151
package-manifest entries matched. There are 48 monthly sample Parquet files;
the original filter retains 903,434 primary-valid, positive-tip rows.

The full 49-parameter model reproduced the committed B-Q2 coefficients, clustered
standard errors and confidence limits within the tolerances checked by the script.
Inference still uses 48 year-month clusters, the original finite-cluster covariance
correction and normal-reference intervals (`use_t=False`).

The residual scatter uses a deterministic 20,000-row plotting sample (seed
20261129). Fitting, residual bins, Q-Q quantiles and influence scores use all
903,434 rows. Leverage is calculated in chunks without forming an n-by-n matrix;
Cook's distance describes OLS geometry, not influence on clustered standard errors.

## Findings to review

The residual mean has a curved pattern across fitted-value bins, ranging from
-0.102 to +0.225 log units. Residual SD varies from 0.420 to 0.641. The Q-Q plot
also shows a pronounced lower-tail departure from normality. These findings raise
questions about the mean specification and the common Duan smearing approximation;
clustered covariance does not resolve either issue.

Maximum leverage is 0.000455 and maximum Cook's distance is 0.000656. The thresholds
2p/n and 4/n flag 35,170 and 41,357 rows, respectively. They are screening rules
in a large sample, not instructions to delete observations. Existing leave-one-year-out
results provide separate evidence about temporal stability.

For dollar calibration, the same B-Q2 formula was fitted on 2022-2024, with smearing
estimated from development residuals only. Evaluation used all 230,386 2025
positive-tip rows. RMSE was $3.22 and MAE $1.98. The highest predicted-value decile
averaged $18.58 observed versus $16.74 predicted; the lowest decile was also
underpredicted and several middle deciles were overpredicted.

This is validation of the 49-parameter B-Q2 specification. The historical B2
candidate comparison used 54 parameters including interactions, so its calibration
table should not be relabeled as final B-Q2 calibration.

Computation and numerical reproduction passed. Acceptance of the current
specification remains open for group review, especially its residual-mean pattern
and dollar-mean interpretation. Results describe conditional associations among
positive-tip trips. They do not establish causal relationships or accurate
individual-trip predictions. If a specification change is needed, agree on and
record its purpose before fitting it.

## Files for figures and review

- `reports/group_b/bq2/main_effects_full.json`: the four interpretable primary
  contrasts and their intervals. The coefficient table's `log_fare` and
  `log1p_miles` coefficients are not the 10% fare and one-mile contrasts.
- `reports/group_b/bq2/adjusted_predictions_full.csv`: standardized platform and
  borough dollar means. The existing table contains point estimates, not
  confidence intervals for the dollar means.
- `reports/group_b/bq3/platform_contrasts_full.csv`: borough-year platform
  contrasts; `reports/group_b/bq4/` contains sensitivity and temporal-stability tables.
- `reports/group_b/diagnostics/`: full diagnostic tables, input hashes, numerical
  reproduction checks, package preflight and local resource measurements.
- `reports/group_b/figures/diagnostics/`: residual/Q-Q/spread/influence panel and
  B-Q2 validation-calibration plot.
- `reports/group_b/group_b_report_section.md`: short Group B results text for
  later editing into the group report, not a complete project report.

The frozen distance interval varies the distance coefficient while holding
baseline predictions and smearing fixed. It is not an individual-trip prediction
interval or a joint uncertainty interval for every standardization component.
Use `_full` results for final figures and label all contrasts as associations.

## Reproduce the checks

From the repository root, with the Group B dependencies installed:

```bash
python -m src.group_b.diagnostics --sample-dir /path/to/v1/samples
python scripts/group_b/audit_diagnostics_acceptance.py
bash scripts/group_b/check_final_artifacts.sh
```

The first command needs the existing shared sample. The latter two check the
committed outputs and do not need row-level data. To run on HPC instead, export
`SHARED_V1`, create `logs/` before submission, then submit
`slurm/group_b_diagnostics.sbatch`. No monthly cleaning jobs are needed.

The completed diagnostic run was local macOS execution: 14.082 seconds and
2.675 GiB measured peak child-process RSS. No new Slurm job was submitted.
PyArrow emitted CPU/cache feature-detection permission warnings; the process
returned 0 and all data, numerical and acceptance checks passed.
