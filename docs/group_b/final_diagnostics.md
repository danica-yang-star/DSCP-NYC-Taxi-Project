# Group B population diagnostics

The final analysis now uses 180,532,712 positive-tip rows from all 48 months.
Only `_population` results are authoritative. The earlier `_full` diagnostic
files describe the 903,434-row development sample; they remain as historical
checks and must not be cited as final population results.

## Current status

The population modeling results from job 114551 are committed under
`reports/group_b/full_population/`. Diagnostic job **114574** completed on
2026-11-30 with exit code `0:0`; the independent population diagnostic audit
passes with no errors. It used all 180,532,712 eligible rows, 48 month clusters
and a full-rank 49-parameter design. Accepted coefficients, clustered standard
errors, confidence intervals, residual SD and smearing were reproduced.

The residual and calibration figures have been inspected and the limitations
below documented. Group scientific review remains pending; the machine-generated
`PENDING_GROUP_REVIEW` field is preserved. Group B computation and this diagnostic
review are complete. Report assembly and Group A integration are separate tasks.

`src/group_b/population_diagnostics.py` reads the existing `model_full_YYYY-MM.parquet`
files in batches. It reuses the accepted B-Q2 coefficients, checks population
normal equations and month-clustered inference, and reconstructs the same B-Q2
specification on 2022-2024 only for diagnostic validation. No new candidates,
interactions, predictors or observation exclusions are selected.

Two source-data passes calculate residuals, crossproducts, cluster scores,
smearing, leverage and OLS Cook's distances. Disk-backed scalar vectors support
exact population Q-Q quantiles, 20 fitted-value residual bins and 2025 calibration
deciles without keeping the complete design matrix in RAM. The row-level scratch
vectors need approximately 3.4 GiB of disk; NumPy quantile calculations also need
memory for a scalar-vector copy. The Slurm script requests 32 GiB RAM, 8 CPUs and
4 hours. Actual job elapsed time was 20 minutes 28 seconds. The diagnostic
process used 20 minutes 24.38 seconds and peaked at 5,277,956 KiB RSS (about
5.03 GiB); Slurm batch sampling reported 5,282,508 KiB. Requested and measured
resources are recorded separately in
`reports/group_b/diagnostics/population_diagnostics_hpc_run_summary.json`.
Original Slurm logs, process timing and final accounting are archived alongside
it in `reports/group_b/diagnostics/hpc_run_114574/`. The pip cache warning only
disabled caching and did not prevent completion.

Scatter plots use 20,000 deterministic population row positions (seed 20261130).
All fitted coefficients come from the population model. Residual bins, Q-Q
quantiles and influence scores use all eligible rows. No observations are removed
based on influence flags. OLS Cook's distances are not influence diagnostics for
the clustered covariance matrix.

## Complete analysis handoff: results and source files

This is the current contributor handoff, including the completed diagnostics.
Read the [technical results section](../../reports/group_b/group_b_report_section.md)
for report prose. Use the following population sources to check every analysis;
full coefficient tables contain the time controls as well as headline contrasts.
Historical `_pilot` and `_full` sample files must not be mixed into final claims.

### Data scope and response-family comparison

The final cohort is 180,532,712 primary-valid positive-tip trips across 2022-2025,
with unit weights. The full cleaned dataset contains 927,632,367 rows before the
Group B eligibility and positive-tip restriction. See the
[48-month cleaning audit](../../reports/audits/full_clean_2022_2025.json),
[population run summary](../../reports/group_b/full_population/population_run_summary.json)
and [population protocol](full_population_protocol.md).

For the two prespecified 54-parameter response-family candidates, 2025 RMSE was
$3.193 for log-normal OLS with smearing versus $3.320 for Gamma-log; MAE was
$1.975 versus $2.013. Log-normal led these validation metrics, but neither was
perfectly calibrated. Fare and distance were correlated (0.872 on the transformed
scale); the two-predictor VIF was 4.179. Full model definitions, fit metrics and
selection status are in
[candidate comparison](../../reports/group_b/full_population/b2/candidate_comparison_population.json);
[validation deciles](../../reports/group_b/full_population/b2/calibration_2025_population.csv)
and [B2 figures](../../reports/group_b/full_population/figures/b2/) accompany it.
The frozen candidate status is preserved; final scientific approval is a group
review, not an automatic consequence of the lowest RMSE.

### Main associations, including pickup borough

The primary 49-parameter model has log-response R-squared 0.582175 and common
Duan smearing 1.121476. Controlling for the other variables in the formula:

- A 10% higher fare corresponds to 8.250% higher modeled mean positive tip
  (95% month-clustered CI 8.121%-8.379%).
- Lyft versus Uber corresponds to 13.374% higher modeled mean (12.668%-14.083%).
- One later calendar year corresponds to -0.645% (-0.883% to -0.407%). This
  linear adjusted trend is not a claim of a monotonic raw yearly average.
- One additional mile, retaining fare, corresponds to a standardized +0.246%
  (+0.151% to +0.341%); its frozen interval holds baseline predictions and
  smearing fixed.
- **Pickup borough, relative to Manhattan:** Bronx -10.332% (CI -10.685% to
  -9.978%), Brooklyn -8.588% (-8.783% to -8.392%), Queens -4.250% (-4.447% to
  -4.052%), Staten Island -2.982% (-3.230% to -2.733%). Each interval excludes
  zero. These are conditional associations, not causal effects of location.
- Standardized mean positive tips under common smearing: Manhattan $6.122,
  Bronx $5.489, Brooklyn $5.596, Queens $5.861, Staten Island $5.939. Platform
  means: Uber $5.727 and Lyft $6.493. These are model-adjusted estimates, not
  unadjusted group means; dollar-mean confidence intervals were not estimated.

Sources: [main-effects summary](../../reports/group_b/full_population/bq2/main_effects_population.json),
[all 49 coefficients and confidence intervals](../../reports/group_b/full_population/bq2/effect_table_population.csv),
[standardized means](../../reports/group_b/full_population/bq2/adjusted_predictions_population.csv),
and [B-Q2 figures](../../reports/group_b/full_population/figures/bq2/).
The complete coefficient table also supplies pickup-hour, weekday and month
comparisons against their stated reference categories. They are adjustment
terms; the analysis did not introduce a separate post hoc ranking or model
search for these controls.

### Prespecified interactions

Platform-by-borough and platform-by-year joint tests support heterogeneity,
while incremental R-squared is only 0.000104 (about 0.0104 percentage points).
The borough joint-test p-value stored as 0.0 reflects numerical underflow,
not literal zero probability. The platform-by-year p-value is 1.77e-5.
Lyft-versus-Uber contrasts are positive across all 20 borough-year combinations;
for example, in 2025 they range from 9.42% in Staten Island to 17.10% in
Brooklyn. These contrasts come from the interaction specification and should
not be substituted for the primary model's pooled platform estimate.

Sources: [interaction summary and joint tests](../../reports/group_b/full_population/bq3/interactions_population.json),
[all 20 platform contrasts with intervals](../../reports/group_b/full_population/bq3/platform_contrasts_population.csv),
[40 standardized means](../../reports/group_b/full_population/bq3/standardized_predictions_population.csv),
and [B-Q3 figures](../../reports/group_b/full_population/figures/bq3/).

### Leave-one-year-out and sensitivity checks

Across the four leave-one-year-out fits, the fare contrast is +8.108% to
+8.450%, the Lyft contrast +12.507% to +14.036%, the one-mile contrast +0.104%
to +0.350%, and the year contrast -0.770% to -0.546%. These four directions
are stable in that check. Excluding tips above the pooled 99.9th percentile
($50) or tip/fare ratios above 1 also retains these directions.

The broader sensitivity analysis does **not** establish universal stability:
omitting fare gives a +12.028% distance contrast and changes the year contrast
to +4.020%; thus distance and year interpretation depends on adjustment.
Gamma-log preserves the primary directions with different magnitudes.
The tip-rate analysis has a different response/estimand: its distance contrast
is -2.782%, its year contrast -1.563%, and its Lyft contrast +14.778%; do not
present these as the primary dollar-amount results.

Sources: [sensitivity summary](../../reports/group_b/full_population/bq4/sensitivity_population.json),
[all seven scenario rows, formulas and intervals](../../reports/group_b/full_population/bq4/sensitivity_scenarios_population.csv),
[all four leave-one-year-out fits](../../reports/group_b/full_population/bq4/leave_one_year_out_population.csv),
and [B-Q4 figures](../../reports/group_b/full_population/figures/bq4/).

### Diagnostics, reproducibility and remaining work

The findings below cover residual shape, Q-Q tails, unequal spread, leverage,
Cook's distance and separate 49-parameter B-Q2 validation. The
[diagnostic numerical report](../../reports/group_b/diagnostics/diagnostics_population.json)
contains all summary metrics and table/figure hashes; the
[HPC run summary](../../reports/group_b/diagnostics/population_diagnostics_hpc_run_summary.json)
links the actual run to source commit and archived execution evidence.
Code is under `src/group_b/`, Slurm scripts under `slurm/group_b_*.sbatch`,
and protocols/configuration under `docs/group_b/` and `configs/group_b/`.
Run `bash scripts/group_b/check_final_artifacts.sh` in the Group B environment
to check tests and the final artifacts without the large trip dataset.

All completed Group B analyses are available as tracked population outputs;
no further HPC run is needed for handoff or visualization. Remaining work is
group scientific review, final figure selection, report editing and later Group A
integration. Group B says how much is recorded **conditional on a positive tip**;
it does not answer whether a trip receives a tip. All findings are observational
associations and the distributional/calibration limitations below must accompany
the results.

## Run on Statistics HPC

After activating the Python environment, from a checkout of the contributor branch:

```bash
mkdir -p logs
export FULL_DIR=/workspace/xyang666/nyc_tipping_A/full_v1/clean
sbatch slurm/group_b_population_diagnostics.sbatch
```

The shared cleaned data are read only. No raw downloads or monthly cleaning jobs
are needed. Outputs go to:

- `reports/group_b/diagnostics/*_population.*`: population tables and diagnostic report.
- `reports/group_b/full_population/figures/diagnostics/`: two population diagnostic figures.
- `data/interim/group_b_population_diagnostics_work/`: ignored disk-backed scratch vectors.
- `logs/`: Slurm output, errors and `/usr/bin/time -v` measurements.

After the job finishes:

```bash
python scripts/group_b/audit_population_diagnostics.py
bash scripts/group_b/check_final_artifacts.sh
```

The final gate now includes the completed population diagnostic outputs.
The original population results and their checksum manifest are unchanged. The
new diagnostic report has its own table and figure hashes, independently checked
after transfer from HPC. Rechecking these artifacts does not require trip data.
The archived Slurm output also records package versions and the exact code commit.

## Diagnostic findings and interpretation

- **Residual structure:** the full-population mean log residual is effectively
  zero, as expected from OLS with an intercept; it is not evidence of conditional
  calibration. Across 20 equal-count fitted bins the means range from -0.105
  to +0.226 log USD, with positive means at both ends. The scatter also contains
  bands compatible with repeated recorded tip amounts.
- **Unequal spread:** log residual SD varies from 0.421 to 0.638 across the bins.
  Constant residual variance is not supported. Q-Q behavior is closer to the
  reference line centrally, with clear tail departures, especially at the lower
  0.01% quantile (-12.79 residual SD versus -3.72 for a standard normal).
  The log-normal distribution is a working model, not an exact distributional fit.
- **Influence:** maximum OLS leverage is 4.55e-6 and maximum Cook's distance
  is 1.84e-5. The conventional sample-size-dependent cutoffs flag 7,073,520 rows
  for leverage and 8,237,553 for Cook's distance; at this population size these
  are screening rules, not reasons to delete millions of rows. No observations
  were deleted. Month summaries and the top 100 rows are supplied for review.
  These checks do not establish robustness to deleting a whole month or cluster.
- **2025 validation:** fitting and smearing use only the 134,416,843 positive-tip
  development rows from 2022-2024. On 46,115,869 validation rows, B-Q2 MAE is
  $1.975 and RMSE $3.193. Mean observed versus predicted tip is $6.309 versus
  $6.251. The highest prediction decile is $18.496 observed versus $16.700
  predicted, a $1.796 shortfall (9.71% of the observed mean). Several middle
  deciles are overpredicted, so close overall means conceal calibration errors.

The existing association estimates can be reported with these limitations and
pending group review; these checks do not justify claiming a fully correct mean
model or calibrated individual-trip predictions. A common Duan factor remains
a working approximation to conditional arithmetic means. Month-clustered
covariance does not repair mean-model misspecification. No new model candidates,
post hoc exclusions or changes to the accepted coefficients were introduced.

The historical B2 candidates used 54 parameters including interactions. Their
`full_population/b2/calibration_2025_population.csv` is response-family selection
evidence. The diagnostic run separately evaluates the 49-parameter B-Q2 formula,
using development-only fitting and smearing. Do not mix the two validation tables.

For primary associations, use `full_population/bq2/main_effects_population.json`.
The one-mile contrast is standardized with fare retained; its frozen interval
holds baseline predictions and smearing fixed. Standardized dollar means in the
existing prediction table do not have dollar-mean confidence intervals. Report
conditional associations only, and obtain group review before accepting or
changing the frozen specification.

## Files for visualization and group review

Use population artifacts only. For a main-text association figure, start with
`reports/group_b/full_population/figures/bq2/bq2_primary_effects_population.png`
and its source `full_population/bq2/effect_table_population.csv`. The adjusted
prediction table and figure are in the same B-Q2 folders.

For validation, use
`reports/group_b/diagnostics/calibration_2025_primary_population.csv` and
`reports/group_b/full_population/figures/diagnostics/primary_validation_calibration_population.png`.
The four-panel `primary_diagnostics_population.png` is suitable for an appendix.
Its residual bins and Q-Q source tables, plus coefficient reproduction, month
review and top-100 influence tables, are in `reports/group_b/diagnostics/` with
`_population` suffixes. The full numerical summary is `diagnostics_population.json`.

The technical prose is `reports/group_b/group_b_report_section.md`. All model
selection, main association, interaction and sensitivity outputs remain under
`reports/group_b/full_population/`. Teammates can review and redraw from these
small tracked files without downloading the raw or cleaned trip data. Only
recomputing row-level diagnostics requires HPC access to the 48 cleaned files.
The raw trip data and disk-backed scratch files are not GitHub deliverables.
