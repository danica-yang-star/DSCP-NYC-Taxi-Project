# Group B handoff: full-population positive-tip analysis

> **Contributor update (2026-11-30):** Full-population diagnostics are now complete
> on branch `lanxin-Y/group-b-diagnostics` (job 114574). Use the
> [current results and diagnostics handoff](final_diagnostics.md), which indexes
> all Group B population analyses, including borough associations, interactions,
> sensitivity checks, figures and remaining group-review work. The original
> modeling handoff below records the earlier job-114551 handoff stage.

## 1. Scope and final status

Group B addresses this observational question:

> Among valid NYC HVFHV trips with a recorded positive tip, what trip, time,
> location, and platform characteristics are associated with the tip amount?

This is a conditional association analysis. It does not estimate causal effects and
does not describe trips with zero tips.

Youming Li completed the shared cleaning work, full-data audit, frozen Group B
modeling pipeline, sample-to-population engine validation, full-population HPC run,
prespecified interactions, and sensitivity analysis. Remaining work is final
diagnostics, technical writing, and integration with Group A. Do not add candidate
models or change frozen specifications without a dated, reviewed amendment.

Authoritative population run:

- period: 2022-01 through 2025-12;
- input: 48 cleaned monthly Parquet files, 8.677 GiB total;
- cleaned trips audited: 927,632,367;
- primary-model-eligible trips: 927,013,004;
- trips with positive tips: 180,550,299;
- final Group B rows: 180,532,712;
- development period, 2022-2024: 134,416,843 rows;
- validation period, 2025: 46,115,869 rows;
- inference clusters: 48 year-month partitions;
- full-clean audit job: `114549`;
- successful population job: `114551`;
- population model source commit: `8771236`;
- population evidence commit: `3b87bd3`;
- corrected resource-provenance commit: `660f1f3`.

Job `114550` failed before reading data because the repository root was not on
`PYTHONPATH`; it is superseded by `114551` and must not be cited as an analysis run.

The earlier 903,434-row result was a deterministic 0.5% development sample. It was
used to freeze and test the workflow but is not the final inferential result. Final
numbers must come from `_population` files under
`reports/group_b/full_population/`.

## 2. Repository and code access

Repository and reviewed branch:

```text
https://github.com/danica-yang-star/DSCP-NYC-Taxi-Project
youming/group-b-positive-tip-modeling
```

For an existing clone:

```bash
git fetch origin
git switch youming/group-b-positive-tip-modeling || \
    git switch --track origin/youming/group-b-positive-tip-modeling
git pull --ff-only origin youming/group-b-positive-tip-modeling
git rev-parse --short HEAD
```

The reviewed head should be `660f1f3` or a later reviewed descendant. Do not commit
directly to Youming's branch. Create a personal branch:

```bash
git switch -c YOUR_GITHUB_USERNAME/group-b-diagnostics-report
```

Create and validate the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-group-b.txt
python -m ruff check src/group_b scripts/group_b tests/group_b
python -m pytest -q tests/group_b
```

The repository intentionally contains no version-sensitive pickle. Frozen configs,
Python code, coefficient and contrast tables, figures, acceptance scripts,
checksums, and Slurm records form the reproducible model record. Refit only when a
prespecified diagnostic requires observation-level fitted values or residuals.

## 3. Data access

### 3.1 Full cleaned population on Statistics HPC

```text
/workspace/xyang666/nyc_tipping_A/full_v1/clean
```

It contains 48 files named `model_full_YYYY-MM.parquet`. Check access with:

```bash
FULL_DIR=/workspace/xyang666/nyc_tipping_A/full_v1/clean
test -r "$FULL_DIR/model_full_2022-01.parquet"
find "$FULL_DIR" -maxdepth 1 -type f -name 'model_full_*.parquet' | wc -l
du -sh "$FULL_DIR"
```

Expected results are 48 files and approximately 8.7 GiB. The committed audit is
`reports/audits/full_clean_2022_2025.json`. It verifies row reconciliation,
required fields, finite and nonnegative numeric values, flags, locations, platforms,
weights, and month labels. `DOLocationID` is `int64` in all 48 files. The only
permitted schema difference is `PULocationID`: `int64` in 13 files and `int32` in
35 files; valid IDs are restricted to 1-265.

Population Group B filter:

```python
import pyarrow.dataset as ds

dataset = ds.dataset(
    "/workspace/xyang666/nyc_tipping_A/full_v1/clean",
    format="parquet",
)
group_b = dataset.to_table(
    filter=(
        ds.field("valid_for_primary_model").isin([True])
        & (ds.field("tips") > 0)
    )
)
```

Full-population `sample_weight` is 1. Do not multiply estimates by 200.

### 3.2 Read-only 0.5% sample for development only

The lightweight package remains at:

```text
/workspace/yli2955/dscp_nyc_taxi_shared/v1
```

It is suitable for tests and plotting prototypes, not final estimation. It contains
903,434 Group B rows with constant `sample_weight = 200`. Validate it with
`sha256sum -c checksums.sha256` from the package root. Do not commit raw or cleaned
Parquet files, extracted samples, credentials, or personal Drive URLs.

## 4. Completed analyses and authoritative conclusions

### B1: full-data audit

- Reconciled all 48 monthly partitions and 927,632,367 cleaned trips.
- Confirmed 180,532,712 Group B rows across 48 year-month clusters.
- Confirmed the 2022-2024 development and 2025 validation split.
- Audited schemas, flags, locations, platforms, missingness, finite values, and row
  counts before fitting.

### B2: response-family comparison

On the 46,115,869-row 2025 validation population:

| Candidate | RMSE | MAE | Predicted mean | Actual mean |
|---|---:|---:|---:|---:|
| Log-normal OLS + Duan smearing | 3.193 | 1.975 | 6.252 | 6.309 |
| Gamma GLM, log link | 3.320 | 2.013 | 6.081 | 6.309 |

Log-normal OLS remains primary because it had lower RMSE and MAE and better mean
calibration. Gamma remains a sensitivity model. Both underpredict the highest
validation decile; this limitation belongs in the report.

### B-Q2: primary main effects

The log-normal model adjusts for fare, distance, pickup hour, weekday, year, month,
pickup borough, and platform. Confidence intervals use 48 year-month clusters.

| Contrast | Adjusted association | 95% month-clustered CI |
|---|---:|---:|
| Base fare +10% | +8.250% | +8.121% to +8.379% |
| Trip distance +1 mile | +0.246% | +0.151% to +0.341% |
| Lyft versus Uber | +13.374% | +12.668% to +14.083% |
| Calendar year +1 | -0.645% | -0.883% to -0.407% |

Standardized mean positive tips were $5.727 for Uber and $6.493 for Lyft. Borough
means were $6.122 for Manhattan, $5.489 for the Bronx, $5.596 for Brooklyn, $5.861
for Queens, and $5.939 for Staten Island. These are adjusted associations, not
causal effects. Adding borough and platform increased R-squared by about 0.007446,
from 0.574729 to 0.582175.

### B-Q3: prespecified platform heterogeneity

Only `platform x borough` and `platform x year` were tested:

- platform by borough: statistic 4397.20 with 4 df; the reported p-value underflowed
  to zero and should be described as numerically below machine precision;
- platform by year: statistic 18.42 with 1 df, p = 1.77e-5.

Incremental R-squared was only 0.000104, so these interactions describe modest
heterogeneity and do not replace the primary model. Adjusted Lyft-versus-Uber
contrasts were positive throughout:

| Pickup borough | 2022 | 2025 |
|---|---:|---:|
| Manhattan | +11.80% | +15.08% |
| Bronx | +9.94% | +13.16% |
| Brooklyn | +13.76% | +17.10% |
| Queens | +9.67% | +12.89% |
| Staten Island | +6.30% | +9.42% |

### B-Q4: sensitivity and temporal stability

- Excluding tips above pooled p99.9 ($50) or `tip_rate > 1` preserved the primary
  directions and produced only small changes.
- Gamma preserved all four directions but changed some magnitudes.
- Four leave-one-year-out fits preserved all four directions.
- Across leave-one-year-out fits, fare +10% ranged from +8.108% to +8.450%, distance
  +1 mile from +0.104% to +0.350%, Lyft versus Uber from +12.507% to +14.036%, and
  calendar year +1 from -0.770% to -0.546%.
- Omitting fare inflated the distance estimate to +12.028% and reversed the year
  direction to +4.020%; fare cannot be omitted when interpreting distance.
- The log tip-rate model answers a different question and is not a replacement
  primary outcome.

The B-Q4 primary row exactly reproduces the frozen B-Q2 effects. The broader
scenario set does not preserve the year direction because the deliberately
misspecified distance-only model omits fare; leave-one-year-out results do preserve
it.

## 5. Authoritative file map

| Location | Purpose |
|---|---|
| `reports/audits/full_clean_2022_2025.json` | Full structural audit |
| `configs/group_b/population_run_v1.json` | Frozen population execution plan |
| `src/group_b/population_pipeline.py` | Batched population fitting and artifacts |
| `scripts/group_b/audit_population_engine_equivalence.py` | Engine-equivalence gate |
| `scripts/group_b/audit_population_acceptance.py` | Population acceptance gate |
| `slurm/group_b_population_pipeline.sbatch` | Full-population Slurm job |
| `reports/group_b/full_population/population_run_summary.json` | Population manifest |
| `reports/group_b/full_population/hpc_run_summary.json` | Resource and provenance record |
| `reports/group_b/full_population/b2/` | Candidate comparison and calibration |
| `reports/group_b/full_population/bq2/` | Main effects and standardized predictions |
| `reports/group_b/full_population/bq3/` | Interaction tests and contrasts |
| `reports/group_b/full_population/bq4/` | Sensitivities and leave-one-year-out results |
| `reports/group_b/full_population/figures/` | Nine authoritative figures |
| `reports/group_b/full_population/checksums.sha256` | Artifact integrity record |
| `tests/group_b/` | Unit and acceptance-support tests |

`_population` files are authoritative. `_full` files are earlier complete runs of
the 0.5% sample, and `_pilot` files are development checks. Do not cite `_full` or
`_pilot` as final population results.

## 6. Remaining teammate work

### Workstream A: final diagnostics

Use the frozen population B-Q2 log-normal model. Diagnostics may document
limitations but must not select another primary model.

Required diagnostics:

1. residual-versus-fitted plot on the log scale;
2. Q-Q plot with central and tail assessment;
3. scale-location or binned residual-spread assessment;
4. influence review suitable for 180 million observations;
5. original-dollar calibration, including highest-decile underprediction;
6. confirmation that inference remains clustered by 48 year-month partitions.

Do not display all 180,532,712 points. Use a documented deterministic plotting
sample while retaining population-fit coefficients. Do not refit on a visually
selected subset. Coefficients are in
`reports/group_b/full_population/bq2/effect_table_population.csv`; validation
calibration is in
`reports/group_b/full_population/b2/calibration_2025_population.csv`.

Deliverables:

- diagnostic code under `src/group_b/`;
- independent audit under `scripts/group_b/`;
- tests under `tests/group_b/`;
- tables under `reports/group_b/diagnostics/`;
- figures under `reports/group_b/full_population/figures/diagnostics/`;
- a short conclusion separating model limitations from execution errors.

### Workstream B: Group B technical narrative

Use this order:

1. positive-tip conditional population;
2. frozen 2022-2024 development and 2025 validation design;
3. log-normal justification against Gamma;
4. four B-Q2 associations with month-clustered 95% intervals;
5. platform and borough standardized predictions;
6. prespecified heterogeneity and its very small incremental fit;
7. sensitivity and temporal stability;
8. calibration, selection, and observational limitations.

Use “was associated with,” “adjusted difference,” and “conditional positive tip.”
Do not use “caused,” “increased tips,” or “platform effect.”

### Workstream C: combine Group A and Group B

Keep estimands separate:

- Group A: probability that a valid trip has `tips > 0`;
- Group B: tip amount conditional on `tips > 0`.

Do not multiply the stages or report unconditional expected tip unless the group
first specifies and validates that estimand. State that the models use different
populations.

### Workstream D: reproducibility and report integration

- Add methods and results to the group report.
- Select a few final figures; place detailed diagnostics in an appendix.
- Report the population size, validation split, 48 clusters, and Slurm execution.
- Job `114551` completed in 2:53:55 with 8 allocated CPUs, 96 GiB requested memory,
  approximately 4.15 GB maximum resident memory, and exit status 0.
- State that the sample froze the workflow while final estimates use 180,532,712
  Group B rows.
- Preserve `114550` as a pre-analysis import-path incident superseded by `114551`.
- Update the root README only after review and merge.

## 7. Required quality gate before merge

```bash
source .venv/bin/activate
python -m ruff check src/group_b scripts/group_b tests/group_b
python -m ruff format --check src/group_b scripts/group_b tests/group_b
python -m pytest -q tests/group_b
bash -n slurm/group_b_candidates.sbatch
bash -n slurm/group_b_bq2_main_effects.sbatch
bash -n slurm/group_b_bq3_interactions.sbatch
bash -n slurm/group_b_bq4_sensitivity.sbatch
bash -n slurm/group_b_population_pipeline.sbatch
python scripts/group_b/audit_population_acceptance.py \
    --audit-report reports/audits/full_clean_2022_2025.json \
    --output-dir reports/group_b/full_population
(
    cd reports/group_b/full_population
    sha256sum -c checksums.sha256
)
git diff --check
git status --short --branch
```

Current baseline: 21 Group B tests pass.

Merge readiness requires all tests, checksums, and acceptance gates to pass; report
numbers to match `_population` evidence; deterministic diagnostic samples; no staged
Parquet data or credentials; no unreviewed frozen-config changes; a synchronized
contributor branch; and review by another group member.

## 8. Attribution

Youming Li completed the shared monthly cleaning implementation, 48-task Slurm array
validation, immutable sample package, full-clean audit, Group B analysis plan,
candidate comparison, primary main effects, prespecified interactions, sensitivity
and leave-one-year-out work, sample-to-population engine equivalence, population
pipeline, tests, HPC execution, checksums, and resource/provenance records through
the final population run.

Subsequent contributors should list their own diagnostic, writing, figure-selection,
Group A integration, and report contributions. Do not describe group-authored
narrative or Group A work as Youming's individual contribution.
