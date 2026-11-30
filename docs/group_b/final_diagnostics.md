# Group B population diagnostics

The final analysis now uses 180,532,712 positive-tip rows from all 48 months.
Only `_population` results are authoritative. The earlier `_full` diagnostic
files describe the 903,434-row development sample; they remain as historical
checks and must not be cited as final population results.

## Current status

The population modeling results from job 114551 are committed under
`reports/group_b/full_population/`. Final population diagnostics still need an
HPC execution. No population residual, influence or B-Q2 diagnostic-calibration
findings are claimed before that execution passes acceptance and is reviewed.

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
4 hours. These are requested resources, not measured runtime or peak memory.

Scatter plots use 20,000 deterministic population row positions (seed 20261130).
All fitted coefficients come from the population model. Residual bins, Q-Q
quantiles and influence scores use all eligible rows. No observations are removed
based on influence flags. OLS Cook's distances are not influence diagnostics for
the clustered covariance matrix.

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

The final gate intentionally fails while population diagnostic outputs are absent.
Keep the original population results and their checksum manifest unchanged. The
new diagnostic report has its own table and figure hashes.

## Review after execution

Review residual-mean structure, the central and tail Q-Q behavior, unequal spread,
influence concentration and original-dollar calibration. Computational acceptance
does not establish that distributional assumptions hold. A common Duan factor
remains a working approximation to conditional arithmetic means; clustered
covariance does not correct mean-model misspecification.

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
