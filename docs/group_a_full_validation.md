# Validation of the full-data code

Validation completed locally on November 29, 2026. These are code-validation
results using the existing 0.5% samples, **not full-data HPC results**.
The 927-million-row formal run has not been executed.

## Actual-data comparison

All 48 saved shared sample files were used as a small validation population.
They contain 4,639,013 shared-valid records and 4,635,942 Group A eligible records.
The copied cleaner, with fraction 1, retained every shared-valid validation row.
This does not restore the unsaved 99.5% of the original TLC data.

The new preparation script processed batches of 17,003 rows. It created exactly
3,708,753 training and 927,189 test rows, with 722,747 and 180,687 positive labels.
The new random membership differs from the previous pandas sample split; these
counts coincide because both designs use exact 20% class quotas.

The streamed model implementation was fitted to all 3,708,753 validation training
records, using 100,000-row batches. Both models converged. Statsmodels 0.15.0
then fitted the same formulas on exactly the same new training records.

| Difference versus statsmodels | Baseline (18 coefficients) | Full (52 coefficients) |
|---|---:|---:|
| Maximum absolute coefficient difference | 3.7201e-9 | 2.8704e-9 |
| Maximum absolute standard-error difference | 8.9847e-12 | 6.1787e-12 |
| Maximum absolute probability difference on 10,000 comparison rows | 2.2921e-9 | 4.3417e-10 |

Every coefficient and covariance entry passed the comparison tolerances.
Variable names/order also matched the original formula encoding.
The generated 927,189 held-out predictions passed the separate record/label,
missing-value and probability checks. Export used batches of 23,003 rows and
readback used 7,919, exercising different batch boundaries.

| Local validation stage | Wall seconds | Peak RSS (KiB) |
|---|---:|---:|
| Audit + split | 7.06 | 201,640 |
| Both streamed fits | 41.03 | 374,752 |
| Test prediction | 4.43 | 387,220 |
| Prediction readback | 1.86 | 189,204 |
| Statsmodels reference comparison | 82.05 | 5,741,852 |

These timings are not estimates or measurements of the full HPC run. Local
versions were Python 3.12, NumPy 2.3.5, pandas 2.2.3, PyArrow 26.0.1, SciPy 1.17.0,
statsmodels 0.15.0 and Patsy 1.0.3. The HPC environment already has the required
packages, but its Python/library versions and hardware differ.

## Independent small-case checks

- Six thousand synthetic records across multiple files: fixed design columns,
  coefficients, covariance and likelihood agreed with statsmodels.
- Split tests: exact global class quotas, physical row offsets across batches,
  deterministic repeated execution, and refusal to overwrite a completed split.
- Incorrect labels, valid flags, months, missing values, audit counts, a 0.005
  input audit and missing months were rejected without a completion manifest.
- Prediction tests rejected omitted, duplicated, reordered and incorrectly
  labelled rows, NaN, infinity and probabilities outside [0, 1].
- Unknown model categories, insufficient iterations, complete separation and
  overflow from extreme finite predictors raised errors rather than reporting
  successful fits. The step-halving branch was not independently exercised by
  a successful-fit fixture, so full branch coverage is not claimed.
- All supplied Python files compiled; both shell scripts passed `bash -n`.

## Reproduce the actual-data comparison (optional)

Run computation on a compute node, not the Slurm submit server. Use a new
validation root, separate from `full_v1`. The reference comparison needs about
6 GiB on this sample, so request sufficient memory (for example 8 CPUs and
2G per CPU). These commands are validation only, not required before the first
full-month cleaning job; they have already been run locally.

```bash
PYTHON=/workspace/xyang666/nyc_tipping_A/.venv-a/bin/python
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
"$PYTHON" validation/make_sample_fixture.py \
  --samples /workspace/yli2955/dscp_nyc_taxi_shared/v1/samples \
  --root ../full_validation
"$PYTHON" scripts/group_a_full/prepare_data.py --root ../full_validation --batch-size 17003
"$PYTHON" scripts/group_a_full/fit_models.py --root ../full_validation
"$PYTHON" scripts/group_a_full/predict.py --root ../full_validation --batch-size 23003
"$PYTHON" scripts/group_a_full/check_predictions.py --root ../full_validation --batch-size 7919
"$PYTHON" validation/validate_full_models.py --root ../full_validation
```

`validate_full_models.py` refuses inputs with more than five million records.
Its in-memory statsmodels reference must never be used on the full TLC dataset.
