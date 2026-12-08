> This document describes the earlier **0.5% sample analysis**. For the full-data workflow, use [group_a_full_running.md](group_a_full_running.md). The sample results below are retained for reference.

# Group A working plan

Working plan for implementation and discussion with the teammate.

## Data and response

- Shared samples: /workspace/yli2955/dscp_nyc_taxi_shared/v1/samples
- Period: January 2022 through December 2025.
- Keep rows where valid_for_primary_model == True.
- Retain both zero-tip and positive-tip trips.
- Response: tip_positive, equivalent to tips > 0.
- Verified sample size: 4,635,942.
- Positive-tip trips: 903,434.

## Variable coding

- fare_10 = base_passenger_fare / 10.
- miles_5 = trip_miles / 5.
- Platform: categorical; reference = Uber.
- Pickup borough: categorical; reference = Manhattan.
- Keep Other/Unknown as a borough category.
- Pickup hour: categorical; reference = 12.
- Pickup weekday: categorical; reference = Monday.
- Year: categorical; reference = 2022.
- Month: categorical; reference = 1.

## Models

Both models use ordinary logistic regression with an intercept.

- Baseline: fare_10 + miles_5 + platform + year + month.
- Full: baseline + pickup_borough_model + pickup_hour + pickup_weekday.

Interpret coefficients as associations, not causal effects.

## Train/test split

- Read monthly files in chronological order.
- Training set: 80%; test set: 20%.
- Stratify by tip_positive.
- Random seed: 405.
- Save the split and use it for both models and both teammates.
- Fit models on training data and evaluate on test data.
- This split evaluates held-out trips within the 2022-2025 period.

## Outputs

- Model tables: coefficients, standard errors, odds ratios,
  and 95% confidence intervals.
- Test predictions: record ID, actual label, baseline probability,
  and full-model probability.
- Robustness checks: follow the rules agreed by the whole group.

## Saved split

- File: /workspace/xyang666/nyc_tipping_A/data/group_a_split.parquet
- Method: pandas groupby("tip_positive").sample(frac=0.2, random_state=405).
- Training rows: 3,708,753.
- Test rows: 927,189.
- Columns: sample_file, sample_row, tip_positive, split.
- sample_file identifies the monthly shared v1 sample file.
- sample_row is the zero-based row position in that file,
  assigned before filtering valid_for_primary_model.
- split is either train or test.
- Both models and both teammates should use this saved split.
