import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

folder = "/workspace/yli2955/dscp_nyc_taxi_shared/v1/samples/"
split_data = pd.read_parquet("../data/group_a_split.parquet")

columns = [
    "tip_positive",
    "base_passenger_fare",
    "trip_miles",
    "platform",
    "pickup_borough_model",
    "pickup_hour",
    "pickup_weekday",
    "year",
    "month"
]

parts = []

for filename in sorted(split_data["sample_file"].unique()):
    selected = split_data[split_data["sample_file"] == filename]

    monthly_data = pd.read_parquet(
        folder + filename,
        columns=columns,
        engine="pyarrow",
        use_threads=False
    )

    part = monthly_data.iloc[
        selected["sample_row"].to_numpy()
    ].copy()

    if not np.array_equal(
        part["tip_positive"].to_numpy(),
        selected["tip_positive"].to_numpy()
    ):
        raise ValueError("Split labels do not match: " + filename)

    part["sample_file"] = filename
    part["sample_row"] = selected["sample_row"].to_numpy()
    part["split"] = selected["split"].to_numpy()
    parts.append(part)

data = pd.concat(parts, ignore_index=True)
del parts, split_data, monthly_data, part, selected

data["tip_positive"] = data["tip_positive"].astype(int)
data["fare_10"] = data["base_passenger_fare"] / 10
data["miles_5"] = data["trip_miles"] / 5

train = data[data["split"] == "train"].copy()
test = data[data["split"] == "test"].copy()
del data

print("Training rows:", len(train))
print("Test rows:", len(test))

print("\nTraining borough and response counts:")
print(pd.crosstab(train["pickup_borough_model"], train["tip_positive"]))

baseline_formula = (
    "tip_positive ~ fare_10 + miles_5"
    " + C(platform, Treatment(reference='Uber'))"
    " + C(year, Treatment(reference=2022))"
    " + C(month, Treatment(reference=1))"
)

full_formula = baseline_formula + (
    " + C(pickup_borough_model, Treatment(reference='Manhattan'))"
    " + C(pickup_hour, Treatment(reference=12))"
    " + C(pickup_weekday, Treatment(reference='Monday'))"
)

predictions = test[
    ["sample_file", "sample_row", "tip_positive"]
].copy()

for name, formula in [
    ("baseline", baseline_formula),
    ("full", full_formula)
]:
    print("\nMODEL:", name)

    result = smf.logit(
        formula, data=train, missing="raise"
    ).fit(maxiter=100)

    print(result.summary())

    if not result.mle_retvals["converged"] or result.nobs != len(train):
        raise RuntimeError(name + ": check convergence and training rows")

    ci = result.conf_int()

    table = pd.DataFrame({
        "coefficient": result.params,
        "std_error": result.bse,
        "p_value": result.pvalues,
        "coef_ci_lower": ci[0],
        "coef_ci_upper": ci[1]
    })

    table["odds_ratio"] = np.exp(table["coefficient"])
    table["or_ci_lower"] = np.exp(table["coef_ci_lower"])
    table["or_ci_upper"] = np.exp(table["coef_ci_upper"])

    table.to_csv(
        f"reports/group_a/sample/group_a_{name}_results.csv",
        index_label="term"
    )

    predictions[name + "_probability"] = np.asarray(
        result.predict(test)
    )

    print("Saved results and calculated test probabilities:", name)
    del result

predictions.to_parquet(
    "../results/group_a_test_predictions.parquet",
    index=False
)

print("\nPrediction rows:", len(predictions))
print("Saved: ../results/group_a_test_predictions.parquet")
