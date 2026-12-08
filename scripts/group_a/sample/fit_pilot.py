import pandas as pd
import statsmodels.formula.api as smf

folder = "/workspace/yli2955/dscp_nyc_taxi_shared/v1/samples/"

split_data = pd.read_parquet("../data/group_a_split.parquet")

pilot = split_data[split_data["split"] == "train"].sample(
    n=100000,
    random_state=405
)

del split_data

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

for filename in sorted(pilot["sample_file"].unique()):
    rows = pilot.loc[
        pilot["sample_file"] == filename, "sample_row"
    ]

    monthly_data = pd.read_parquet(
        folder + filename,
        columns=columns,
        engine="pyarrow",
        use_threads=False
    )

    parts.append(monthly_data.iloc[rows.to_numpy()])

data = pd.concat(parts, ignore_index=True)
del parts, pilot

data["tip_positive"] = data["tip_positive"].astype(int)
data["fare_10"] = data["base_passenger_fare"] / 10
data["miles_5"] = data["trip_miles"] / 5

print("Pilot training rows:", len(data))
print("\nBorough and response counts:")
print(pd.crosstab(data["pickup_borough_model"], data["tip_positive"]))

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

print("\nBASELINE MODEL")
baseline = smf.logit(
    baseline_formula, data=data
).fit(maxiter=100)
print(baseline.summary())

print("\nFULL MODEL")
full = smf.logit(
    full_formula, data=data
).fit(maxiter=100)
print(full.summary())
