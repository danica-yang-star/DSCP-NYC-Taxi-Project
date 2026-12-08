import pandas as pd

folder = "/workspace/yli2955/dscp_nyc_taxi_shared/v1/samples/"

columns = [
    "tips",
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

months_checked = 0
total = 0
positive_total = 0
label_errors = 0
month_errors = 0
missing = pd.Series(0, index=columns, dtype="int64")

print("Year Month Group_A_rows Positive_tips")

for year in range(2022, 2026):
    for month in range(1, 13):
        filename = f"model_sample_{year}-{month:02d}.parquet"

        data = pd.read_parquet(
            folder + filename,
            columns=columns + ["valid_for_primary_model"],
            engine="pyarrow",
            use_threads=False
        )

        month_errors += (
            (data["year"] != year) | (data["month"] != month)
        ).sum()

        data = data[data["valid_for_primary_model"] == True]

        n = len(data)
        positive = data["tip_positive"].sum()

        total += n
        positive_total += positive
        missing += data[columns].isna().sum()

        label_errors += (
            data["tip_positive"] != (data["tips"] > 0)
        ).sum()

        months_checked += 1
        print(year, month, n, positive)

print("\nMonths checked:", months_checked)
print("Group A total:", total)
print("Positive tips:", positive_total)
print("Positive tip rate:", positive_total / total)

print("\nMissing values:")
print(missing)

print("\nTip label errors:", label_errors)
print("File-month errors:", month_errors)
