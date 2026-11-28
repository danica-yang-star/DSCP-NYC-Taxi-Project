import pandas as pd

folder = "/workspace/yli2955/dscp_nyc_taxi_shared/v1/samples/"

data = pd.read_parquet(
    folder + "model_sample_2022-01.parquet",
    engine="pyarrow",
    use_threads=False
)

data = data[data["valid_for_primary_model"] == True]

categories = [
    "platform",
    "pickup_borough_model",
    "pickup_hour",
    "pickup_weekday",
    "year",
    "month"
]

columns = [
    "tip_positive",
    "base_passenger_fare",
    "trip_miles"
] + categories

print("Group A rows in January 2022:", len(data))

print("\nVariable types:")
print(data[columns].dtypes)

print("\nMissing values:")
print(data[columns].isna().sum())

print("\nCategory values:")
for name in categories:
    print(name, data[name].unique())
