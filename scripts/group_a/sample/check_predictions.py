import pandas as pd

predictions = pd.read_parquet(
    "../results/group_a_test_predictions.parquet"
)

split_data = pd.read_parquet("../data/group_a_split.parquet")
expected = split_data[split_data["split"] == "test"]

keys = ["sample_file", "sample_row"]

check = predictions.merge(
    expected[keys + ["tip_positive"]],
    on=keys,
    how="outer",
    suffixes=("_export", "_split"),
    indicator=True,
    validate="one_to_one"
)

print("Prediction rows:", len(predictions))
print("Expected test rows:", len(expected))
print("Positive tips:", predictions["tip_positive"].sum())

print("\nMissing values:")
print(predictions.isna().sum())

print("\nAll rows match the saved test set:")
print((check["_merge"] == "both").all())

print("\nAll labels match:")
print((
    check["tip_positive_export"].notna()
    & check["tip_positive_split"].notna()
    & (check["tip_positive_export"] == check["tip_positive_split"])
).all())

print("\nValid probabilities:")
for column in ["baseline_probability", "full_probability"]:
    print(column, predictions[column].between(0, 1).all())
