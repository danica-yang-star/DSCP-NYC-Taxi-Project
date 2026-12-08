import pandas as pd

folder = "/workspace/yli2955/dscp_nyc_taxi_shared/v1/samples/"
parts = []

for year in range(2022, 2026):
    for month in range(1, 13):
        filename = f"model_sample_{year}-{month:02d}.parquet"

        data = pd.read_parquet(
            folder + filename,
            columns=["tip_positive", "valid_for_primary_model"],
            engine="pyarrow",
            use_threads=False
        )

        data["sample_file"] = filename
        data["sample_row"] = range(len(data))

        data = data[data["valid_for_primary_model"] == True]

        parts.append(
            data[["sample_file", "sample_row", "tip_positive"]]
        )

split_data = pd.concat(parts, ignore_index=True)
del parts

test_index = split_data.groupby("tip_positive").sample(
    frac=0.2,
    random_state=405
).index

split_data["split"] = "train"
split_data.loc[test_index, "split"] = "test"

split_data.to_parquet(
    "../data/group_a_split.parquet",
    index=False
)

print("Total rows:", len(split_data))

for name in ["train", "test"]:
    subset = split_data[split_data["split"] == name]

    print("\nSet:", name)
    print("Rows:", len(subset))
    print("Positive tips:", subset["tip_positive"].sum())
    print("Positive tip rate:", subset["tip_positive"].mean())

print("\nSaved: ../data/group_a_split.parquet")
