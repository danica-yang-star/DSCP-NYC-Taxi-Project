"""Aggregate one month of the full cleaned data into small tables for the figures.

Run once per monthly file (one Slurm array task per month). Only trips with
valid_for_primary_model == True are used, the same population as the models.

Outputs (CSV, written to --out-dir, file names end with the month):
  zone_counts_<m>.csv      PULocationID x platform: trips, tipped trips, tip and fare sums
  zone_ratio_hist_<m>.csv  PULocationID x platform x ratio_bin: tipped-trip counts
  fare_counts_<m>.csv      group x fare_bin: trips, tipped trips   (group = ALL, JFK, LGA)
  fare_ratio_hist_<m>.csv  group x fare_bin x ratio_bin: tipped-trip counts
  hour_weekday_<m>.csv     platform x weekday x hour: trips, tipped trips
  od_counts_<m>.csv        PULocationID x DOLocationID: trips, tipped trips, tip and fare sums

Medians cannot be added across months, so the tip-to-fare ratio of tipped trips
is stored as a histogram (bin width RATIO_BIN_WIDTH). Monthly histograms are
summed later and the median is read from the combined histogram.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RATIO_BIN_WIDTH = 0.002  # 0.2 percentage points; median error is at most half a bin
RATIO_OVERFLOW_BIN = 500  # ratios of 100% or more share one bin
FARE_BIN_WIDTH = 5.0  # dollars
FARE_OVERFLOW_BIN = 30  # fares of $150 or more share one bin
AIRPORTS = {132: "JFK", 138: "LGA"}

COLUMNS = [
    "valid_for_primary_model",
    "PULocationID",
    "DOLocationID",
    "platform",
    "pickup_weekday",
    "pickup_hour",
    "base_passenger_fare",
    "tips",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    month = args.input.stem.split("_")[-1]  # model_full_2022-01 -> 2022-01
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    trips = pq.read_table(args.input, columns=COLUMNS).to_pandas()
    raw_rows = len(trips)
    trips = trips[trips["valid_for_primary_model"]].drop(
        columns="valid_for_primary_model"
    )

    tipped = trips["tips"].to_numpy() > 0
    trips["tipped"] = tipped
    trips["tip_if_tipped"] = np.where(tipped, trips["tips"], 0.0)
    trips["fare_if_tipped"] = np.where(tipped, trips["base_passenger_fare"], 0.0)
    trips["fare_bin"] = np.minimum(
        (trips["base_passenger_fare"] // FARE_BIN_WIDTH).astype("int16"),
        FARE_OVERFLOW_BIN,
    )

    sums = {
        "n_trips": ("tips", "size"),
        "n_tipped": ("tipped", "sum"),
        "tip_sum_tipped": ("tip_if_tipped", "sum"),
        "fare_sum_tipped": ("fare_if_tipped", "sum"),
    }

    # Zone tables (split by platform so the maps can be checked per platform).
    trips.groupby(["PULocationID", "platform"], observed=True).agg(
        **sums
    ).reset_index().to_csv(out / f"zone_counts_{month}.csv", index=False)

    # Ratio histograms use tipped trips only.
    tip_rows = trips[tipped].copy()
    ratio = tip_rows["tips"].to_numpy() / tip_rows["base_passenger_fare"].to_numpy()
    tip_rows["ratio_bin"] = np.minimum(
        (ratio / RATIO_BIN_WIDTH).astype("int32"), RATIO_OVERFLOW_BIN
    )

    tip_rows.groupby(
        ["PULocationID", "platform", "ratio_bin"], observed=True
    ).size().rename("n_tipped").reset_index().to_csv(
        out / f"zone_ratio_hist_{month}.csv", index=False
    )

    # Fare-band tables: all trips pooled, plus the two airports.
    def by_group(frame):
        airport = frame["PULocationID"].map(AIRPORTS)
        return [
            ("ALL", frame),
            *[(name, frame[airport == name]) for name in AIRPORTS.values()],
        ]

    fare_counts, fare_hist = [], []
    for group, part in by_group(trips):
        table = part.groupby("fare_bin").agg(
            n_trips=("tips", "size"), n_tipped=("tipped", "sum")
        )
        fare_counts.append(table.reset_index().assign(group=group))
    for group, part in by_group(tip_rows):
        table = part.groupby(["fare_bin", "ratio_bin"]).size().rename("n_tipped")
        fare_hist.append(table.reset_index().assign(group=group))
    pd.concat(fare_counts).to_csv(out / f"fare_counts_{month}.csv", index=False)
    pd.concat(fare_hist).to_csv(out / f"fare_ratio_hist_{month}.csv", index=False)

    trips.groupby(["platform", "pickup_weekday", "pickup_hour"], observed=True).agg(
        n_trips=("tips", "size"), n_tipped=("tipped", "sum")
    ).reset_index().to_csv(out / f"hour_weekday_{month}.csv", index=False)

    trips.groupby(["PULocationID", "DOLocationID"], observed=True).agg(
        **sums
    ).reset_index().to_csv(out / f"od_counts_{month}.csv", index=False)

    print(
        f"{month}: raw rows {raw_rows:,}, model-eligible {len(trips):,}, "
        f"tipped {int(tipped.sum()):,}"
    )


if __name__ == "__main__":
    main()
