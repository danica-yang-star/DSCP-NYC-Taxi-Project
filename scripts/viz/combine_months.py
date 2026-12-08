"""Combine the 48 monthly aggregate tables into the final tables used for the figures.

Counts and sums are added across months. The median tip-to-fare ratio of tipped
trips is read from the summed histogram, interpolating linearly inside the bin
that contains the middle trip.

Outputs in --out-dir:
  zone_stats_full.csv   one row per pickup zone: overall and per-platform tip rate,
                        median ratio among tipped trips, ratio of sums
  fare_curve_full.csv   group (ALL, JFK, LGA) x $5 fare band: tip rate, median ratio
  hour_weekday_full.csv weekday x hour, all platforms and per platform: tip rate
  od_flows_full.csv     pickup zone x dropoff zone: trips, tip rate, ratio of sums
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate_month import FARE_BIN_WIDTH, RATIO_BIN_WIDTH, RATIO_OVERFLOW_BIN

EXPECTED_MONTHS = 48


def read_all(agg_dir: Path, prefix: str) -> pd.DataFrame:
    files = sorted(agg_dir.glob(f"{prefix}_*.csv"))
    if len(files) != EXPECTED_MONTHS:
        print(
            f"WARNING: {prefix}: found {len(files)} monthly files, expected {EXPECTED_MONTHS}"
        )
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def hist_median(hist: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Median ratio per group from a histogram with columns keys + ratio_bin + n_tipped."""

    def one(group: pd.DataFrame) -> float:
        group = group.sort_values("ratio_bin")
        counts = group["n_tipped"].to_numpy(dtype=float)
        cumulative = np.cumsum(counts)
        half = cumulative[-1] / 2
        i = int(np.searchsorted(cumulative, half))
        before = cumulative[i - 1] if i > 0 else 0.0
        bin_index = int(group["ratio_bin"].iloc[i])
        if bin_index >= RATIO_OVERFLOW_BIN:
            return float(RATIO_OVERFLOW_BIN * RATIO_BIN_WIDTH)
        return (bin_index + (half - before) / counts[i]) * RATIO_BIN_WIDTH

    summed = hist.groupby(keys + ["ratio_bin"], as_index=False)["n_tipped"].sum()
    return summed.groupby(keys).apply(one, include_groups=False).rename("median_ratio")


def add_rates(frame: pd.DataFrame) -> pd.DataFrame:
    frame["tip_rate"] = frame["n_tipped"] / frame["n_trips"]
    if "tip_sum_tipped" in frame:
        frame["ratio_of_sums"] = frame["tip_sum_tipped"] / frame["fare_sum_tipped"]
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agg-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    count_cols = ["n_trips", "n_tipped", "tip_sum_tipped", "fare_sum_tipped"]

    # Zones: overall, then one set of columns per platform.
    zone_counts = read_all(args.agg_dir, "zone_counts")
    zone_hist = read_all(args.agg_dir, "zone_ratio_hist")
    zones = add_rates(zone_counts.groupby("PULocationID")[count_cols].sum())
    zones = zones.join(hist_median(zone_hist, ["PULocationID"]))
    for platform in sorted(zone_counts["platform"].unique()):
        part = add_rates(
            zone_counts[zone_counts["platform"] == platform]
            .groupby("PULocationID")[count_cols]
            .sum()
        )
        part = part.join(
            hist_median(zone_hist[zone_hist["platform"] == platform], ["PULocationID"])
        )
        part = part[["n_trips", "n_tipped", "tip_rate", "median_ratio"]]
        zones = zones.join(part.add_prefix(f"{platform}_"))
    zones.reset_index().to_csv(out / "zone_stats_full.csv", index=False)

    # Fare bands.
    fare = add_rates(
        read_all(args.agg_dir, "fare_counts")
        .groupby(["group", "fare_bin"])[["n_trips", "n_tipped"]]
        .sum()
    )
    fare = fare.join(
        hist_median(read_all(args.agg_dir, "fare_ratio_hist"), ["group", "fare_bin"])
    )
    fare = fare.reset_index()
    fare.insert(2, "fare_low", fare["fare_bin"] * FARE_BIN_WIDTH)
    fare.to_csv(out / "fare_curve_full.csv", index=False)

    # Hour x weekday, all platforms and per platform.
    hw = read_all(args.agg_dir, "hour_weekday")
    keys = ["pickup_weekday", "pickup_hour"]
    all_platforms = (
        hw.groupby(keys)[["n_trips", "n_tipped"]]
        .sum()
        .reset_index()
        .assign(platform="ALL")
    )
    per_platform = (
        hw.groupby(["platform"] + keys)[["n_trips", "n_tipped"]].sum().reset_index()
    )
    add_rates(pd.concat([all_platforms, per_platform], ignore_index=True)).to_csv(
        out / "hour_weekday_full.csv", index=False
    )

    # Origin-destination flows.
    od = add_rates(
        read_all(args.agg_dir, "od_counts")
        .groupby(["PULocationID", "DOLocationID"])[count_cols]
        .sum()
    )
    od.reset_index().to_csv(out / "od_flows_full.csv", index=False)

    print(
        f"model-eligible trips: {int(zones['n_trips'].sum()):,} (expected 927,013,004)"
    )
    print(f"tipped trips (Group B population): {int(zones['n_tipped'].sum()):,}")
    print(f"zones: {len(zones)}, OD pairs: {len(od):,}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
