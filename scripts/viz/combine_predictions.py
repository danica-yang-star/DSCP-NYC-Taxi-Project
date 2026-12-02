"""Sum the 48 monthly pred_fare_sums_*.csv files into one fare-band table."""

import argparse
from pathlib import Path

import pandas as pd

FARE_BIN_WIDTH = 5.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agg-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    files = sorted(args.agg_dir.glob("pred_fare_sums_*.csv"))
    total = pd.concat(pd.read_csv(f) for f in files).groupby("fare_bin").sum()
    total.insert(0, "fare_low", total.index * FARE_BIN_WIDTH)
    total["observed_share"] = total["tip_sum"] / total["fare_sum"]
    total["predicted_share"] = total["pred_mean_sum"] / total["fare_sum"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    total.to_csv(args.out)
    n = total["n_tipped"].sum()
    print(f"{len(files)} months, {n:,} tipped trips; observed mean tip "
          f"{total['tip_sum'].sum() / n:.3f}, predicted {total['pred_mean_sum'].sum() / n:.3f}")


if __name__ == "__main__":
    main()
