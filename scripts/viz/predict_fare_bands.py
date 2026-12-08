"""Group B model predictions vs observed tips, by $5 fare band, for one month.

Applies the frozen Group B full-population main-effects model (M1),

    log(tip) ~ log_fare + log1p_miles + hour + weekday + year_centered + month
               + borough + platform,

to every eligible positive-tip trip in one monthly file, using the coefficients
in Group B's effect table (same reference levels and coding as
src/group_b/population_pipeline.py). For each fare band it writes

  n_tipped        tipped trips
  tip_sum         observed tips
  fare_sum        base fares
  pred_mean_sum   predicted mean tips   (Duan smearing * exp(xb))

so that, per band, observed tip share (tip_sum / fare_sum) can be compared with
the model-predicted share (pred_mean_sum / fare_sum). All outputs are additive
across months; combine_predictions.py sums them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

FARE_BIN_WIDTH = 5.0
FARE_OVERFLOW_BIN = 30  # $150 and above

COLUMNS = [
    "year", "month", "pickup_hour", "pickup_weekday", "pickup_borough_model",
    "platform", "base_passenger_fare", "trip_miles", "tips",
]
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
BOROUGHS = ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")


def load_coefficients(path):
    table = pd.read_csv(path)
    return dict(zip(table["term"], table["estimate_log_scale"]))


def linear_predictor(frame, coef):
    xb = np.full(len(frame), coef["Intercept"])
    hours = frame["pickup_hour"].to_numpy()
    for hour in range(1, 24):
        xb += coef[f"C(pickup_hour, Treatment(reference=0))[T.{hour}]"] * (hours == hour)
    weekdays = frame["pickup_weekday"].astype(str).to_numpy()
    for day in WEEKDAYS[1:]:
        xb += coef[f'C(pickup_weekday, Treatment(reference="Monday"))[T.{day}]'] * (weekdays == day)
    months = frame["month"].to_numpy()
    for month in range(2, 13):
        xb += coef[f"C(month, Treatment(reference=1))[T.{month}]"] * (months == month)
    borough = frame["pickup_borough_model"].astype(str).to_numpy()
    borough = np.where(np.isin(borough, BOROUGHS), borough, "Manhattan")
    for value in BOROUGHS[1:]:
        xb += coef[f'C(borough_for_model, Treatment(reference="Manhattan"))[T.{value}]'] * (borough == value)
    is_lyft = frame["platform"].astype(str).to_numpy() == "Lyft"
    xb += coef['C(platform, Treatment(reference="Uber"))[T.Lyft]'] * is_lyft
    xb += coef["log_fare"] * np.log(frame["base_passenger_fare"].to_numpy(dtype=float))
    xb += coef["log1p_miles"] * np.log1p(frame["trip_miles"].to_numpy(dtype=float))
    xb += coef["year_centered"] * (frame["year"].to_numpy(dtype=float) - 2022.0)
    return xb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="one monthly cleaned Parquet file")
    parser.add_argument("--coef", required=True, help="Group B effect_table_population.csv")
    parser.add_argument("--model-json", required=True, help="Group B main_effects_population.json")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    coef = load_coefficients(args.coef)
    smearing = json.loads(Path(args.model_json).read_text())["smearing_factor"]

    flt = (ds.field("valid_for_primary_model") == True) & (ds.field("tips") > 0)
    frame = ds.dataset(args.input, format="parquet").to_table(columns=COLUMNS, filter=flt).to_pandas()
    fare = frame["base_passenger_fare"].to_numpy(dtype=float)

    frame["fare_bin"] = np.minimum((fare // FARE_BIN_WIDTH).astype("int16"), FARE_OVERFLOW_BIN)
    frame["pred_mean"] = smearing * np.exp(linear_predictor(frame, coef))

    tag = Path(args.input).stem.split("_")[-1]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sums = frame.groupby("fare_bin").agg(
        n_tipped=("tips", "size"),
        tip_sum=("tips", "sum"),
        fare_sum=("base_passenger_fare", "sum"),
        pred_mean_sum=("pred_mean", "sum"),
    )
    sums.to_csv(out / f"pred_fare_sums_{tag}.csv")
    print(f"{tag}: {len(frame):,} tipped trips; observed mean tip {frame['tips'].mean():.3f}, "
          f"predicted {frame['pred_mean'].mean():.3f}")


if __name__ == "__main__":
    main()
