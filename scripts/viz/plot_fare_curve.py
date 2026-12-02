"""Tipping by fare: share of trips with a tip, and Group B model vs observed tip share.

Left panel: share of trips with a tip in each $5 fare band (all model-eligible trips).
Right panel: among tipped trips, total tips / total base fares in each band,
observed vs predicted by the Group B full-population model applied to every
tipped trip (predict_fare_bands.py, with all predictors and Duan smearing).
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

TEXT = "#222222"
GRID = "#e6e6e6"
DATA = "#257de0"
MODEL = "#f47230"
FARE_MIN, FARE_MAX = 5, 150

plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "text.color": TEXT})


def style(ax, ylabel, ylim, step):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_formatter(lambda v, _: f"${v:.0f}")
    ax.set_xticks(range(20, FARE_MAX, 20))
    ax.set_xlim(FARE_MIN, FARE_MAX + 25)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Base fare (each point is a $5 band)")
    ax.set_ylabel(ylabel)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fare", type=Path, required=True, help="final/fare_curve_full.csv"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--pred", type=Path, required=True, help="pred_fare_curve_full.csv"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    f = pd.read_csv(args.fare)
    f = f[
        (f["group"] == "ALL") & (f["fare_low"] >= FARE_MIN) & (f["fare_low"] < FARE_MAX)
    ].copy()
    f["fare_mid"] = f["fare_low"] + 2.5
    f = f.sort_values("fare_mid")

    p = pd.read_csv(args.pred)
    p = p[(p["fare_low"] >= FARE_MIN) & (p["fare_low"] < FARE_MAX)].copy()
    p["fare_mid"] = p["fare_low"] + 2.5
    p = p.sort_values("fare_mid")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    ax = axes[0]
    style(ax, "Share of trips with a tip", (0, 0.4), 0.05)
    ax.plot(
        f["fare_mid"],
        f["tip_rate"],
        color=DATA,
        linewidth=2,
        marker="o",
        markersize=5,
        markeredgecolor="white",
        zorder=3,
    )
    ax.set_title("Whether riders tip: rises with fare", fontsize=14, loc="left")

    ax = axes[1]
    style(ax, "Total tips as % of total base fares\n(tipped trips)", (0.10, 0.32), 0.02)
    ax.plot(p["fare_mid"], p["predicted_share"], color=MODEL, linewidth=2,
            linestyle="--", zorder=2)
    ax.plot(p["fare_mid"], p["observed_share"], color=DATA, linewidth=2, marker="o",
            markersize=5, markeredgecolor="white", zorder=3)
    last = p.iloc[-1]
    ax.annotate("Observed", (last["fare_mid"], last["observed_share"]),
                xytext=(8, 6), textcoords="offset points", fontsize=11, va="center")
    ax.annotate("Group B model\n(predicted)", (last["fare_mid"], last["predicted_share"]),
                xytext=(8, -6), textcoords="offset points", fontsize=11, va="center")
    ax.set_title("How much tippers give: observed vs model", fontsize=14, loc="left")

    fig.suptitle(
        "Pricier rides are tipped more often; the model's predicted tip share falls faster than observed",
        fontsize=16, fontweight="bold", x=0.01, ha="left", y=1.0,
    )
    fig.text(
        0.01, 0.945,
        "NYC Uber/Lyft trips 2022-2025, model-eligible trips. Right: Group B log-normal model "
        "(all predictors, Duan smearing) applied to every tipped trip, summed by fare band.",
        fontsize=10.5, color="#555555", ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / "fare_curve.png", dpi=200, bbox_inches="tight")

    for lo in (5, 10, 15, 20, 30, 50, 100, 145):
        a = f[f["fare_low"] == lo].iloc[0]
        b = p[p["fare_low"] == lo].iloc[0]
        print(f"${lo:>3}-{lo + 5}: tip rate {a['tip_rate']:.1%}, observed share "
              f"{b['observed_share']:.1%}, predicted share {b['predicted_share']:.1%}")

if __name__ == "__main__":
    main()
