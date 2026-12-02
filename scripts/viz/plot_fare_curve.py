"""Tipping by fare: share of trips with a tip, and tip as % of fare among tipped trips.

Left panel: share of trips with a tip in each $5 fare band (all model-eligible trips).
Right panel: median tip / base fare among tipped trips in each band, with the line
implied by the Group B full-population model. The model says
log(tip) = ... + e * log(fare), so tip / fare is proportional to fare ** (e - 1)
with all other predictors held fixed. The line is anchored to the observed median
in --anchor-band; only its shape comes from the model. The shaded band uses the
95% confidence interval of e.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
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
    parser.add_argument("--elasticity", type=float, default=0.8317376910860924)
    parser.add_argument("--elasticity-low", type=float, default=0.8192587066344773)
    parser.add_argument("--elasticity-high", type=float, default=0.8442166755377075)
    parser.add_argument(
        "--anchor-band", type=float, default=20.0, help="fare_low of anchor band"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    f = pd.read_csv(args.fare)
    f = f[
        (f["group"] == "ALL") & (f["fare_low"] >= FARE_MIN) & (f["fare_low"] < FARE_MAX)
    ].copy()
    f["fare_mid"] = f["fare_low"] + 2.5
    f = f.sort_values("fare_mid")

    anchor = f[f["fare_low"] == args.anchor_band].iloc[0]
    x = np.linspace(FARE_MIN + 2.5, FARE_MAX - 2.5, 200)

    def implied(e):
        return anchor["median_ratio"] * (x / anchor["fare_mid"]) ** (e - 1)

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
    style(ax, "Median tip as % of base fare\n(tipped trips)", (0.10, 0.32), 0.02)
    ax.fill_between(
        x,
        implied(args.elasticity_low),
        implied(args.elasticity_high),
        color=MODEL,
        alpha=0.18,
        linewidth=0,
        zorder=2,
    )
    ax.plot(
        x, implied(args.elasticity), color=MODEL, linewidth=2, linestyle="--", zorder=2
    )
    ax.plot(
        f["fare_mid"],
        f["median_ratio"],
        color=DATA,
        linewidth=2,
        marker="o",
        markersize=5,
        markeredgecolor="white",
        zorder=3,
    )
    last = f.iloc[-1]
    ax.annotate(
        "Observed",
        (last["fare_mid"], last["median_ratio"]),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=11,
        va="center",
    )
    ax.annotate(
        f"Single-elasticity\nmodel ({args.elasticity:.2f})",
        (x[-1], implied(args.elasticity)[-1]),
        xytext=(8, -4),
        textcoords="offset points",
        fontsize=11,
        va="center",
    )
    ax.set_title(
        "How much tippers give: drops below $20, then holds near 18%",
        fontsize=14,
        loc="left",
    )

    fig.suptitle(
        "Pricier rides are tipped more often; tip size falls to about 18% of the fare by $20, then holds",
        fontsize=16,
        fontweight="bold",
        x=0.01,
        ha="left",
        y=1.0,
    )
    fig.text(
        0.01,
        0.945,
        f"NYC Uber/Lyft trips 2022-2025, model-eligible trips. Model line: Group B full-population model "
        f"(tip ~ fare^{args.elasticity:.2f}), anchored at the \\${args.anchor_band:.0f}-"
        f"\\${args.anchor_band + 5:.0f} band; shading = 95% CI of the elasticity.",
        fontsize=10.5,
        color="#555555",
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / "fare_curve.png", dpi=200, bbox_inches="tight")

    for lo in (5, 10, 20, 50, 100, 145):
        row = f[f["fare_low"] == lo].iloc[0]
        model = anchor["median_ratio"] * (row["fare_mid"] / anchor["fare_mid"]) ** (
            args.elasticity - 1
        )
        print(
            f"${lo:>3}-{lo + 5}: tip rate {row['tip_rate']:.1%}, observed ratio "
            f"{row['median_ratio']:.1%}, model shape {model:.1%}"
        )


if __name__ == "__main__":
    main()
