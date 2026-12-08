"""JFK vs LaGuardia pickups compared within the same $5 fare bands.

Left panel: share of trips with a tip. Right panel: median tip as % of base fare
among tipped trips. All NYC pickups are drawn in grey for reference. Comparing
within fare bands removes the difference in trip length between the two airports
(JFK rides are longer and dearer, and tip size falls as fare rises).
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

TEXT = "#222222"
GRID = "#e6e6e6"
LINES = {  # group -> (label, colour, linestyle, marker)
    "LGA": ("LaGuardia", "#f47230", "-", "o"),
    "JFK": ("JFK", "#257de0", "-", "o"),
    "ALL": ("All NYC pickups", "#8a8a8a", "--", None),
}
FARE_MIN, FARE_MAX = 10, 150  # dollars; bands outside are sparse at the airports

plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "text.color": TEXT})


def style(ax, ylabel, ylim):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_formatter(lambda v, _: f"${v:.0f}")
    ax.set_xlabel("Base fare (each point is a $5 band)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_xlim(FARE_MIN, FARE_MAX + 22)
    ax.set_xticks(range(20, FARE_MAX, 20))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fare", type=Path, required=True, help="final/fare_curve_full.csv"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    f = pd.read_csv(args.fare)
    f = f[(f["fare_low"] >= FARE_MIN) & (f["fare_low"] < FARE_MAX)].copy()
    f["fare_mid"] = f["fare_low"] + 2.5

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    panels = [
        (
            axes[0],
            "tip_rate",
            "Share of trips with a tip",
            (0, 0.5),
            "Whether riders tip",
        ),
        (
            axes[1],
            "median_ratio",
            "Median tip as % of base fare\n(tipped trips)",
            (0.15, 0.28),
            "How much tippers give",
        ),
    ]
    for ax, column, ylabel, ylim, title in panels:
        style(ax, ylabel, ylim)
        ends = []
        for group, (label, color, ls, marker) in LINES.items():
            part = f[f["group"] == group].sort_values("fare_mid")
            ax.plot(
                part["fare_mid"],
                part[column],
                color=color,
                linestyle=ls,
                linewidth=2,
                marker=marker,
                markersize=5,
                markeredgecolor="white",
                zorder=3,
            )
            last = part.iloc[-1]
            ends.append([last[column], label, last["fare_mid"]])
        # Spread end labels so they never overlap (minimum gap = 4% of the y-range).
        gap = 0.04 * (ylim[1] - ylim[0])
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
        for y, label, x in ends:
            ax.annotate(
                label,
                (x, y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=11,
                color=TEXT,
            )
        ax.set_title(title, fontsize=14, loc="left")

    # Headline numbers for the subtitle: average gap across the shared bands.
    wide = f.pivot(
        index="fare_low", columns="group", values=["tip_rate", "median_ratio"]
    )
    rate_gap = (wide["tip_rate"]["LGA"] - wide["tip_rate"]["JFK"]).mean()
    ratio_gap = (wide["median_ratio"]["LGA"] - wide["median_ratio"]["JFK"]).mean()

    fig.suptitle(
        "At the same fare, LaGuardia pickups tip more often than JFK pickups; tip size differs less",
        fontsize=16,
        fontweight="bold",
        x=0.01,
        ha="left",
        y=1.02,
    )
    fig.text(
        0.01,
        0.955,
        f"Averaged over \\${FARE_MIN}-\\${FARE_MAX} fare bands, LaGuardia is {rate_gap * 100:.0f} percentage "
        f"points higher in tip rate and {ratio_gap * 100:.1f} points higher in tip size. "
        "NYC Uber/Lyft trips 2022-2025.",
        fontsize=11,
        color="#555555",
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / "airports_by_fare.png", dpi=200, bbox_inches="tight")

    print(
        f"average LGA-JFK gap: tip rate {rate_gap * 100:.1f} pp, tip size {ratio_gap * 100:.1f} pp"
    )
    table = wide.loc[[15, 30, 50, 75, 100]].round(3)
    print(table.to_string())


if __name__ == "__main__":
    main()
