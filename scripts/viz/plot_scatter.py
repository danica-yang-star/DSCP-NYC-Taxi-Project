"""Zone scatter: share of trips with a tip (x) vs median tip as % of fare among tippers (y).

Both axes use the same 0-40% scale, so the wide horizontal spread and the narrow
vertical band can be compared directly. One dot per pickup zone; dot area is
proportional to the zone's trips. Zones below the same data threshold as the maps
are left out.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

TEXT = "#222222"
GRID = "#e6e6e6"
# Validated categorical slots 1-3 (all-pairs CVD and normal-vision checks pass).
GROUPS = {
    "Manhattan": ("#257de0", "o"),
    "Other boroughs": ("#f47230", "s"),
    "Airports (JFK, LaGuardia)": ("#00b894", "D"),
}
AIRPORTS = {132, 138}

plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "text.color": TEXT})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--zones", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-trips", type=int, default=5000)
    parser.add_argument("--min-tipped", type=int, default=1000)
    parser.add_argument("--label-each-end", type=int, default=2)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = gpd.read_file(args.zones)[
        ["LocationID", "zone", "borough"]
    ].drop_duplicates("LocationID")
    z = pd.read_csv(args.stats).merge(
        names, left_on="PULocationID", right_on="LocationID"
    )
    z = z[(z["n_trips"] >= args.min_trips) & (z["n_tipped"] >= args.min_tipped)].copy()
    z["group"] = np.where(
        z["PULocationID"].isin(AIRPORTS),
        "Airports (JFK, LaGuardia)",
        np.where(z["borough"] == "Manhattan", "Manhattan", "Other boroughs"),
    )
    z["size"] = 8 + 160 * np.sqrt(z["n_trips"] / z["n_trips"].max())

    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.8)
    for group, (color, marker) in GROUPS.items():
        part = z[z["group"] == group]
        ax.scatter(
            part["tip_rate"],
            part["median_ratio"],
            s=part["size"],
            c=color,
            marker=marker,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )

    # Label the airports plus the zones with the lowest and highest tip rates. Labels sit
    # in the empty space above (high end) or below (low end) the cloud, joined by a line.
    others = z[~z["PULocationID"].isin(AIRPORTS)].sort_values("tip_rate")
    low = others.head(args.label_each_end)
    high = others.tail(args.label_each_end)
    placements = []
    for k, (_, row) in enumerate(low.iterrows()):
        placements.append((row, row["tip_rate"] + 0.02 * k, 0.12 - 0.022 * k))
    for k, (_, row) in enumerate(high.iloc[::-1].iterrows()):
        placements.append((row, row["tip_rate"] - 0.02 * k, 0.30 + 0.022 * k))
    for pid, ty in ((138, 0.27), (132, 0.13)):
        row = z[z["PULocationID"] == pid]
        if not row.empty:
            row = row.iloc[0]
            placements.append((row, row["tip_rate"], ty))
    for row, tx, ty in placements:
        ax.annotate(
            row["zone"].split("/")[0].replace(" Airport", ""),
            (row["tip_rate"], row["median_ratio"]),
            xytext=(tx, ty),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=11,
            arrowprops={
                "arrowstyle": "-",
                "color": "#888888",
                "linewidth": 0.8,
                "shrinkB": 4,
            },
            path_effects=[pe.withStroke(linewidth=3, foreground="white")],
            zorder=4,
        )
    labelled = pd.DataFrame([row for row, _, _ in placements])

    # Shade the band that every zone's tip size falls in.
    ax.axhspan(z.median_ratio.min(), z.median_ratio.max(), color="#f2f2f2", zorder=1)
    ax.text(
        0.012,
        z.median_ratio.max() + 0.006,
        "all zones' tip size falls in this band",
        ha="left",
        fontsize=10,
        color="#555555",
    )

    ax.set_xlim(0, 0.42)
    ax.set_ylim(0, 0.42)
    ax.set_aspect("equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.set_xlabel("Share of trips with a tip (whether riders tip)")
    ax.set_ylabel("Median tip as % of base fare, tipped trips\n(how much tippers give)")

    xr = f"{z.tip_rate.min():.0%}-{z.tip_rate.max():.0%}"
    yr = f"{z.median_ratio.min():.0%}-{z.median_ratio.max():.0%}"
    ax.set_title(
        f"Across {len(z)} pickup zones, tip rate spans {xr} but tip size stays {yr}",
        fontsize=15,
        fontweight="bold",
        loc="left",
        pad=14,
    )

    handles = [
        Line2D(
            [],
            [],
            marker=m,
            color="none",
            markerfacecolor=c,
            markeredgecolor="white",
            markersize=10,
            label=g,
        )
        for g, (c, m) in GROUPS.items()
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        fontsize=12,
        title="Dot area = trips picked up",
        title_fontsize=11,
    )
    fig.text(
        0.01,
        0.01,
        "NYC Uber/Lyft trips 2022-2025, model-eligible trips only. "
        f"Zones with fewer than {args.min_trips:,} trips or {args.min_tipped:,} tipped trips omitted.",
        fontsize=10,
        color="#555555",
    )

    fig.savefig(
        args.out_dir / "scatter_tip_rate_vs_ratio.png", dpi=200, bbox_inches="tight"
    )
    print(
        f"zones plotted: {len(z)}; correlation (rate, ratio): "
        f"{z.tip_rate.corr(z.median_ratio):.2f}"
    )
    print("labelled:", ", ".join(labelled["zone"]))


if __name__ == "__main__":
    main()
