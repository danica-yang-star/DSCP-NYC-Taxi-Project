"""Zone maps of tipping behaviour from the combined full-data tables.

Figures written to --out-dir:
  map_tip_rate_vs_ratio.png  two maps on ONE shared 0-40% colour scale:
                             (left) share of trips with a tip, (right) median
                             tip as % of base fare among tipped trips
  map_ratio_detail.png       the right-hand map again with its own narrow scale
  map_trip_volume.png        trips per zone (context: traffic, not tipping)

Zones with too few trips are drawn in light grey with a hatch and are not coloured.
Newark Airport (zone 1, New Jersey) has only a few dozen pickups and is left off.
"""

import argparse
import os
from pathlib import Path

# Compute nodes cannot write to the home directory; keep the matplotlib cache here.
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

# Sequential blue ramp, light -> dark (validated default palette, steps 100-700).
BLUES = [
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
]
NO_DATA = "#efefef"
EDGE = "#ffffff"
TEXT = "#222222"
LABELS = {
    132: ("JFK", (45, -40)),
    138: ("LaGuardia", (45, 30)),
}  # name, label offset in points (used on maps without zone callouts)
# Map coordinates below are New York State Plane feet, the shapefile's own units.
# Borough names: borough -> (text x, text y, leader end x or None, leader end y).
BOROUGH_TEXT = {
    "Manhattan": (948000, 214000, 988000, 216000),
    "Bronx": (1068000, 258000, 1030000, 254000),
    "Queens": (1046000, 205000, None, None),
    "Brooklyn": (997000, 163000, None, None),
    "Staten Island": (937000, 149000, None, None),
}
# Zone callouts on the tip-rate map: zone id -> (label, text x, text y).
# Lowest and highest zones within a borough, plus the two airports.
CALLOUTS = {
    138: ("LaGuardia", 1062000, 238000),
    132: ("JFK", 1072000, 160000),
    35: ("Brownsville", 1008000, 132000),
    257: ("Windsor Terrace", 942000, 186000),
    47: ("Claremont", 962000, 250000),
    200: ("Riverdale", 968000, 268000),
}
XLIM, YLIM = (905000, 1092000), (118000, 278000)

plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "text.color": TEXT})


def load(
    stats_path: Path, zones_path: Path, min_trips: int, min_tipped: int
) -> gpd.GeoDataFrame:
    zones = gpd.read_file(zones_path)
    zones = zones[zones["LocationID"] != 1].dissolve(by="LocationID", as_index=False)
    stats = pd.read_csv(stats_path)
    merged = zones.merge(
        stats, left_on="LocationID", right_on="PULocationID", how="left"
    )
    merged["enough"] = (merged["n_trips"].fillna(0) >= min_trips) & (
        merged["n_tipped"].fillna(0) >= min_tipped
    )
    return merged


def borough_table(gdf):
    """One row per borough: outline geometry and tip rate over all its trips."""
    land = gdf[gdf["borough"].isin(BOROUGH_TEXT)]
    outlines = land.dissolve(by="borough")[["geometry"]]
    # Close the hairline gaps between neighbouring zones so each outline is clean.
    outlines["geometry"] = outlines.buffer(150).buffer(-150)
    counts = land.groupby("borough")[["n_trips", "n_tipped"]].sum()
    outlines["tip_rate"] = counts["n_tipped"] / counts["n_trips"]
    return outlines


def halo(width=3):
    return [pe.withStroke(linewidth=width, foreground="white")]


def leader(ax, text, xy, xytext, **kw):
    ax.annotate(
        text,
        xy,
        xytext=xytext,
        textcoords="data",
        ha="center",
        va="center",
        color=TEXT,
        path_effects=halo(),
        arrowprops={
            "arrowstyle": "-",
            "color": "#444444",
            "linewidth": 0.8,
            "shrinkA": 4,
            "shrinkB": 0,
        },
        zorder=7,
        **kw,
    )


def draw(
    ax,
    gdf,
    column,
    cmap,
    norm,
    boroughs=None,
    show_rate=False,
    callouts=None,
    fmt=lambda v: f"{v:.0%}",
):
    ok = gdf[gdf["enough"]]
    gdf[~gdf["enough"]].plot(
        ax=ax, color=NO_DATA, edgecolor="#bdbdbd", linewidth=0.3, hatch="///"
    )
    ok.plot(ax=ax, column=column, cmap=cmap, norm=norm, edgecolor=EDGE, linewidth=0.3)

    if boroughs is None:  # plain map: airport labels only
        for zone_id, (name, offset) in LABELS.items():
            row = gdf[gdf["LocationID"] == zone_id]
            if row.empty:
                continue
            point = row.geometry.iloc[0].representative_point()
            ax.annotate(
                name,
                (point.x, point.y),
                xytext=offset,
                textcoords="offset points",
                fontsize=11,
                color=TEXT,
                fontweight="bold",
                path_effects=halo(),
                arrowprops={"arrowstyle": "-", "color": TEXT, "linewidth": 1},
            )
        ax.set_axis_off()
        return

    boroughs.boundary.plot(ax=ax, color="#222222", linewidth=1.2, zorder=4)
    for name, (tx, ty, lx, ly) in BOROUGH_TEXT.items():
        text = name
        if show_rate:
            text += f"\n{boroughs.loc[name, 'tip_rate']:.0%}"
        if lx is None:
            ax.text(
                tx,
                ty,
                text,
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color=TEXT,
                path_effects=halo(4),
                zorder=6,
            )
        else:
            leader(ax, text, (lx, ly), (tx, ty), fontsize=13, fontweight="bold")
    for zone_id, (name, tx, ty) in (callouts or {}).items():
        row = gdf[gdf["LocationID"] == zone_id]
        if row.empty:
            continue
        r = row.iloc[0]
        point = r.geometry.representative_point()
        leader(
            ax, f"{name} {fmt(r[column])}", (point.x, point.y), (tx, ty), fontsize=11
        )
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_axis_off()


def colorbar(fig, ax, cmap, norm, label, ticks, fmt):
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    bar = fig.colorbar(
        sm, ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, ticks=ticks
    )
    bar.ax.set_xticklabels([fmt(t) for t in ticks])
    bar.set_label(label)
    bar.outline.set_visible(False)


def no_data_legend(ax, text):
    ax.legend(
        handles=[
            Patch(facecolor=NO_DATA, edgecolor="#bdbdbd", hatch="///", label=text)
        ],
        loc="upper left",
        frameon=False,
        fontsize=11,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stats", type=Path, required=True, help="final/zone_stats_full.csv"
    )
    parser.add_argument(
        "--zones", type=Path, required=True, help="taxi_zones/taxi_zones.shp"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-trips", type=int, default=5000)
    parser.add_argument("--min-tipped", type=int, default=1000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gdf = load(args.stats, args.zones, args.min_trips, args.min_tipped)
    few = f"Fewer than {args.min_trips:,} trips or {args.min_tipped:,} tipped trips"
    pct = lambda v: f"{v:.0%}"
    ok = gdf[gdf["enough"]]

    # Figure 1: shared 0-40% scale (8 bins of 5 percentage points).
    bounds = np.linspace(0, 0.40, 9)
    cmap, norm = ListedColormap(BLUES), BoundaryNorm(bounds, len(BLUES))
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
    fig.subplots_adjust(top=0.86, wspace=0.02)
    boroughs = borough_table(gdf)
    draw(
        axes[0],
        gdf,
        "tip_rate",
        cmap,
        norm,
        boroughs,
        show_rate=False,  # borough averages are in Group A's borough map
        callouts=CALLOUTS,
    )
    draw(axes[1], gdf, "median_ratio", cmap, norm, boroughs, callouts=CALLOUTS)
    axes[0].set_title(
        f"Whether riders tip: share of trips with a tip\nzones range {ok.tip_rate.min():.0%}"
        f" to {ok.tip_rate.max():.0%}",
        fontsize=15,
    )
    axes[1].set_title(
        "How much tippers give: median tip as % of fare\n"
        f"zones range {ok.median_ratio.min():.0%} to {ok.median_ratio.max():.0%}",
        fontsize=15,
    )
    # No-data note goes in the colour bar label to keep the map corners free.
    colorbar(
        fig,
        axes.tolist(),
        cmap,
        norm,
        "Percent (same scale for both maps).  Grey hatched: " + few.lower(),
        bounds,
        pct,
    )
    fig.suptitle(
        "NYC Uber/Lyft pickups, 2022-2025: location shapes whether riders tip, not how much",
        fontsize=17,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(
        args.out_dir / "map_tip_rate_vs_ratio.png", dpi=200, bbox_inches="tight"
    )
    plt.close(fig)

    # Figure 2: median ratio on its own narrow scale.
    lo = np.floor(ok.median_ratio.min() * 200) / 200
    hi = np.ceil(ok.median_ratio.max() * 200) / 200
    bounds = np.linspace(lo, hi, 9)
    norm = BoundaryNorm(bounds, len(BLUES))
    fig, ax = plt.subplots(figsize=(8.5, 8.6))
    draw(
        ax,
        gdf,
        "median_ratio",
        cmap,
        norm,
        boroughs,
        callouts=CALLOUTS,
        fmt=lambda v: f"{v:.1%}",
    )
    ax.set_title(
        "Median tip as % of base fare, tipped trips\n(narrow scale: differences are small)",
        fontsize=15,
    )
    colorbar(
        fig,
        ax,
        cmap,
        norm,
        "Median tip / base fare.  Grey hatched: " + few.lower(),
        bounds[::2],
        lambda v: f"{v:.1%}",
    )
    fig.savefig(args.out_dir / "map_ratio_detail.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: trip volume, quantile bins (about the same number of zones per colour).
    vol = ok["n_trips"]
    bounds = np.unique(np.quantile(vol, np.linspace(0, 1, 9)))
    bounds[-1] += 1
    cmap_v = ListedColormap(BLUES[: len(bounds) - 1])
    norm = BoundaryNorm(bounds, len(bounds) - 1)
    fig, ax = plt.subplots(figsize=(8.5, 8.6))
    millions = lambda v: f"{v / 1e6:.1f}M"
    busy = {k: v for k, v in CALLOUTS.items() if k in (132, 138, 35, 47)}
    draw(ax, gdf, "n_trips", cmap_v, norm, boroughs, callouts=busy, fmt=millions)
    ax.set_title(
        "Trips picked up per zone, 2022-2025\n(traffic volume, not tipping)",
        fontsize=15,
    )
    colorbar(
        fig,
        ax,
        cmap_v,
        norm,
        "Trips (each color holds about 1/8 of zones).  Grey hatched: too few trips",
        bounds[::2],
        lambda v: f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.0f}K",
    )
    fig.savefig(args.out_dir / "map_trip_volume.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    shown = int(gdf["enough"].sum())
    print(f"zones drawn: {len(gdf)}, coloured: {shown}, greyed out: {len(gdf) - shown}")
    print(f"saved 3 maps to {args.out_dir}")


if __name__ == "__main__":
    main()
