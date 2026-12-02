"""Route map: the busiest pickup-dropoff zone pairs, coloured by the share of trips with a tip.

Two panels on the same colour and width scales:
  left   the busiest routes overall (mostly short neighborhood hops)
  right  the busiest routes between zones at least --min-miles apart (mostly airports)
Each route combines both directions (A->B plus B->A) and is drawn as a straight
line between zone centroids. Borough outlines and names are added, and a few key
routes are labelled with their tip rate and trip count. Same-zone trips and unknown
zones (264, 265) are excluded, because they have no line or no location.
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
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

# Blue ramp from step 250 upward, so the lightest line still shows on the grey land.
LINE_BLUES = [
    "#84b9f3",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
]
BOUNDS = [0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 1.0]
LAND = "#f0f0f0"
BORDER = "#d4d4d4"
TEXT = "#222222"
UNKNOWN = {264, 265}
FEET_PER_MILE = 5280  # the shapefile is in New York State Plane feet

# Positions below are State Plane feet (the shapefile's units).
# Borough names: borough -> (text x, text y, leader end x or None, leader end y).
BOROUGH_TEXT = {
    "Manhattan": (958000, 232000, 990000, 226000),
    "Bronx": (1030000, 264000, None, None),
    "Queens": (1050000, 212000, None, None),
    "Brooklyn": (988000, 158000, None, None),
    "Staten Island": (937000, 149000, None, None),
}
AIRPORTS = {132: "JFK", 138: "LaGuardia", 1: "Newark"}
# Key routes to label: (zone a, zone b, short name, text x, text y). a < b.
LEFT_LABELS = [
    (138, 230, "LaGuardia – Times Sq", 1074000, 247000),
    (36, 37, "Bushwick North – South\n(busiest route)", 1080000, 186000),
    (35, 76, "Brownsville – East New York", 1003000, 130000),
]
RIGHT_LABELS = [
    (132, 230, "JFK – Times Sq", 1080000, 192000),
    (1, 230, "Newark – Times Sq", 930000, 205000),
    (61, 76, "Crown Heights N – East New York", 1003000, 130000),
]

plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "text.color": TEXT})


def halo(width=3):
    return [pe.withStroke(linewidth=width, foreground="white")]


def load_routes(od_path, centroids):
    od = pd.read_csv(od_path)
    od = od[(od["PULocationID"] != od["DOLocationID"])]
    od = od[~od["PULocationID"].isin(UNKNOWN) & ~od["DOLocationID"].isin(UNKNOWN)]
    od["a"] = od[["PULocationID", "DOLocationID"]].min(axis=1)
    od["b"] = od[["PULocationID", "DOLocationID"]].max(axis=1)
    routes = od.groupby(["a", "b"], as_index=False)[["n_trips", "n_tipped"]].sum()
    routes["tip_rate"] = routes["n_tipped"] / routes["n_trips"]
    ax_, ay_ = (
        centroids.x.loc[routes["a"]].to_numpy(),
        centroids.y.loc[routes["a"]].to_numpy(),
    )
    bx_, by_ = (
        centroids.x.loc[routes["b"]].to_numpy(),
        centroids.y.loc[routes["b"]].to_numpy(),
    )
    routes["x0"], routes["y0"], routes["x1"], routes["y1"] = ax_, ay_, bx_, by_
    routes["miles"] = np.hypot(bx_ - ax_, by_ - ay_) / FEET_PER_MILE
    return routes.sort_values("n_trips", ascending=False)


def width(n, n_max):
    return 0.6 + 7 * (n / n_max)


def draw(ax, zones, boroughs, routes, all_routes, n_max, cmap, norm, title, labels):
    zones.plot(ax=ax, color=LAND, edgecolor=BORDER, linewidth=0.3)
    boroughs.boundary.plot(ax=ax, color="#777777", linewidth=1.0, zorder=2)
    r = routes.sort_values("n_trips")  # biggest drawn last, on top
    segments = np.stack(
        [r[["x0", "y0"]].to_numpy(), r[["x1", "y1"]].to_numpy()], axis=1
    )
    lines = LineCollection(
        segments,
        colors=cmap(norm(r["tip_rate"].to_numpy())),
        linewidths=width(r["n_trips"].to_numpy(), n_max),
        capstyle="round",
        alpha=0.9,
        zorder=3,
    )
    ax.add_collection(lines)

    for name, (tx, ty, lx, ly) in BOROUGH_TEXT.items():
        if lx is None:
            ax.text(
                tx,
                ty,
                name,
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="#555555",
                path_effects=halo(4),
                zorder=4,
            )
        else:
            ax.annotate(
                name,
                (lx, ly),
                xytext=(tx, ty),
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="#555555",
                path_effects=halo(4),
                zorder=4,
                arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.8},
            )
    for zone_id, name in AIRPORTS.items():
        row = zones[zones["LocationID"] == zone_id]
        if not row.empty:
            p = row.geometry.iloc[0].representative_point()
            ax.plot(
                p.x,
                p.y,
                marker="^",
                markersize=9,
                color=TEXT,
                markeredgecolor="white",
                zorder=6,
            )

    lookup = all_routes.set_index(["a", "b"])
    for a, b, name, tx, ty in labels:
        row = lookup.loc[(a, b)]
        mid = ((row["x0"] + row["x1"]) / 2, (row["y0"] + row["y1"]) / 2)
        text = f"{name}\n{row['tip_rate']:.0%} tip, {row['n_trips'] / 1e6:.1f}M trips"
        ax.annotate(
            text,
            mid,
            xytext=(tx, ty),
            ha="center",
            va="center",
            fontsize=11,
            path_effects=halo(),
            zorder=7,
            arrowprops={
                "arrowstyle": "-",
                "color": TEXT,
                "linewidth": 0.9,
                "shrinkA": 4,
            },
        )
    ax.set_title(title, fontsize=14, loc="left")
    ax.set_axis_off()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--od", type=Path, required=True, help="final/od_flows_full.csv"
    )
    parser.add_argument(
        "--zones", type=Path, required=True, help="taxi_zones/taxi_zones.shp"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top", type=int, default=200)
    parser.add_argument("--top-long", type=int, default=150)
    parser.add_argument("--min-miles", type=float, default=3.0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    zones = gpd.read_file(args.zones).dissolve(by="LocationID", as_index=False)
    centroids = zones.set_index("LocationID").geometry.centroid
    boroughs = zones[zones["borough"].isin(BOROUGH_TEXT)].dissolve(by="borough")
    boroughs["geometry"] = boroughs.buffer(150).buffer(-150)
    routes = load_routes(args.od, centroids)
    total = routes["n_trips"].sum()
    top = routes.head(args.top)
    long = routes[routes["miles"] >= args.min_miles].head(args.top_long)
    n_max = max(top["n_trips"].max(), long["n_trips"].max())
    airport_share = long[long["a"].isin(AIRPORTS) | long["b"].isin(AIRPORTS)][
        "n_trips"
    ].sum()

    cmap, norm = ListedColormap(LINE_BLUES), BoundaryNorm(BOUNDS, len(LINE_BLUES))
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.6))
    fig.subplots_adjust(top=0.88, wspace=0.08)
    draw(
        axes[0],
        zones,
        boroughs,
        top,
        routes,
        n_max,
        cmap,
        norm,
        f"Busiest {args.top} routes: mostly short neighborhood hops\n"
        f"(median {top['miles'].median():.1f} mi, {top['n_trips'].sum() / total:.0%} of trips)",
        LEFT_LABELS,
    )
    draw(
        axes[1],
        zones,
        boroughs,
        long,
        routes,
        n_max,
        cmap,
        norm,
        f"Busiest {args.top_long} routes of {args.min_miles:.0f}+ miles: "
        f"{airport_share / long['n_trips'].sum():.0%} of their trips touch an airport\n"
        f"(median {long['miles'].median():.1f} mi, {long['n_trips'].sum() / total:.0%} of trips)",
        RIGHT_LABELS,
    )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    bar = fig.colorbar(
        sm,
        ax=axes.tolist(),
        orientation="horizontal",
        fraction=0.04,
        pad=0.02,
        aspect=50,
        ticks=BOUNDS[:-1],
    )
    bar.ax.set_xticklabels([f"{b:.0%}" for b in BOUNDS[:-2]] + ["40%+"])
    bar.set_label("Share of trips on the route with a tip")
    bar.outline.set_visible(False)
    keys = [round(n_max, -5) * f for f in (0.1, 0.5, 1.0)]
    handles = [
        Line2D(
            [],
            [],
            color="#2370cd",
            linewidth=width(k, n_max),
            solid_capstyle="round",
            label=f"{k / 1e6:.1f}M trips",
        )
        for k in keys
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="^",
            color="none",
            markerfacecolor=TEXT,
            markeredgecolor="white",
            markersize=9,
            label="Airport",
        )
    )
    axes[0].legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        fontsize=11,
        title="Line width (both directions)",
        title_fontsize=11,
    )

    fig.suptitle(
        "Where NYC Uber/Lyft riders travel, and how often they tip on each route "
        "(2022-2025)",
        fontsize=16,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.985,
    )
    fig.savefig(args.out_dir / "routes_tip_rate.png", dpi=200, bbox_inches="tight")

    for name, part in (("overall", top), ("long", long)):
        print(
            f"{name}: {len(part)} routes, median {part['miles'].median():.1f} mi, "
            f"{part['n_trips'].sum() / total:.1%} of trips, tip rate "
            f"{part['tip_rate'].min():.0%}-{part['tip_rate'].max():.0%}"
        )


if __name__ == "__main__":
    main()
