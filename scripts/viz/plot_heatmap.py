"""Weekday x hour heatmap of the share of trips with a tip.

Rows are weekdays (Monday at the top), columns are pickup hours. One single-hue
blue scale in 8 bins; the lowest and highest cells are labelled with their value.
Use --platform Uber or Lyft to draw one platform only (default: both together).
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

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
TEXT = "#222222"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
HOUR_LABELS = {
    0: "12am",
    3: "3am",
    6: "6am",
    9: "9am",
    12: "12pm",
    15: "3pm",
    18: "6pm",
    21: "9pm",
}

plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "text.color": TEXT})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hw", type=Path, required=True, help="final/hour_weekday_full.csv"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform", default="ALL", choices=["ALL", "Uber", "Lyft"])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hw = pd.read_csv(args.hw)
    hw = hw[hw["platform"] == args.platform]
    grid = hw.pivot(
        index="pickup_weekday", columns="pickup_hour", values="tip_rate"
    ).loc[DAYS]
    values = grid.to_numpy()

    lo = np.floor(values.min() * 100 / 1.5) * 1.5 / 100
    bounds = lo + np.arange(9) * 0.015  # 8 bins of 1.5 percentage points
    cmap, norm = ListedColormap(BLUES), BoundaryNorm(bounds, len(BLUES))

    fig, ax = plt.subplots(figsize=(14, 5.6))
    mesh = ax.pcolormesh(values, cmap=cmap, norm=norm, edgecolors="white", linewidth=2)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_yticks(np.arange(7) + 0.5, [d[:3] for d in DAYS])
    ax.set_xticks(np.array(list(HOUR_LABELS)) + 0.5, list(HOUR_LABELS.values()))
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Pickup hour")

    # Label the lowest and highest cells.
    for finder, name in ((np.argmin, "lowest"), (np.argmax, "highest")):
        r, c = np.unravel_index(finder(values), values.shape)
        dark = norm(values[r, c]) >= 4
        ax.text(
            c + 0.5,
            r + 0.5,
            f"{values[r, c]:.0%}",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="white" if dark else TEXT,
            path_effects=[]
            if dark
            else [pe.withStroke(linewidth=2, foreground="white")],
        )

    bar = fig.colorbar(
        mesh,
        ax=ax,
        orientation="horizontal",
        fraction=0.06,
        pad=0.2,
        ticks=bounds[::2],
        aspect=50,
    )
    bar.ax.set_xticklabels([f"{b:.0%}" for b in bounds[::2]])
    bar.set_label("Share of trips with a tip")
    bar.outline.set_visible(False)

    who = "Uber and Lyft" if args.platform == "ALL" else args.platform
    weekday_mid = grid.loc[DAYS[:5], 10:13].to_numpy().mean()
    weekend_night = grid.loc[["Saturday", "Sunday"], 1:4].to_numpy().mean()
    ax.set_title(
        f"Riders tip most on weekday late mornings ({weekday_mid:.0%}) and least in weekend "
        f"small hours ({weekend_night:.0%})",
        fontsize=15,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    fig.text(
        0.125,
        -0.04,
        f"NYC {who} trips 2022-2025, model-eligible trips. "
        "Weekday late morning = Mon-Fri 10am-2pm; weekend small hours = Sat-Sun 1am-5am.",
        fontsize=10,
        color="#555555",
    )

    suffix = "" if args.platform == "ALL" else f"_{args.platform.lower()}"
    fig.savefig(
        args.out_dir / f"heatmap_hour_weekday{suffix}.png", dpi=200, bbox_inches="tight"
    )
    print(
        f"tip rate range {values.min():.1%} to {values.max():.1%}; "
        f"weekday 10am-2pm {weekday_mid:.1%}; weekend 1am-5am {weekend_night:.1%}"
    )


if __name__ == "__main__":
    main()
