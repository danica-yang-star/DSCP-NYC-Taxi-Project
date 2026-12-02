# Visualizations: where and when riders tip

Owner: Qingquan Liu (qliu445). Figures for the final report, built from the
**full** cleaned data (all 48 months, 2022-2025), using only trips with
`valid_for_primary_model == True` (927,013,004 trips; the same population as the models).

All results are descriptive associations. Cash tips are not recorded, so "tip"
means a recorded (in-app) tip.

## Pipeline

| Step | Script | Where it runs | Output |
|---|---|---|---|
| 1. Aggregate each month | `slurm/viz_aggregate_array.sbatch` -> `scripts/viz/aggregate_month.py` | Slurm array, 48 tasks (`%8`), ~4 GB peak per task | `outputs/viz/agg/*.csv` (not committed) |
| 2. Combine 48 months | `scripts/viz/combine_months.py` | one short `srun` | `reports/viz/tables/*.csv` |
| 3. Draw figures | `scripts/viz/plot_*.py` | one short `srun` each | `reports/viz/figures/*.png` |

Medians cannot be added across months, so each month stores a histogram of the
tip-to-fare ratio among tipped trips (bin width 0.002); the 48 histograms are
summed and the median is read from the total (error at most 0.1 percentage point).

## How to reproduce

```bash
# on the cluster, from the repository root under /workspace
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-viz.txt
# NYC TLC taxi zone shapefile (not committed): unzip into data/reference/taxi_zones/
#   https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip

sbatch slurm/viz_aggregate_array.sbatch
srun --partition=short --mem=8G --time=00:10:00 \
    python scripts/viz/combine_months.py --agg-dir outputs/viz/agg --out-dir reports/viz/tables

T=reports/viz/tables; Z=data/reference/taxi_zones/taxi_zones.shp; F=reports/viz/figures
export MPLCONFIGDIR=$PWD/.mplconfig
srun --partition=short --mem=4G --time=00:10:00 python scripts/viz/plot_maps.py    --stats $T/zone_stats_full.csv --zones $Z --out-dir $F
srun --partition=short --mem=4G --time=00:10:00 python scripts/viz/plot_scatter.py --stats $T/zone_stats_full.csv --zones $Z --out-dir $F
srun --partition=short --mem=4G --time=00:10:00 python scripts/viz/plot_routes.py  --od $T/od_flows_full.csv --zones $Z --out-dir $F
srun --partition=short --mem=4G --time=00:10:00 python scripts/viz/plot_airports.py   --fare $T/fare_curve_full.csv --out-dir $F
srun --partition=short --mem=4G --time=00:10:00 python scripts/viz/plot_fare_curve.py --fare $T/fare_curve_full.csv --out-dir $F
srun --partition=short --mem=4G --time=00:10:00 python scripts/viz/plot_heatmap.py    --hw $T/hour_weekday_full.csv --out-dir $F
```

## Figures and main readings

| Figure | What it shows |
|---|---|
| `map_tip_rate_vs_ratio.png` | Pickup-zone tip rate (left) vs median tip/fare among tipped trips (right), same 0-40% scale. Tip rate ranges 5-39% across zones; the median tip share only 16-24%. Location is associated with **whether** riders tip much more than with **how much**. |
| `map_ratio_detail.png` | The right panel above on its own, with a finer scale. |
| `map_trip_volume.png` | Trips per pickup zone (quantile bins), to read the maps with volume in mind. LGA 17.8M, JFK 16.4M trips. |
| `scatter_tip_rate_vs_ratio.png` | One point per zone (256 zones with at least 5,000 trips and 1,000 tipped trips); correlation 0.64. |
| `routes_tip_rate.png` | Busiest 200 routes (left) and busiest 150 routes of 3+ miles (right; 81% of their trips touch an airport). LaGuardia-Times Sq 51% tipped; Brownsville-East New York 3%. |
| `airports_by_fare.png` | LGA vs JFK vs all NYC by $5 fare band. At the same fare, LGA pickups are tipped ~10.7 pp more often than JFK; tip size differs by ~1.4 pp. |
| `fare_curve.png` | Tip rate rises with fare (15% -> 35%); the observed median tip share stays near 18% above $20, while the Group B single-elasticity model (0.832) implies a falling share (13.6% at $145 vs 17.7% observed). |
| `heatmap_hour_weekday.png` | Tip rate by weekday x hour: 12.6%-22.7%; weekday 10am-2pm 22.0%, weekend 1am-5am 14.3%. |

Zones with fewer than 5,000 trips or 1,000 tipped trips are hatched grey (6 zones).
