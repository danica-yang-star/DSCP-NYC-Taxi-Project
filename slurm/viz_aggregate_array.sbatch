#!/usr/bin/env bash
#SBATCH --job-name=viz-agg
#SBATCH --partition=short
#SBATCH --array=1-48%8
#SBATCH --time=00:20:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/viz-agg-%A_%a.out
#SBATCH --error=logs/viz-agg-%A_%a.err

# One task per month of the full cleaned data (48 months, 2022-2025).
# Each task writes six small CSV tables to $AGG_DIR; scripts/viz/combine_months.py
# then merges the 48 months. Submit from the repository root on /workspace
# (compute nodes cannot read the AFS home):
#   sbatch slurm/viz_aggregate_array.sbatch
# Override inputs with environment variables, e.g. DATA=/path/to/clean sbatch ...
set -euo pipefail

PROJECT_DIR=${SLURM_SUBMIT_DIR:?submit from the repository root}
DATA=${DATA:-/workspace/xyang666/nyc_tipping_A/full_v1/clean}
AGG_DIR=${AGG_DIR:-outputs/viz/agg}
VENV=${VENV:-$PROJECT_DIR/.venv}

cd "$PROJECT_DIR"
source "$VENV/bin/activate"
mkdir -p logs "$AGG_DIR"

INPUT=$(ls "$DATA"/model_full_*.parquet | sort | sed -n "${SLURM_ARRAY_TASK_ID}p")
test -n "$INPUT"
echo "task=$SLURM_ARRAY_TASK_ID input=$INPUT host=$(hostname)"

/usr/bin/time -v -o "logs/viz-agg-time-${SLURM_ARRAY_TASK_ID}.txt" \
    python scripts/viz/aggregate_month.py --input "$INPUT" --out-dir "$AGG_DIR"
