#!/usr/bin/env bash
#SBATCH --job-name=viz-pred
#SBATCH --partition=short
#SBATCH --array=1-48%8
#SBATCH --time=00:20:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/viz-pred-%A_%a.out
#SBATCH --error=logs/viz-pred-%A_%a.err

# Apply the fitted Group B model to every positive-tip trip, one month per task,
# and sum observed and predicted tips by $5 fare band. Needs Group B's
# coefficient table and model summary (see docs/viz/README.md). Submit from the
# repository root on /workspace:
#   sbatch slurm/viz_predict_array.sbatch
set -euo pipefail

PROJECT_DIR=${SLURM_SUBMIT_DIR:?submit from the repository root}
DATA=${DATA:-/workspace/xyang666/nyc_tipping_A/full_v1/clean}
OUT=${OUT:-outputs/viz/pred_agg}
COEF=${COEF:-reports/group_b/full_population/bq2/effect_table_population.csv}
MODEL_JSON=${MODEL_JSON:-reports/group_b/full_population/bq2/main_effects_population.json}
VENV=${VENV:-$PROJECT_DIR/.venv}

cd "$PROJECT_DIR"
source "$VENV/bin/activate"
mkdir -p logs "$OUT"

INPUT=$(ls "$DATA"/model_full_*.parquet | sort | sed -n "${SLURM_ARRAY_TASK_ID}p")
test -n "$INPUT"
echo "task=$SLURM_ARRAY_TASK_ID input=$INPUT host=$(hostname)"

/usr/bin/time -v -o "logs/viz-pred-time-${SLURM_ARRAY_TASK_ID}.txt" \
    python scripts/viz/predict_fare_bands.py --input "$INPUT" --coef "$COEF" \
    --model-json "$MODEL_JSON" --out-dir "$OUT"
