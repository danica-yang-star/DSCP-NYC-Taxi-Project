#!/usr/bin/env bash
#SBATCH --job-name=hvfhv-full-clean-audit
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail

PROJECT_DIR=${SLURM_SUBMIT_DIR:?submit from the repository root}
FULL_DIR=${FULL_DIR:-/workspace/xyang666/nyc_tipping_A/full_v1/clean}
OUTPUT=reports/audits/full_clean_2022_2025.json
RESOURCE_LOG=logs/time-full-clean-audit-${SLURM_JOB_ID}.txt

cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
mkdir -p logs reports/audits

export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "job_id=$SLURM_JOB_ID"
echo "hostname=$(hostname)"
echo "started=$(date --iso-8601=seconds)"
echo "commit=$(git rev-parse HEAD)"
echo "input_directory=$FULL_DIR"
python --version

/usr/bin/time -v -o "$RESOURCE_LOG" \
    python scripts/full_data/audit_full_clean.py \
    --input-dir "$FULL_DIR" \
    --output "$OUTPUT" \
    --batch-size 500000

echo "output_sha256=$(sha256sum "$OUTPUT" | cut -d ' ' -f 1)"
echo "finished=$(date --iso-8601=seconds)"
