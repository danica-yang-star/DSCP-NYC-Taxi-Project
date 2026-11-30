#!/usr/bin/env bash
#SBATCH --job-name=hvfhv-group-b-pop-diagnostics
#SBATCH --partition=long
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
source .venv/bin/activate
FULL_DIR=${FULL_DIR:-/workspace/xyang666/nyc_tipping_A/full_v1/clean}
WORK_DIR=${GROUP_B_DIAGNOSTIC_WORK_DIR:-data/interim/group_b_population_diagnostics_work}
mkdir -p "$WORK_DIR"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$WORK_DIR/matplotlib"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "job_id=$SLURM_JOB_ID"
echo "host=$(hostname)"
echo "commit=$(git rev-parse HEAD)"
echo "started=$(date --iso-8601=seconds)"
python --version
python -m pip freeze
python scripts/group_b/audit_population_acceptance.py \
    --audit-report reports/audits/full_clean_2022_2025.json \
    --output-dir reports/group_b/full_population
/usr/bin/time -v -o "logs/time-group-b-population-diagnostics-${SLURM_JOB_ID}.txt" \
    python -m src.group_b.population_diagnostics \
    --input-dir "$FULL_DIR" --work-dir "$WORK_DIR" --batch-size 100000
python scripts/group_b/audit_population_diagnostics.py
sha256sum reports/group_b/diagnostics/*_population.* \
    reports/group_b/full_population/figures/diagnostics/*_population.png
echo "finished=$(date --iso-8601=seconds)"
