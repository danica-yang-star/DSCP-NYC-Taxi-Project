#!/usr/bin/env bash
#SBATCH --job-name=hvfhv-group-b-diagnostics
#SBATCH --partition=short
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
SHARED_V1=${SHARED_V1:?export the read-only v1 package location before sbatch}
source .venv/bin/activate
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
MPLCONFIGDIR=$(mktemp -d)
export MPLCONFIGDIR
trap 'rm -rf "$MPLCONFIGDIR"' EXIT

# Validation reads the immutable package; all outputs go to this contributor checkout.
(cd "$SHARED_V1" && sha256sum -c checksums.sha256)
for entry in 'samples:model_sample_*.parquet' 'summaries:monthly_summary_*.csv' 'audits:cleaning_audit_*.json'; do
    directory=${entry%%:*}
    pattern=${entry#*:}
    count=$(find "$SHARED_V1/$directory" -type f -name "$pattern" | wc -l)
    test "$count" -eq 48
done
mkdir -p logs
git rev-parse HEAD
git status --short --branch
python --version
python -m pip freeze
/usr/bin/time -v -o "logs/time-group-b-diagnostics-${SLURM_JOB_ID}.txt" \
    python -m src.group_b.diagnostics --sample-dir "$SHARED_V1/samples"
python scripts/group_b/audit_diagnostics_acceptance.py
sha256sum reports/group_b/diagnostics/* reports/group_b/figures/diagnostics/*
