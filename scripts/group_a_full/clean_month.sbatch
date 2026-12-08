#!/bin/bash
#SBATCH --job-name=a_full_clean
#SBATCH --partition=short
#SBATCH --array=1-48%2
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=../full_v1/logs/clean_%A_%a.out
#SBATCH --error=../full_v1/logs/clean_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

PYTHON=/workspace/xyang666/nyc_tipping_A/.venv-a/bin/python
ROOT=/workspace/xyang666/nyc_tipping_A/full_v1
TASK=$SLURM_ARRAY_TASK_ID
test "$TASK" -ge 1 && test "$TASK" -le 48
YEAR=$((2022 + (TASK - 1) / 12))
MONTH=$(printf '%02d' "$(((TASK - 1) % 12 + 1))")
NAME="$YEAR-$MONTH"

mkdir -p "$ROOT/clean" "$ROOT/audits" "$ROOT/summaries"
JOB_TMP=$(mktemp -d "${TMPDIR:-/tmp}/group-a-full.XXXXXX")
trap 'rm -rf "$JOB_TMP"' EXIT

curl --fail --location --retry 3 --output "$JOB_TMP/raw.parquet" \
  "https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_$NAME.parquet"
curl --fail --location --retry 3 --output "$JOB_TMP/zones.csv" \
  "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

/usr/bin/time -v "$PYTHON" -u scripts/group_a_full/clean_month.py \
  --input "$JOB_TMP/raw.parquet" --zone-lookup "$JOB_TMP/zones.csv" \
  --year "$YEAR" --month "$MONTH" --sample-fraction 1 --include-dropoff --force --batch-size 100000 \
  --sample-output "$ROOT/clean/model_full_$NAME.parquet" \
  --summary-output "$ROOT/summaries/monthly_summary_$NAME.csv" \
  --audit-output "$ROOT/audits/cleaning_audit_$NAME.json"

du -h "$ROOT/clean/model_full_$NAME.parquet"
