#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
PYTHON=/workspace/xyang666/nyc_tipping_A/.venv-a/bin/python
ROOT=${GROUP_A_FULL_ROOT:-/workspace/xyang666/nyc_tipping_A/full_v1}

case "${1:-}" in
  prepare_data|fit_models|predict|check_predictions) SCRIPT=$1 ;;
  *) echo "Use: run.sh prepare_data|fit_models|predict|check_predictions" >&2; exit 2 ;;
esac
shift
/usr/bin/time -v "$PYTHON" -u "scripts/group_a_full/$SCRIPT.py" --root "$ROOT" "$@"
