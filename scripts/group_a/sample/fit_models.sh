#!/bin/bash
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
/usr/bin/time -v /workspace/xyang666/nyc_tipping_A/.venv-a/bin/python -u scripts/group_a/sample/fit_models.py
