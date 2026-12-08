#!/bin/bash
export OPENBLAS_NUM_THREADS=1
/usr/bin/time -v /workspace/xyang666/nyc_tipping_A/.venv-a/bin/python -u scripts/fit_pilot.py
