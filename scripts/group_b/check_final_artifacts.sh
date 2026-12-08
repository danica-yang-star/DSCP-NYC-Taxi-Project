#!/usr/bin/env bash
# Run from the repository root with the Group B Python environment activated.
set -euo pipefail
python -m ruff check src/group_b scripts/group_b tests/group_b
python -m ruff format --check src/group_b scripts/group_b tests/group_b
python -m pytest -q tests/group_b
for script in slurm/group_b_*.sbatch scripts/group_b/check_final_artifacts.sh; do
    bash -n "$script"
done
python scripts/group_b/audit_b1_acceptance.py \
    --audit reports/group_b/audits/b1_sample_audit.json \
    --monthly reports/group_b/audits/b1_monthly_counts.csv \
    --config configs/group_b/analysis_plan.json
python scripts/group_b/audit_b2_acceptance.py \
    --comparison reports/group_b/b2/candidate_comparison_full.json \
    --calibration reports/group_b/b2/calibration_2025_full.csv \
    --figure-dir reports/group_b/figures/full --expected-mode FULL
python scripts/group_b/audit_bq2_acceptance.py \
    --report reports/group_b/bq2/main_effects_full.json \
    --effects reports/group_b/bq2/effect_table_full.csv \
    --predictions reports/group_b/bq2/adjusted_predictions_full.csv \
    --figure-dir reports/group_b/figures/bq2/full --expected-mode FULL
python scripts/group_b/audit_bq3_acceptance.py \
    --report reports/group_b/bq3/interactions_full.json \
    --contrasts reports/group_b/bq3/platform_contrasts_full.csv \
    --predictions reports/group_b/bq3/standardized_predictions_full.csv \
    --figure-dir reports/group_b/figures/bq3/full --expected-mode FULL
python scripts/group_b/audit_bq4_acceptance.py \
    --report reports/group_b/bq4/sensitivity_full.json \
    --bq2-report reports/group_b/bq2/main_effects_full.json \
    --scenarios reports/group_b/bq4/sensitivity_scenarios_full.csv \
    --leave-one-year-out reports/group_b/bq4/leave_one_year_out_full.csv \
    --figure-dir reports/group_b/figures/bq4/full --expected-mode FULL
# Do not silently skip final diagnostics when the raw sample is unavailable.
python scripts/group_b/audit_diagnostics_acceptance.py
git diff --check
git status --short --branch

# Population evidence is now authoritative; sample diagnostics cannot satisfy this gate.
python scripts/group_b/audit_population_acceptance.py \
    --audit-report reports/audits/full_clean_2022_2025.json \
    --output-dir reports/group_b/full_population
python scripts/group_b/audit_population_diagnostics.py
