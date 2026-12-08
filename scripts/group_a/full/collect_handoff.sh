#!/bin/bash
# Collect completed HPC outputs and publish this Group A branch.
set -euo pipefail
cd /workspace/xyang666/nyc_tipping_A/repo

BRANCH=xingyou/group-a-full-data
ROOT=/workspace/xyang666/nyc_tipping_A/full_v1
REPORT=reports/group_a/full
PYTHON=/workspace/xyang666/nyc_tipping_A/.venv-a/bin/python
JOBS=114306,114404,114469,114543,114544

test "$(git branch --show-current)" = "$BRANCH"
git diff --cached --quiet
grep -q '"status": "PASS"' "$ROOT/results/predictions_check.json"
grep -q '"rows": 185402600' "$ROOT/results/predictions_check.json"
test -s docs/group_a/group_a_full_handoff.md

mkdir -p "$REPORT/cleaning_audits" "$REPORT/shared_summaries" "$REPORT/logs"
cp "$ROOT/results/baseline_coefficients.csv" "$REPORT/"
cp "$ROOT/results/full_coefficients.csv" "$REPORT/"
cp "$ROOT/results/models.npz" "$REPORT/"
cp "$ROOT/results/fit_summary.json" "$REPORT/"
cp "$ROOT/results/predictions_check.json" "$REPORT/"
cp "$ROOT/prepared/manifest.json" "$REPORT/split_manifest.json"
cp "$ROOT/results/predictions/manifest.json" "$REPORT/prediction_manifest.json"
cp "$ROOT"/audits/cleaning_audit_*.json "$REPORT/cleaning_audits/"
cp "$ROOT"/summaries/monthly_summary_*.csv "$REPORT/shared_summaries/"

for job in prepare_114404 models_114469 predict_114543 check_114544; do
    cp "$ROOT/logs/$job.out" "$ROOT/logs/$job.err" "$REPORT/logs/"
done

sacct -j "$JOBS" -P \
    --format=JobID%24,JobName%24,State,ExitCode,Elapsed,AllocCPUS,ReqMem,MaxRSS,TotalCPU \
    > "$REPORT/job_resources.txt"
sacct -j "$JOBS" -X -P --format=JobID,SubmitLine%2000 \
    > "$REPORT/actual_submit_commands.txt"
du -sh "$ROOT/clean" "$ROOT/prepared" "$ROOT/results/predictions" \
    > "$REPORT/disk_usage.txt"
"$PYTHON" --version > "$REPORT/environment.txt"
"$PYTHON" -m pip freeze > "$REPORT/requirements.txt"
sha256sum scripts/group_a/full/*.py scripts/group_a/full/*.sh \
    scripts/group_a/full/*.sbatch validation/*.py \
    > "$REPORT/code_sha256.txt"

cat > "$REPORT/README.md" <<'MD'
# Group A: completed full-data results

Start with [the teammate handoff](../../../docs/group_a/group_a_full_handoff.md).

These files describe the 48-month full-data run, not the earlier 0.5% sample.
Training: 741,610,404 rows. Test: 185,402,600 rows. Prediction check: PASS.

- `baseline_coefficients.csv`, `full_coefficients.csv`: model results, ORs and 95% CIs.
- `models.npz`, `fit_summary.json`: fitted parameters and convergence metadata.
- `split_manifest.json`, `prediction_manifest.json`: fixed split and prediction counts.
- `predictions_check.json`: row/label/probability checks.
- `cleaning_audits/`: all monthly cleaning audits.
- `shared_summaries/`: summaries of shared-valid trips; includes zero-fare/miles records retained at the shared-cleaning stage. Do not treat these as Group A filtered summaries.
- `actual_submit_commands.txt`, `job_resources.txt`, `disk_usage.txt`, `logs/`: actual HPC run records.
- `environment.txt`, `requirements.txt`, `code_sha256.txt`: environment and source snapshot.

Large row-level data and predictions remain at
`/workspace/xyang666/nyc_tipping_A/full_v1` on HPC.
MD

touch .gitignore
for pattern in '__pycache__/' '*.py[cod]'; do
    if ! grep -qxF "$pattern" .gitignore; then
        printf '%s\n' "$pattern" >> .gitignore
    fi
done

git add -- .gitignore \
    docs/group_a/group_a_plan.md docs/group_a/group_a_running.md \
    docs/group_a/group_a_full_running.md docs/group_a/group_a_full_validation.md \
    docs/group_a/group_a_full_handoff.md \
    scripts/group_a/full/*.py scripts/group_a/full/*.sh \
    scripts/group_a/full/*.sbatch validation/*.py "$REPORT"
git diff --cached --check -- docs/group_a/group_a_full_handoff.md scripts/group_a/full/collect_handoff.sh
git diff --cached --stat
if ! git diff --cached --quiet; then
    git commit -m "Publish full-data Group A models and teammate handoff"
fi
git push -u origin "$BRANCH"
test "$(git rev-parse HEAD)" = "$(git ls-remote origin "refs/heads/$BRANCH" | cut -f1)"
git log -1 --format='%h %s'
git status --short
printf '%s\n' "Published: https://github.com/danica-yang-star/DSCP-NYC-Taxi-Project/blob/$BRANCH/docs/group_a/group_a_full_handoff.md"
