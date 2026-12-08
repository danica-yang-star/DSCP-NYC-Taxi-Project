#!/usr/bin/env bash
#SBATCH --job-name=hvfhv-group-b-population
#SBATCH --partition=long
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail

PROJECT_DIR=${SLURM_SUBMIT_DIR:?submit from the repository root}
INPUT_DIR=${FULL_DIR:-/workspace/xyang666/nyc_tipping_A/full_v1/clean}
SAMPLE_DIR=${GROUP_B_SAMPLE_DIR:-/workspace/yli2955/dscp_nyc_taxi_shared/v1/samples}
AUDIT_REPORT=reports/audits/full_clean_2022_2025.json
CACHE_DIR=${GROUP_B_CACHE_DIR:-data/interim/group_b_population_cache_v1}
WORK_DIR=${GROUP_B_WORK_DIR:-outputs/group_b_population_work_v1}
OUTPUT_DIR=reports/group_b/full_population
RESOURCE_LOG=logs/time-group-b-population-${SLURM_JOB_ID}.txt
export INPUT_DIR AUDIT_REPORT OUTPUT_DIR RESOURCE_LOG

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
source "$PROJECT_DIR/.venv/bin/activate"
mkdir -p logs "$CACHE_DIR" "$WORK_DIR" "$OUTPUT_DIR"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLCONFIGDIR="$WORK_DIR/matplotlib"
export GROUP_B_GIT_COMMIT
GROUP_B_GIT_COMMIT=$(git rev-parse HEAD)

echo "job_id=$SLURM_JOB_ID"
echo "hostname=$(hostname)"
echo "started=$(date --iso-8601=seconds)"
echo "commit=$GROUP_B_GIT_COMMIT"
echo "input_directory=$INPUT_DIR"
echo "sample_equivalence_directory=$SAMPLE_DIR"
echo "audit_report=$AUDIT_REPORT"
echo "cache_directory=$CACHE_DIR"
echo "output_directory=$OUTPUT_DIR"
python --version

test -d "$INPUT_DIR"
test -d "$SAMPLE_DIR"
test -f "$AUDIT_REPORT"
python -c 'import json; assert json.load(open("reports/audits/full_clean_2022_2025.json"))["status"] == "PASS"'

python scripts/group_b/audit_population_engine_equivalence.py \
    --sample-dir "$SAMPLE_DIR" \
    --accepted-report reports/group_b/bq2/main_effects_full.json \
    --accepted-effects reports/group_b/bq2/effect_table_full.csv \
    --batch-size 250000

/usr/bin/time -v -o "$RESOURCE_LOG" \
    python -m src.group_b.population_pipeline \
        --input-dir "$INPUT_DIR" \
        --audit-report "$AUDIT_REPORT" \
        --population-config configs/group_b/population_run_v1.json \
        --model-decision reports/group_b/b2/model_selection_decision.json \
        --cache-dir "$CACHE_DIR" \
        --work-dir "$WORK_DIR" \
        --output-dir "$OUTPUT_DIR" \
        --b2-config configs/group_b/model_spec_v1.json \
        --bq2-config configs/group_b/bq2_main_effects_v1.json \
        --bq3-config configs/group_b/bq3_interactions_v1.json \
        --bq4-config configs/group_b/bq4_sensitivity_v1.json \
        --batch-size 250000

python scripts/group_b/audit_population_acceptance.py \
    --audit-report "$AUDIT_REPORT" \
    --output-dir "$OUTPUT_DIR"

python -c '
import hashlib
import json
import os
import re
from pathlib import Path

resource = Path(os.environ["RESOURCE_LOG"])
output = Path(os.environ["OUTPUT_DIR"])
pipeline = json.loads((output / "population_run_summary.json").read_text())
resource_text = resource.read_text()

def extract(pattern, cast=str):
    match = re.search(pattern, resource_text)
    return None if match is None else cast(match.group(1).strip())

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

artifacts = sorted(
    path for path in output.rglob("*")
    if path.is_file() and path.name not in {"checksums.sha256", "hpc_run_summary.json"}
)
summary = {
    "status": "PASS",
    "analysis_id": pipeline["analysis_id"],
    "cluster": "UW Statistics HPC",
    "job_id": int(os.environ["SLURM_JOB_ID"]),
    "hostname": os.uname().nodename,
    "git_commit": os.environ["GROUP_B_GIT_COMMIT"],
    "partition": os.environ.get("SLURM_JOB_PARTITION"),
    "allocated_cpus": int(os.environ["SLURM_CPUS_PER_TASK"]),
    "requested_memory": "96G",
    "input_directory": os.environ["INPUT_DIR"],
    "audit_report": os.environ["AUDIT_REPORT"],
    "output_directory": os.environ["OUTPUT_DIR"],
    "resource_log": str(resource),
    "group_b_rows": pipeline["group_b_rows"],
    "development_rows": pipeline["development_rows"],
    "validation_rows": pipeline["validation_rows"],
    "model_elapsed_seconds": pipeline["elapsed_seconds"],
    "cpu_percent": extract(r"Percent of CPU this job got:\s*(\d+)%", int),
    "wall_clock": extract(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([^\n]+)"),
    "maximum_resident_set_kb": extract(
        r"Maximum resident set size \(kbytes\):\s*(\d+)", int
    ),
    "resource_exit_status": extract(r"Exit status:\s*(\d+)", int),
    "output_bytes": {str(path.relative_to(output)): path.stat().st_size for path in artifacts},
    "output_sha256": {str(path.relative_to(output)): sha256(path) for path in artifacts},
}
(output / "hpc_run_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
'

(
    cd "$OUTPUT_DIR"
    find . -type f ! -name checksums.sha256 -print0 \
        | sort -z \
        | xargs -0 sha256sum > checksums.sha256
    sha256sum -c checksums.sha256
)

python scripts/group_b/audit_population_acceptance.py \
    --audit-report "$AUDIT_REPORT" \
    --output-dir "$OUTPUT_DIR"

echo "output_sha256=$(sha256sum "$OUTPUT_DIR/population_run_summary.json" | cut -d ' ' -f 1)"
echo "finished=$(date --iso-8601=seconds)"
echo "GROUP B FULL-POPULATION PIPELINE: PASS"
