# NYC For-Hire Vehicle Tipping, 2022–2025

An integrated team project using NYC TLC **high-volume for-hire vehicle (FHVHV)**
records for Uber and Lyft across 48 months. Group A models **whether a recorded
in-app tip is positive**; Group B models **tip amount among positive-tip trips**.
Visualization connects the two questions with geographic, fare and time patterns.
Cash tips are unobserved. Results describe associations, not causal effects.

## Read the project in this order

1. **Data and eligibility:** [shared cleaning rules](docs/shared_cleaning_proposal.md),
   [full data audit](reports/audits/full_clean_2022_2025.json), and
   [data storage](data/README.md). The cleaned files contain eligibility flags;
   they are not already restricted to either model population.
2. **Group A — whether riders tip:** [entry point](docs/group_a/README.md),
   [full-data handoff](docs/group_a/group_a_full_handoff.md),
   [coefficients and run evidence](reports/group_a/full/), and
   [held-out evaluation](docs/group_a/evaluation.md).
3. **Group B — how much tipping riders tip:** [handoff](docs/group_b/GROUP_B_HANDOFF.md),
   [report section](reports/group_b/group_b_report_section.md),
   [full-population results](reports/group_b/full_population/), and
   [diagnostics](docs/group_b/final_diagnostics.md).
4. **Visualization:** [pipeline and figure explanations](docs/viz/README.md),
   [final figures](reports/viz/figures/), and [plotting tables](reports/viz/tables/).
5. **Integration and remaining work:** [branch provenance, path changes and limits](docs/integration.md).

## Populations and final results

Shared-valid records: **927,632,367**. Group A and descriptive visualizations use
**927,013,004** records with `valid_for_primary_model == True`, including zero tips.
Group B additionally requires `tips > 0`, giving **180,532,712** records.

Group A uses a fixed seed-405 stratified 80/20 trip split: 741,610,404 training and
185,402,600 test records. Group B uses 2022–2024 for development and 2025 for
validation. These are different evaluation designs; do not combine their test
sets or call their metrics directly comparable.

Group A final results are under `reports/group_a/full/`. Its older 0.5% sample
analysis is under `reports/group_a/sample/`. Group B final results are under
`reports/group_b/full_population/` and diagnostics ending in `_population`.
Group B's earlier `*_full` files describe the full **sample**, not all eligible
trips. Keep these distinctions in any final report.

## Repository layout and naming

- `configs/`: shared month/source manifests; `configs/group_b/`: frozen model specifications.
- `src/common/`: shared cleaning; `src/group_b/`: Group B model engines.
- `scripts/group_a/full/`: Group A full-data cleaner, split, fit, prediction, checks and evaluation.
- `scripts/group_a/sample/`: historical Group A sample analysis.
- `scripts/group_b/`: Group B acceptance audits; `scripts/viz/`: visualization pipeline.
- `docs/group_a/`, `docs/group_b/`, `docs/viz/`: methods and handoffs.
- `reports/group_a/`, `reports/group_b/`, `reports/viz/`: committed results and figures.
- `slurm/`: shared, Group B and visualization jobs. Group A's job is beside its full-data scripts.
- `tests/group_a/`, `tests/group_b/`, `tests/integration/`: local checks;
  `validation/`: original small-data Group A numerical validation commands.

Use `snake_case` for new Python files and descriptive names for reports. Put work
in the relevant group directory. Group A currently uses standalone scripts with
local imports; keep these together rather than duplicating them into `src/`.
Do not create empty parallel implementations just to fill a directory template.
Preserve historical HPC logs and checksum snapshots as evidence.

## Install and check locally

Use Python 3.11+ in a virtual environment, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-all.txt
python -m pytest -q
python -m compileall -q src scripts validation
```

For one component, install `requirements-group-a.txt`, `requirements-group-b.txt`
or `requirements-viz.txt`. The original Group A HPC `pip freeze` snapshot is
preserved at `reports/group_a/full/requirements.txt`; the active requirements
share compatible ranges with Group B.

The tests use synthetic data and committed results; they do not download or
refit the 927-million-record dataset. Full-data jobs need the original HPC data
and an account with read access. No raw records or large predictions belong in Git.

## Reproduce on HPC

Run from the repository root, activate the chosen environment, and read each
component's workflow before submitting jobs. Use a **new output root** for a new
analysis; the historical Group A cleaning job includes `--force` and replaces
same-month files. Set `GROUP_A_FULL_ROOT` and optionally `GROUP_A_PYTHON` for its
wrapper/job; the default root still points to the completed historical run.

After cleaning and auditing all 48 months, the Group A order is:

```bash
# Set this to a NEW root containing clean/ and audits/ before running.
export GROUP_A_FULL_ROOT=/path/to/new_run
bash scripts/group_a/full/run.sh prepare_data
bash scripts/group_a/full/run.sh fit_models
bash scripts/group_a/full/run.sh predict
bash scripts/group_a/full/run.sh check_predictions
```

Submit these through Slurm with appropriate resources as described in the
[Group A workflow](docs/group_a/group_a_full_running.md); wait for each stage to
succeed before starting the next. The recovered `evaluate_full.py` reads the saved
predictions without refitting; its input/output arguments
are described in [the evaluation instructions](docs/group_a/evaluation.md).
Group B uses
`slurm/group_b_population_pipeline.sbatch`, then
`slurm/group_b_population_diagnostics.sbatch`; consult its frozen configuration
and handoff for input/output locations. Visualization aggregates cleaned files,
combines months, applies the committed Group B model, then plots. Its prediction
job now reads coefficients directly from this checkout, without another branch.
