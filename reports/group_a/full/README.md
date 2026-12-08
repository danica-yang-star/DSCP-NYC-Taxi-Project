# Group A: completed full-data results

Start with [the teammate handoff](../../../docs/group_a/group_a_full_handoff.md).

These files describe the 48-month full-data run, not the earlier 0.5% sample.
Training: 741,610,404 rows. Test: 185,402,600 rows. Prediction check: PASS.

- `baseline_coefficients.csv`, `full_coefficients.csv`: model results, ORs and 95% CIs.
- `models.npz`, `fit_summary.json`: fitted parameters and convergence metadata.
- `split_manifest.json`, `prediction_manifest.json`: fixed split and prediction counts.
- `predictions_check.json`: row/label/probability checks.
- `model_evaluation.csv`: recovered held-out metrics for both models.
- `logs/evaluate_full_114548.out`, `logs/evaluate_full_114548_sacct.txt`: original
  evaluator output and recovered Slurm accounting record (User column omitted).
- `evaluation_recovery.json`: source paths, SHA-256 checksums and verification limits.
- `cleaning_audits/`: all monthly cleaning audits.
- `shared_summaries/`: summaries of shared-valid trips; includes zero-fare/miles records retained at the shared-cleaning stage. Do not treat these as Group A filtered summaries.
- `actual_submit_commands.txt`, `job_resources.txt`, `disk_usage.txt`, `logs/`: actual HPC run records.
- `environment.txt`, `requirements.txt`, `code_sha256.txt`: environment and source snapshot.

See [evaluation methods, results and reproduction](../../../docs/group_a/evaluation.md).

Large row-level data and predictions remain at
`/workspace/xyang666/nyc_tipping_A/full_v1` on HPC.

The collection-time `code_sha256.txt` refers to source paths on the original
`xingyou/group-a-full-data` branch. It is historical evidence, not checksums
of the reorganized checkout. See `docs/integration.md` at the repository root.
