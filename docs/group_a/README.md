# Group A: start here

Use [the full-data handoff](group_a_full_handoff.md), then
[the full-data workflow](group_a_full_running.md) and
[numerical validation](group_a_full_validation.md).

Current implementation: `scripts/group_a/full/` from the repository root.
Final results: `reports/group_a/full/`. All 48 months are represented in the
saved split and prediction manifests. A completed prediction check verifies
identities and probability validity.
The separately recovered [held-out evaluation](evaluation.md) supplies pooled
approximate ROC-AUC, Brier score, log loss and classification metrics, with the
recovered computation, original CSV and job 114548 output. The script now accepts
input/output arguments; the evaluation guide records that adaptation. No calibration or robustness
analysis is claimed by this recovery.

The earlier [plan](group_a_plan.md) and [sample running notes](group_a_running.md)
refer to the 0.5% analysis now in `scripts/group_a/sample/` and
`reports/group_a/sample/`. In particular, `group_a_full_results.csv` inside the
sample directory means the fuller formula fitted to the sample, not a full-data fit.
