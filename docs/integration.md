# Team branch integration

## Sources

The base `main` commit was `0a8dda2337ffa6c3ce03780081e8a05c7e84ed18`.
It already merged PR #2, `lanxin-Y/group-b-diagnostics` at `c29ff9c`, including
`youming/group-b-positive-tip-modeling` at `3fb9101` and shared cleaning at `7634367`.
Those branches were not merged again.

This integration merges `xingyou/group-a-full-data` at
`12735c455c6e19ddcc1def3f9f3212abcdc1606f` (which includes `xingyou/group-a`
at `73249cc`) and `qliu445/visualization` at
`a7149fae4069eecd12ffa86f188b944c931a01f1`. Merge commits retain contributor
history. The sole merge conflict was `.gitignore`; the more complete main
version already contained both Group A patterns and was retained.

## Organization changes

Group A code is under `scripts/group_a/full/` and `scripts/group_a/sample/`;
its documentation is under `docs/group_a/`; reports are under
`reports/group_a/full/` and `reports/group_a/sample/`. See
[path_migration.tsv](path_migration.tsv) for the original-to-current path map.
References and validation imports point to the new paths. The active Group A
dependency file uses the shared dependency ranges; the original HPC snapshot
is preserved within the full-data report directory. The visualization prediction
job reads committed Group B population coefficients directly.

Historical coefficient CSVs, model arrays, manifests, audits, summaries, logs,
figures and original `code_sha256.txt` are preserved byte-for-byte. Checksum
paths inside that original file identify the original branch's layout, not the
current checkout. Likewise, the commands and paths inside historical logs are
records of past runs. `collect_handoff.sh` remains restricted to its original
publication branch and is not an integration or routine analysis command.

## Scientific boundaries and unfinished analysis

The integration does not refit or change statistical models. Group A retains
Other/Unknown boroughs, while Group B's documented model maps special borough
labels to Manhattan. Group A uses a random fixed split; Group B uses a temporal
split. Read the respective handoffs when interpreting results.

The Group A artifacts supplied at integration verified fitting and prediction
identities, without test-set performance metrics. A subsequent recovery adds
[the recovered held-out evaluation, metrics and job 114548 evidence](group_a/evaluation.md).
Calibration and robustness analysis remain outside that recovery. Visualization
is descriptive and is not a substitute for model evaluation. Neither integration
nor recovery submits new HPC jobs or changes permissions.

Local verification uses existing Group B tests, a synthetic Group A logistic
solver comparison against statsmodels, and cross-component population/model
checks against committed reports. Full-population reruns require HPC data;
local checks do not establish a fresh full-data replication.

## Verification of this integration

- `python -m pytest -q`: 34 passed, including the two Group A solver cases and
  two cross-component integration checks.
- Group B full-population acceptance and population diagnostics acceptance: PASS.
- 239 original Group A, Group B and visualization result artifacts compared
  byte-for-byte with source branches; all match (report README text excluded).
- Local Markdown links, Python compilation, Shell/Slurm syntax, dependency
  consistency (`pip check`) and whitespace checks: PASS.

This local run used Python 3.14. Root instructions target Python 3.11+; other
Python versions and actual Slurm execution were not rerun during integration.
