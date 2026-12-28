# Dataset selection rule (written before any V3 modelling in this repository)

Date: 2026-12-28

V3 was created after V2 results were known (deep models did not beat simple ones) and was designed to be more heterogeneous and to include delayed cross-modal effects. This is disclosed in the report.
V3 was generated with an AI assistant (Claude) from the team's written specification. Before this rule was written, ONE diagnostics pass was run on V3 TRAIN and VALIDATION only (reference models, single features, ablations, shortcut checks: docs/dataset_v3/diagnostics_report.txt) plus a parameter-sensitivity study on separate cohorts. The V3 test cohort was never used for any modelling, and the simulator was not changed after those results.

The primary dataset is NOT chosen by which model wins or which score is higher. Results from both datasets are always reported side by side.

Criteria, judged from the generator, data dictionary and audit only:
1. Integrity: the full audit passes (schema, spacing, window counts, labels reproduced from the audit key, no patient overlap, no outcome-revealing columns).
2. Documented mechanism: the outcome mechanism is written in the generator and README with a clinical rationale that does not refer to model behaviour.
3. Shortcuts: record length, elapsed time and lab refresh clock are examined; the time-only baseline is near no-skill. Known in advance for V3: records stop before onset, so record length reveals the outcome. It must be measured and kept out of the inputs.
4. Sample size: the number of event patients per split is reported and is not smaller than V2's (68 in test).
5. Testability: it is documented whether the outcome depends on temporal patterns (change, history) or only on the current state.
6. No dataset is edited after model results are seen. A change creates a new version with a new name.

The dataset meeting more criteria is the primary one for the demo. Nothing is deleted. V2 stays available and in the report.
