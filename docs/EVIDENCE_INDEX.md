# Evidence index
Every table and figure in the paper comes from a script in scripts/, is saved under reports/, and is listed here. Logs record the git commit that produced them.

| Evidence | Script | Output | Shows |
|---|---|---|---|
| Load and schema audit | scripts/01_load_check.py | reports/audit/01_load_check.txt | files, 32 columns, dtypes, no missing values, counts equal documentation |
| Spacing, windows, splits | scripts/02_spacing_windows_check.py | reports/audit/02_spacing_windows_check.txt | 5-minute grid, window and positive counts, no patient in two splits |
| Value consistency and lab schedule | scripts/03_value_consistency_check.py | reports/audit/03_*.csv, 03_value_consistency_check.txt, figures/03_*.png | flags, ranges, exact derived formulas, last-result-carried-forward labs, patient-specific lab schedules, redundancy, treatment mix |
| Label audit | scripts/04_label_audit.py | reports/audit/04_*.csv, 04_label_audit.txt, figures/04_*.png | every target recomputed from the audit key, onset distribution, prevalence over time, scenario event rates, replay label flips, MAP-change example |
| Audit summary | scripts/06_audit_summary.py | reports/audit/AUDIT_SUMMARY.md, 06_audit_summary.txt | one generated table of all audit logs, dataset facts and shortcut measurements |
| Exploratory analysis (train only) | scripts/07_eda_train.py | reports/eda/07_*.csv, figures/07_*.png, reports/audit/07_eda_train.txt | Table 1, feature separation and overlap, correlations, sedation confounding, treatment event study, peri-onset profiles, example trajectories |
| Data module check | scripts/08_data_module_check.py, tests/test_data.py | reports/audit/08_data_module_check.txt, 08_endpoint_summary.csv | ml/data.py reproduces the audited window and positive counts on all splits and the replay files; windows never cross patient or gap; MAP change equals an independent computation |
| Feature modules | ml/features.py, ml/preprocess.py, tests/test_features.py, scripts/09_features_preprocess.py | reports/audit/09_*.csv, 09_features_preprocess.txt, artifacts/preprocessor_v3.json | engineered and window-mean features equal the live single-window code, only past readings are used, scaler fitted on training data only and saved as JSON |
| Temporal-signal diagnostic | scripts/10_temporal_signal.py | reports/diagnostics/10_*.csv, figures/10_temporal_signal.png, reports/audit/10_temporal_signal.txt | does history add information beyond the latest reading for a logistic regression; pre-registered rule; paired bootstrap |
| Run tracker and evaluation | ml/evaluate.py, ml/tracking.py, tests/test_tracking.py | runs/<model>-<featureset>-<time>/ (config, metrics, figures), reports/experiment_results.csv | tie-aware patient-level bootstrap checked against scikit-learn; one evidence folder per run; the test split is blocked until the frozen evaluation |
