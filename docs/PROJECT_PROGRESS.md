# Project progress log

## 2026-12-28 - Phase V3-0 / V3-1
- V3 package received (generator 3.0.0, seed 20261226); 13 data/metadata files hash-checked against simulation_config.json (all OK).
- Project at C:\Dev\SAE_Major_Project (outside OneDrive). Folders, venv, .gitignore, requirements created.
- Dataset selection rule committed before any modelling.

## 2026-12-28 - Phase V3-2 (audit), scripts 01-02
- 01_load_check: 43/43 PASS. 02_spacing_windows_check: 48/48 PASS.
- Eligible windows train/val/test 1,358,826 / 185,184 / 235,889; positive 12 h windows 137,284 / 18,902 / 23,710; patients with a positive window 1,471 / 216 / 253 (V2 test: 68).
- Evidence logs in reports/audit/. Findings F-001 to F-004 in docs/FINDINGS.md. Evidence index in docs/EVIDENCE_INDEX.md.

## 2026-12-28 - Phase V3-2 (audit), script 03
- 03_value_consistency_check: 80/80 PASS. Derived columns exact to rounding; labs are last-result-carried-forward with patient-specific schedules.
- Findings F-005 to F-009 in docs/FINDINGS.md. Open: F-004 (record length) and F-009 (lab-change count) shortcut tests go in script 05.

## 2026-12-29 - Phase V3-2 complete
- 05_shortcut_audit: record length leak measured (AUROC 0.842, excluded from inputs); elapsed time AUROC 0.543; static fields lift 1.96; laboratory clock lift 1.48. 06_audit_summary: AUDIT STATUS COMPLETE, 231 checks pass.
- Findings F-015 to F-019; F-004 and F-009 resolved. Assessment of V3 against the selection criteria: docs/DATASET_SELECTION_ASSESSMENT.md.
- Decision: four reference rows in every results table (constant, elapsed-time-only, static-only, laboratory-clock-only).

## 2026-12-29 - Phase V3-3 (EDA), script 07
- 07_eda_train (train only): 4/4 consistency checks. Findings F-020 to F-025 (EEG separates best but overlaps heavily; sedation confounds EEG; treatment mechanisms visible; event patients deviate before onset but this is not yet evidence that history helps).

## 2026-12-29 - Phase V3-4 and V3-3 diagnostic
- ml/data.py, ml/features.py, ml/preprocess.py with 15 tests; scripts 08 (30/30) and 09 (11/11) pass; preprocessor_v3.json fitted on training data only.
- 10_temporal_signal: history gives no demonstrated benefit to logistic regression at any k (gains +0.0006 to +0.0020 AP, all intervals include 0, all below 0.01). Findings F-027 to F-029.
- Nonlinear trajectory diagnostic pre-registered in docs/FEATURE_SETS.md.
