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
