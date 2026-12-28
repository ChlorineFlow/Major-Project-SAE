# Findings register
Every claim in the paper must trace to a row here and to a file under reports/.
Status: AUDIT = data-integrity fact | VAL = validation result (optimistic if used for choices) | TEST = single frozen test evaluation | POSTHOC = chosen after looking | PENDING

| ID | Date | Phase | Finding | Evidence | Status |
|----|------|-------|---------|----------|--------|
| F-001 | 2026-12-28 | V3-2 | The three modelling CSVs load with the 32 documented columns in order and correct dtypes, no missing or infinite values; row and patient counts equal counts_v3.csv; id blocks as documented; the 6 replay files carry no target columns. | reports/audit/01_load_check.txt | AUDIT |
| F-002 | 2026-12-28 | V3-2 | Every patient is one contiguous block of exactly 5-minute readings from minute 5 (max 2160), no duplicates. Eligible 72-row windows: train 1,358,826 / validation 185,184 / test 235,889. Positive 12 h windows: 137,284 / 18,902 / 23,710 (prevalence 10.10 / 10.21 / 10.05 %). No patient in two splits; all.csv equals train+validation+test byte for byte. | reports/audit/02_spacing_windows_check.txt | AUDIT |
| F-003 | 2026-12-28 | V3-2 | Patients with at least one positive 12 h window: 1,471 / 216 / 253 (V2 test: 68). Event patients, not windows, set the effective sample size for confidence intervals. | reports/audit/02_spacing_windows_check.txt | AUDIT |
| F-004 | 2026-12-28 | V3-2 | Record length is expected to reveal the outcome (records stop before onset). To be measured in script 05 and kept out of all inputs. | - | PENDING |
