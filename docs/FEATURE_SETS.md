# Pre-registered feature sets and the temporal-signal diagnostic (written before any validation modelling)

Date: 2026-12-29. Candidate sets are defined here and in ml/features.py; every set is run and every result is reported. A set added after looking at validation results is labelled POST HOC.

## Tabular sets (models M1 logistic regression, M2 random forest, M3 XGBoost)
| Set | Columns | Content |
|---|---|---|
| baseline28 | 28 | the 27 latest readings (modality order) plus MAP change = map[-1] - map[-13] |
| extended40 | 40 | baseline28 plus 12 engineered features over the last 12 readings (hr/MAP mean and std, SpO2 minimum, mean alpha/delta ratio, entropy change, slow/fast ratio, mean RMSSD and SDNN, shock index, pulse pressure) |
| mean72_55 | 55 | baseline28 plus the six-hour (72-reading) mean of each of the 27 columns |

## Temporal-signal diagnostic (script 10, logistic regression only, before any sequence model)
Sets: latest (= baseline28); mean_k only (27 means of the last k readings plus MAP change) and latest+mean_k (latest 27 + MAP change + 27 means), for k = 6, 12, 24, 48, 72.
Model: L2 logistic regression, C = 1.0 fixed (no tuning), scaler fitted on training windows' rows only (artifacts/preprocessor_v3.json).
Metrics: average precision (primary), AUROC, Brier, always next to the split's prevalence and to four reference rows: constant, elapsed-time-only, static-only, laboratory-clock-only (F-016 to F-018).
Evaluation: validation split. Paired patient-level bootstrap, 1,000 draws, seed 2026, for every difference against latest.
Decision rule, fixed now: history "helps" only if AP(latest+mean_k) minus AP(latest) has a paired 95% interval that excludes zero AND the difference is at least 0.01. Otherwise the report says no demonstrated benefit. All k values are reported, none dropped.

## Other fixed choices
Sequence input 72 x 27 in modality order (EEG 8, ECG+vitals 10, context 9); branches for the Transformer: EEG (72, 8), ECG+vitals (72, 10), context latest values (9), endpoint MAP change (1). Windows: ml/data.py. No feature uses patient id, elapsed time, record length, the audit key or the scenario.

## Implementation choice recorded before the diagnostic was run (2026-12-29)
Script 10 fits each logistic regression on every third training window (15 minutes apart; neighbouring windows share 71 of 72 readings) to keep the run short; validation uses all windows. C = 1.0, max_iter = 500, no tuning.
