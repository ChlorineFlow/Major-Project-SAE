# DATA DICTIONARY — SAE Synthetic Dataset V3 (all values simulated)

## A. Canonical modelling files (32 columns, exact order)

Files: `synthetic_sae_v3_{all,train,validation,test}.csv`. One row = one 5-minute interval. Complete data: no NaN/inf, no missingness indicators. Units are original simulated units (no scaling). Totals: 2 metadata + 6 clinical context + 8 EEG + 3 ECG + 7 vitals + 3 laboratory + 3 targets = 32; 27 retained predictors (columns 3–29).

| # | column | type | unit / range | definition | how it is generated / notes |
|---|---|---|---|---|---|
| 1 | `patient_id` | string | — | Unique synthetic patient identifier PT<number>. Modelling patients PT2407–PT10006; live-demo patients PT10007–PT10012. | Never a model input. |
| 2 | `minutes_since_sepsis` | int | min | Minutes since simulated sepsis onset; 5, 10, 15 … (max 2160). | Each row ends a 5-min interval. Exclude from primary predictors; keep for ordering/timing-bias analysis. |
| 3 | `age_years` | int | years | Age 18–95 (rounded from a Beta(3.3, 2.2) draw on 18–95). | Static per patient. |
| 4 | `sex_male` | 0/1 | — | 1 = male in this simulation (57 %). | Static; no direct hazard effect. |
| 5 | `comorbidity_count` | int | count | Number of existing conditions 0–8 (Poisson, rises with age). | Static; modestly raises hazard and lowers reserves. |
| 6 | `mechanical_ventilation` | 0/1 | — | Ventilation active in this interval. | Changes over time: starts when smoothed observed SpO2 < threshold or RR > threshold for several steps (patient-specific), stops after a minimum duration when stable. Never uses the future outcome. |
| 7 | `sedation_level_sim_0_3` | int | ordinal (synthetic) | 0 none … 3 deep. NOT RASS or any validated scale. | Semi-Markov re-evaluation about every 2.5 h with a target set by ventilation, respiratory/haemodynamic burden and patient preference; effect-site lag 30 min; confounds EEG. |
| 8 | `vasopressor_exposure` | 0/1 | — | Active simulated vasopressor exposure (dose > 0.02). | Dose titrated to a patient-specific MAP target (58–72 mmHg) from smoothed observed MAP with a 5–40 min decision lag; 12 % are poor responders. |
| 9 | `eeg_delta_rel_power` | fraction | 0–1 | Relative delta band power. | Softmax over four band logits; rises with the EEG-slowing state and sedation; strictly positive. |
| 10 | `eeg_theta_rel_power` | fraction | 0–1 | Relative theta band power. | as above |
| 11 | `eeg_alpha_rel_power` | fraction | 0–1 | Relative alpha band power. | falls with slowing/age; as above |
| 12 | `eeg_beta_rel_power` | fraction | 0–1 | Relative beta band power. | falls with slowing; artefact bursts raise it. Stored as 1 − (delta + theta + alpha) after 4-dp rounding so the four sum to 1. |
| 13 | `eeg_alpha_delta_ratio` | ratio | — | alpha / delta computed from the exported (rounded) values, 4 dp. | Not randomised. |
| 14 | `eeg_burst_suppression_pct` | % | 0–100 | Simulated burst-suppression percentage. | Logistic in sedative load and severe slowing; small positive floor (≈0.15–0.25 %), not exactly zero. |
| 15 | `eeg_spectral_entropy` | normalised | 0.12–0.985 | Normalised EEG complexity. | Logistic: falls with slowing, sedation, age and burst suppression; coupled to band composition and to a shared slow drive; low entropy does NOT imply SAE. |
| 16 | `eeg_mean_coherence` | 0–1 | 0–1 | Simulated global synchronisation. | Lower with slowing (direction after Urdanibia-Centelles 2021), higher with sedation. |
| 17 | `ecg_mean_rr_ms` | ms | — | 60000 / heart rate, 1 dp, computed from the exported heart rate. | Approximation used by the V2 pipeline too. |
| 18 | `ecg_rmssd_ms` | ms | — | Short-term HRV summary. | Log-normal model: age, autonomic dysfunction, sedation, vasopressor, heart rate, shared central drive, AF episodes; 2.5 ms timing-jitter floor. Not extracted from simulated R-R series. |
| 19 | `ecg_sdnn_ms` | ms | — | HRV summary. | sqrt(RMSSD²/2 + slow component² + 2²) — not a fixed RMSSD multiple. |
| 20 | `heart_rate_bpm` | beats/min | — | Heart rate. | Baseline + compensatory response to haemodynamic burden (patient-specific gain, blunted by autonomic dysfunction/β-blocker), fever, vasopressor, sedation, AF. |
| 21 | `sbp_mmhg` | mmHg | — | Systolic pressure = MAP + 2·PP/3. | Derived from bounded MAP and pulse pressure. |
| 22 | `dbp_mmhg` | mmHg | — | Diastolic pressure = MAP − PP/3. | Derived. |
| 23 | `map_mmhg` | mmHg | — | (SBP + 2·DBP)/3 from the exported values, 2 dp. | Always between DBP and SBP. |
| 24 | `spo2_pct` | % | 80–100 | Oxygen saturation. | Falls with respiratory burden (reduced by ventilation); probe-dropout artefacts. |
| 25 | `respiratory_rate_bpm` | breaths/min | — | Respiratory rate. | Respiratory burden, metabolic acidosis, fever, sepsis severity; blended toward the set rate when ventilated. |
| 26 | `temperature_c` | °C | 34.5–41 | Body temperature. | Illness-linked (≈10 % hypothermic responders), circadian term, antipyretic episodes. |
| 27 | `lactate_mmol_l` | mmol/L | 0.4–18 | Latest available lactate result (last observation carried forward). | Sampling interval 2/4/12 h depending on the last value × patient factor; turnaround 5–40 min; times in laboratory_metadata.csv. |
| 28 | `glucose_mg_dl` | mg/dL | 40–400 | Latest available glucose (integer). | Interval 2 h if >180 or <80 else 6 h; point-of-care turnaround 5 min; insulin-protocol and hypoglycaemia episodes. |
| 29 | `creatinine_mg_dl` | mg/dL | 0.2–10 | Latest available creatinine. | Interval 12 h if ≥2 else 24 h; turnaround ≈ 1–2 h; slow renal-injury state. |
| 30 | `target_sae_6h` | 0/1 | — | 1 iff first SAE onset occurs after this row and within 6 h (inclusive). | From the simulated onset time only. |
| 31 | `target_sae_12h` | 0/1 | — | Same for 12 h. **Primary target.** |  |
| 32 | `target_sae_24h` | 0/1 | — | Same for 24 h. | Nested: 6h ≤ 12h ≤ 24h. |

Same-row mathematically derived columns (3): `eeg_alpha_delta_ratio`, `ecg_mean_rr_ms`, `map_mmhg`. Feature classes: simulated clinical variables (15) = 6 context columns + heart rate, SBP, DBP, SpO2, respiratory rate, temperature + 3 labs; simulated signal-processing summaries (9) = 7 EEG columns (excluding the derived ratio) + RMSSD + SDNN; same-row derived (3) = the three above. Not generated: `map_change_1h_mmhg` (compute from visible rows) and the 12 engineered features.

## B. Live files
`synthetic_live_PT100xx.csv`: 29 columns (`patient_id`, `minutes_since_sepsis`, the 27 features), 432 rows (36 h) each, **no target columns**. Rows at/after the simulated onset are still included (so file length does not reveal the outcome); `live_answer_key.csv` gives the onset. Replay 1 row/s = 5 min.

## C. Auxiliary files

**audit_v3.csv** (one row per generated patient incl. live; answer key, never a predictor): `patient_id, dataset_split, dataset_version, scenario_id, simulation_scenario, event_indicator` (SAE onset observed within follow-up), `sae_onset_min` (empty = none), `follow_up_end_min` (3600 unless censored), `censored_before_60h`, `planned_monitoring_min` (24–36 h), `exported_duration_min`, `n_exported_rows`, `n_eligible_windows` (exported rows with t ≥ 360 min), `early_onset_before_first_window` (onset ≤ 360 min), `onset_within_12h`, `n_pos_windows_6h/12h/24h`, `age_years, sex_male, comorbidity_count`.

**laboratory_metadata.csv**: `patient_id, dataset_split, lab_name, sample_index, sample_minute, result_available_minute, value, unit`. The CSV column equals the last value whose `result_available_minute` ≤ the row time. Initial results (sample 0) are available at minute 0 — a documented simplification.

**live_answer_key.csv**: `patient_id, demo_scenario, simulation_scenario, event_within_60h, sae_onset_min, rows_in_file, file_end_min, first_post_onset_row_min, target_rule, selection_rule, candidate_stream_id, n_candidates_simulated, note`. Live patients were chosen by rejection among 300 independent candidates per narrative; physiology was not edited.

**counts_v3.csv**, **ranges_v3.csv** (min/percentiles/max, fraction exactly at or within 1 % of each candidate bound), **clinical_reference_comparison.csv** (published value + citation + limitations next to simulated mean/median/SD/IQR/min/max), **correlation_summary_v3.csv** (pooled Pearson/Spearman, patient-level, within-patient and best lagged cross-correlation; correlation is not causation).

**simulation_config.json**: seeds, RNG scheme, every parameter, scenario table, calibration record, fraction of raw simulated values that crossed each physiological bound before smooth confinement, rounding rules, SHA-256 of all data files, generator SHA-256, package versions.

**dataset_mapping.csv** (produced by `merge_v2_v3.py`): `patient_id, dataset_version, split, simulation_scenario` — for subgroup analysis only.
