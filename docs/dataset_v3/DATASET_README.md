# SAE Synthetic Dataset V3 — multimodal ICU time series for sepsis-associated encephalopathy (SAE) prognostication research

**Everything here is SIMULATED.** No row is a real patient, no label is a diagnosis, and no coefficient is clinically validated unless `references.md` / `SIMULATION_MODEL.md` say what supports it (most magnitudes are explicit modelling assumptions). Matching a published range does not establish clinical realism. Not for clinical use, treatment decisions or autonomous medical decision-making. Independent validation on genuine, appropriately authorised clinical data is still required.

Task: for a patient who **already has sepsis**, predict whether **SAE onset** occurs within the next 6 / 12 / 24 h from the previous 6 h (72 rows x 5 min). Primary target: `target_sae_12h`.

## 1. Contents

| file | what it is |
|---|---|
| `synthetic_sae_v3_{train,validation,test}.csv`, `synthetic_sae_v3_all.csv` | canonical 32-column modelling data (`all` = train + validation + test, byte for byte) |
| `synthetic_live_PT10007.csv` … `PT10012.csv` | 6 independent live-replay patients (id, time, 27 features; **no targets**) |
| `live_answer_key.csv` | outcomes of the live patients for retrospective evaluation only |
| `audit_v3.csv` | per-patient answer key: split, scenario, onset, follow-up, censoring, window counts. **Never a model input** |
| `laboratory_metadata.csv` | actual simulated lab sample times, result-availability times and values |
| `counts_v3.csv`, `ranges_v3.csv`, `clinical_reference_comparison.csv`, `correlation_summary_v3.csv` | counts, ranges + boundary frequencies, published-vs-simulated comparison, correlation/lag analysis |
| `simulation_config.json` | seeds, all parameters, scenario table, calibration record, bound-crossing log, SHA-256 of every data file, environment |
| `generate_v3.py` | complete generator (`--self-test`, `--calibrate`, `--set name=value`) |
| `verify_export.py`, `verification_report.txt` | independent verification code and its executed result |
| `diagnostics_v3.py`, `diagnostics_report.txt` | model-bias / shortcut diagnostics (train + validation only) incl. V2-vs-V3 |
| `sensitivity_v3.py`, `sensitivity_report.txt` | one-at-a-time parameter sensitivity on separate small cohorts |
| `merge_v2_v3.py` | V2 + V3 merge utility (run against your real V2 files — see §7) |
| `make_robustness_v3.py`, `robustness/` | OPTIONAL separate dataset with realistic missingness (validation split only) |
| `latent_trajectories_sample_v3.csv.gz` | hidden states + hazard for 100 patients, **for generator verification only; never train on it** |
| `plots/` | representative trajectories (incl. abnormal-but-no-SAE cases), distributions, onset times |
| `SIMULATION_MODEL.md`, `DATA_DICTIONARY.md`, `references.md` | methodology + coefficient table, column definitions, verified references |

## 2. Quick start

```bash
unzip SAE_V3.zip && cd SAE_V3
pip install -r requirements.txt
python verify_export.py --data-dir .            # ~40 s; re-derives every structural/outcome check from the CSVs
python generate_v3.py --self-test               # determinism, batch invariance, no outcome feedback, no future dependence
python generate_v3.py --out-dir regen --seed 20261226   # bit-identical regeneration (~2 min); hashes are in simulation_config.json
python merge_v2_v3.py --v2-dir ../SAE_synthetic_v2 --v3-dir . --out-dir merged
```
If you already have a folder called `SAE_V3`, extract elsewhere or use `--out-dir`/`--prefix`; the generator never overwrites unless you point it at the same directory.

## 3. Dataset at a glance (all numbers produced by the executed code)

| | train | validation | test | total |
|---|---|---|---|---|
| patients generated (PT2407–PT10006) | 5,800 | 800 | 1,000 | **7,600** |
| patients with ≥1 exported row | 5,769 | 797 | 996 | 7,562 |
| patients **eligible for sequence training** (≥1 complete 6-h window) | 5,384 | 750 | 932 | **7,066** |
| rows | 1,755,768 | 240,304 | 304,349 | 2,300,421 |
| eligible 72-row windows (prediction rows, t ≥ 360 min) | 1,358,826 | 185,184 | 235,889 | 1,779,899 |
| patients with SAE within 60 h | 2,169 (37.4%) | 322 (40.3%) | 383 (38.3%) | 2,874 (37.8%) |
| early onset (before any complete window, ≤ 6 h) | 357 | 46 | 65 | 468 (6.2%) |
| censored before 60 h (non-informative) | 160 | 19 | 24 | 203 |
| window prevalence 6 h / 12 h / 24 h | 5.5 / 10.1 / 17.4 % | 5.7 / 10.2 / 18.0 % | 5.5 / 10.1 / 17.3 % | 5.5 / 10.1 / 17.4 % |

Generated but without any exported row (onset in the first minutes or censored early) stay in `audit_v3.csv`: 31 / 3 / 4 patients. Live patients: PT10007–PT10012 (36 h = 432 rows each). Recording length varies from 5 min to 36 h (median 27.8 h).

## 4. Building model inputs (compatible with the V2 pipeline)

* One row = one 5-min interval, `minutes_since_sepsis` = 5, 10, 15 … Sort by patient then time; a window is 72 consecutive rows of one patient ending at the prediction row (first possible at minute 360).
* **27 features** = columns 3–29 (`age_years` … `creatinine_mg_dl`). Compute the 28th yourself from visible rows: `delta_map = map_values[-1] - map_values[-13]`. No hidden pre-sepsis history exists; there is no precomputed MAP-change column.
* Branches: EEG `(72, 8)` = 8 `eeg_*` columns; ECG + vitals `(72, 10)` = 3 `ecg_*` + `heart_rate_bpm … temperature_c`; clinical context `(9,)` = age, sex, comorbidity, ventilation, sedation, vasopressor (latest row) + lactate, glucose, creatinine.
* The 12 engineered features (`hr_mean_1h`, …, `pulse_pressure`) and the 55-feature variant are exactly reproducible from these rows (`diagnostics_v3.py` contains a reference implementation).
* **Never use** `patient_id`, `minutes_since_sepsis` (initially), `audit_v3.csv`, `dataset_mapping.csv`, the latent file, record length, time-to-end or future rows as predictors. Fit scalers on training data only. Targets: 1 iff `0 < onset − t ≤ H·60` (inclusive); post-onset rows are not exported; rows whose outcome cannot be established are removed (never labelled 0).

## 5. What differs from V2 (verified against your uploaded V2 files/generator)

| | V2 | V3 |
|---|---|---|
| event model | one additive sigmoid hazard on 3 correlated latents; events only after hour 12 | discrete-time survival with 9 pathways (neuro-slowing, sustained hypotension, hypoxaemia, metabolic, autonomic, systemic, sedation, 3 interactions), recovery protection, patient frailty; **events allowed from the first interval** |
| hidden states | 3 shared latents (`s`, `b`, `a`) drive every modality | separate illness, haemodynamic, respiratory, metabolic, renal, autonomic, cerebral-stress and EEG-slowing states with patient-specific cross-modal **delays** |
| treatments | indicators thresholded from the same latents | feedback policies on observed values: vasopressor titration to a MAP target (12 % non-responders), ventilation start/stop rules, semi-Markov sedation with effect-site lag; sedation confounds EEG |
| labs | fixed grids (glucose 2 h, lactate 4 h, creatinine 12 h) | patient-specific, value-dependent schedules, turn-around delays, timestamps in `laboratory_metadata.csv` |
| HRV | RMSSD median ≈ 37 ms, SDNN ≈ 51 ms (healthy-like) | log-normal state-space model; median RMSSD ≈ 14 ms / SDNN ≈ 20 ms (septic-ICU-like, see `clinical_reference_comparison.csv`); SDNN² = RMSSD²/2 + slow component² |
| MAP change | pre-computed using a hidden warm-up | removed |
| population | narrow ranges (SpO2 ≥ 90.5 %, lactate ≤ 12, comorbidities ≤ 4, 1 scenario) | 8 heterogeneous scenarios, wider/skewed ranges, bounded without edge spikes |
| live replay | file ends at onset (length leaks it) | fixed 36 h; post-onset rows included, onset only in the answer key |

Consequences measured in `diagnostics_report.txt` §D (validation cohorts only): V2 and V3 rows are **trivially separable** (AUROC 1.000; largest gaps in SpO2, SDNN, RMSSD, SBP). Logistic Regression trained on V2 reaches AP 0.414 on V2 validation but only 0.232 on V3 validation; trained on V3 it reaches 0.266 on V3 validation and 0.326 on V2 validation; trained on V2+V3 it reaches 0.391 (V2) / 0.265 (V3). Treat V2 and V3 as two *different* simulators, report results per version via `dataset_mapping.csv`, and never use version as a feature.

## 6. Verification status (only what was executed)

* `verification_report.txt`: **49 of 49 executed checks passed** (structure, 5-min grid, EEG sum = 1, alpha/delta, MAP, RR interval, binary flags, static columns, lab LOCF without back-fill, targets re-derived from audit for every row and horizon, nested targets, no post-onset rows, follow-up sufficiency, split separation, duplicate trajectories). One earlier run failed (0.085 % of MAP values below the 35 mmHg candidate bound); the generator was fixed (MAP bounded before SBP/DBP are derived) **before any model diagnostics were run**, and everything was regenerated and re-verified.
* Generator self-tests pass; a regenerated validation split and the six live files are byte-identical to the shipped ones.
* Executed on V2: `merge_v2_v3.py` on your real V2 files (all hard checks passed, §7); V2-vs-V3 identifiability and transfer.
* **Not done:** no MIMIC-IV, MIMIC-IV-Waveform or Harvard EEG Database patient-level records were accessed (restricted); only published statistics were used. No deep-learning models were trained. The optional robustness set exists only for the validation split.

## 7. Merging with V2

`merge_v2_v3.py` was run on the uploaded `SAE_synthetic_v2.zip` (1,920 / 240 / 240 patients, PT1–PT2400): columns, units, chronology, nested targets and onset consistency all passed; IDs are disjoint; the old `map_change_1h_mmhg` was dropped; train+train and validation+validation were concatenated; both test cohorts stay separate; `dataset_mapping.csv` holds version/scenario for subgroup analysis only. Patient totals: combined train 7,689 (1,920 + 5,769 V3 patients that have rows; 7,720 generated), combined validation 1,037 (1,040 generated), V2 frozen test 240, V3 fresh test 996 (1,000 generated). Follow-up compatibility: V2's README/generator state a 60 h hazard window with export ≤ 36 h and a full horizon at the last row, matching V3.

## 8. Known limitations

* Complete 5-min data without gaps, artefacts-of-care or informative missingness is a simplified benchmark (see `robustness/`); initial labs are assumed available at minute 0.
* EEG/ECG columns are simulated summaries, not signals; relative band-power levels have **no verified published numerical reference** (only directions: more delta/theta, less alpha/beta, lower coherence with delirium/encephalopathy).
* Delays, pathway weights and the brain–heart coupling are assumptions; the simulation encodes them, so correlations in the data are not clinical evidence.
* SAE incidence (≈ 40 % by 60 h) was calibrated to the published range only; ~16 % of events occur within the first 6 h (sickest scenarios).
* Even with all pathways, best single features (EEG slowing/entropy) carry ≈ 90 % of the AP of full reference models; the diagnostics report lists the details and what it does *not* show (e.g. it says nothing about Transformers).
* Sex has no effect on the hazard (published findings are inconsistent); sedation raises hazard (confounding by indication) — see `SIMULATION_MODEL.md`.
