# SIMULATION_MODEL.md — how SAE Synthetic Dataset V3 is generated, and what is (not) supported

All data are simulated. "Supported" below means *the direction of an effect is reported in the cited literature*; every magnitude, delay and threshold is a modelling assumption unless stated. Constants live in `generate_v3.py` (`P`, `SCEN`, static draws) and are dumped to `simulation_config.json`.

## 1. V2 limitations this version addresses
Single additive sigmoid hazard on three correlated latents; every modality read from the same few latents; events impossible before hour 12; one-feature dominance (6-h mean entropy AP 0.419); hidden warm-up for MAP change; fixed lab grids; few treatment effects; healthy-like HRV. V3 replaces them with separate latent organ-system states, patient-specific delays, feedback treatments, value-dependent lab schedules, a multi-pathway survival hazard that may fire from the first interval, and no hidden history. It was **not** designed so that any architecture wins: coefficients were never tuned on model scores (only the overall incidence was calibrated, on a separate stream — §8).

## 2. Time grid and follow-up
5-min steps, k = 0 … 720 (60 h). Sepsis onset = step 0; exported rows start at step 1 (minute 5). Planned exported monitoring ~ U(24, 36 h) per patient. 4 % of patients are administratively censored at U(18, 59 h) (independent of physiology). Export stops at min(planned monitoring, censoring, onset − 1 step). A row is kept only if all three labels are established: either an event within 24 h, or follow-up ≥ 24 h beyond the row. Post-onset rows are never exported (except live files, §9).

## 3. Latent states (all hidden, never exported)
Each patient has independent draws (own RNG stream `SeedSequence([seed, 3, patient_number])`) for: scenario, age (18 + 77·Beta(3.3, 2.2)), sex, comorbidity count (Poisson rising with age), cardiovascular / respiratory / metabolic / neurological / autonomic reserves, CKD, hypertension, diabetes, β-blocker, AF susceptibility, baseline physiology, cross-modal delays, treatment-policy thresholds, measurement-noise scale, EEG/HRV baseline offsets, frailty.

| state | meaning | key dynamics |
|---|---|---|
| S | systemic illness burden | scenario course: rise (amplitude dU, time constant) then response at t_resp with recovery fraction rho; multiplicative OU noise |
| H | haemodynamic burden | first-order lag (2 h) to c·v_H·S^1.15·(1.35 − CR) × lognormal OU + Poisson hypotension episodes; saturates at 4 |
| R | respiratory burden | lag 3 h to c·v_R·S^1.1·(1.35 − reserve) + desaturation episodes; reduced by ventilation (`vent_gain`) |
| M, lactate, glucose | metabolic burden and its read-outs | lactate = L0·exp(0.34·M + 0.30·H + 0.10·(S−1) + 0.9·vasopressor dose) with clearance lag; glucose log-OU with insulin-protocol switch and hypoglycaemia episodes |
| renal injury, creatinine | slow integrator of S and hypoperfusion | 14 h lag; baseline from sex/CKD |
| A | autonomic dysfunction | driven by S, H and a **delayed** EEG-slowing state (central autonomic link) |
| C → N | cerebral stress → EEG-slowing state | C integrates **delayed** inputs: MAP deficit below the patient's autoregulation limit, SpO2 below 92 %, metabolic load (lactate, glucose extremes, uraemia), systemic inflammation; N = logistic(3·(C(t−d) − θ_i) + OU noise) |
| u, kappa | shared central drive and brain–heart coupling | u (OU, 1.5 h) enters EEG entropy/delta/coherence, HRV and HR with weight kappa = 0.9·exp(−0.9·(0.5S + 0.5A)); coupling weakens with severity |

Delays (patient-specific log-normal, sigma 0.6, medians): MAP deficit→C 75 min, SpO2→C 110 min, metabolic→C 240 min, inflammation→C 180 min, C→N 60 min, N→A 90 min (range 5 min–12 h). **These are experimental assumptions**; `delay_scale` multiplies all of them (sensitivity in §10).

## 4. Scenarios (assumptions, not clinical subtypes)
circulatory 17 %, respiratory 14 %, neurological 9 %, metabolic 12 %, autonomic 8 %, mixed multisystem 17 %, recovering/treatment-responsive 13 %, stable 10 %. A scenario sets initial burden, rise/recovery course and organ-system vulnerability multipliers (table at the end of §7). It is **never** a label: patient-level event rates range 12 % (stable) to 61 % (mixed), and scenario is stored only in `audit_v3.csv`. The families echo, loosely, the ischaemic-hypoxic / metabolic / mixed SAE phenotypes of Lu et al. 2023.

## 5. Treatments and confounding (decisions use only present/past *observed, noisy* values)
* **Vasopressor**: dose moves toward a patient-specific MAP target (58–72 mmHg; SSC 2021 uses 65) using smoothed observed MAP and a 5–40 min decision lag; effect on MAP = g·90·dose/(0.12 + dose) with 20-min lag; 12 % poor responders. Raises HR slightly and lactate; lowers HRV. After a start, mean MAP rises ≈ +8 mmHg (`verification_report.txt`).
* **Mechanical ventilation**: starts when smoothed SpO2 < threshold (88.5 ± 1.5 %) or RR > threshold (33 ± 3) persists; stops after a 10–50 h minimum when SpO2 > 94.5 %, RR < 24 and dose < 0.04; improves SpO2 and sets respiratory rate.
* **Sedation (0–3)**: semi-Markov (re-evaluated about every 2.5 h) with targets depending on ventilation, respiratory/haemodynamic burden and patient preference; effect-site level lags 30 min; adds delta/theta, removes alpha/beta, lowers entropy, creates burst suppression at deep levels **without SAE** (+0.04 delta after a sedation increase in the data). Sedation also adds a small hazard term (confounding by indication; midazolam–SAE association is observational).
* Documented limitations: policies are simplified single-rule controllers; no fluids, steroids, antibiotics, dialysis, drug classes or ventilator settings; outcome never feeds back into treatment (verified by `--self-test`).

## 6. Observation models
EEG: four logits (delta, theta, alpha, beta) = baseline + patient offset + age + N + sedative load + AR(1) noise + artefacts (0.6 %/step, 1–3 steps, raises beta/delta); softmax ⇒ sum = 1; beta stored as 1 − (δ+θ+α); alpha/delta computed. Entropy and burst suppression are logistic; coherence linear (↓ with N, ↑ with sedation). HRV: ln RMSSD = ln(ref(age)) − 0.8·A − 0.28·sedation − vasopressor − 0.6·ln(HR/70) + coupling + AR noise (+ AF episodes), 2.5 ms floor; SDNN = sqrt(RMSSD²/2 + slow² + 2²) so the ratio varies (5–95 %: 0.8–3.7). Vitals: MAP, pulse pressure → SBP = MAP + 2PP/3, DBP = MAP − PP/3; MAP re-derived as (SBP+2DBP)/3 from exported values; patient-specific noise scale; line/probe artefacts. All values are smoothly confined to the candidate bounds (no spike at an edge); the share of raw values that would have crossed a bound is in `simulation_config.json` (≤ 0.9 % for any variable).
Labs: see `DATA_DICTIONARY.md`; samples and availability times are in `laboratory_metadata.csv`.

## 7. SAE outcome generation (discrete-time survival)
At step k, after states and observations are updated, the instantaneous rate (per hour) is

`rate = exp(frailty + 0.22·(age−65)/10 + 0.08·(comorb−2)) · psi · (hazard_scale · dyn + stat)`
`dyn  = c_neu·N^p + c_hem·pd + c_res·hx + c_met·met + c_i1·pd·hx + c_i2·met·pd + c_i3·N·max(S−0.8, 0)`
`stat = c_bg + c_aut·A^1.5 + c_sys·S² + c_sed·max(sedative load − 0.5, 0)·(1 + 0.02(age−65))`
`psi = exp(−12 · recovery rate)`, `P(onset in (t, t+5 min]) = 1 − exp(−rate·5/60)`, one uniform draw per step; the first success is the onset (`k+1`). `pd`, `hx`, `met` are exponentially weighted averages (3 h, 4 h, 6 h) starting at 0 at sepsis onset. The hazard uses only present/past latent states and no EEG/MAP/HRV threshold; identical physiology can give different outcomes (frailty SD 0.55). Targets are derived afterwards from the onset time: `1 iff 0 < onset − t ≤ H·60`.

### Coefficient table (generated from the live parameter dictionary)
| parameter | value | what it represents | basis | role in the simulation |
|---|---|---|---|---|
| `hz_c_bg` | 0.0004 | Background event rate (per h) unrelated to modelled physiology | simulation assumption | Sets the floor of the hazard |
| `hz_c_neu` | 0.03 | Rate coefficient for the EEG-slowing / neurological-dysfunction state N | direction supported by cited literature; magnitude is an assumption | Hazard grows with N**hz_p_neu; dominant pathway late in the stay |
| `hz_p_neu` | 2.2 | Convexity of the N pathway | simulation assumption | Little effect until N is clearly raised, then steep |
| `hz_c_hem` | 0.01 | Rate per unit of 3-h-averaged MAP deficit below the patient's autoregulation limit | direction supported by cited literature; magnitude is an assumption | Sustained hypotension raises hazard; brief dips do not |
| `hz_c_res` | 0.008 | Rate per unit of 4-h-averaged hypoxaemia exposure (SpO2 below 92%) | direction supported by cited literature; magnitude is an assumption | Sustained desaturation raises hazard |
| `hz_c_met` | 0.007 | Rate per unit of 6-h-averaged metabolic exposure (lactate, glucose extremes, uraemia) | direction supported by cited literature; magnitude is an assumption | Cumulative metabolic burden raises hazard |
| `hz_c_aut` | 0.0008 | Rate coefficient for autonomic dysfunction (A**1.5) | simulation assumption | Kept small: brain-heart decoupling in sepsis is documented, a causal path to SAE is not |
| `hz_c_sys` | 0.0005 | Rate coefficient for systemic illness burden (S**2) | simulation assumption | Higher systemic severity raises hazard |
| `hz_c_sed` | 0.001 | Rate per unit of sedative load above light sedation | direction supported by cited literature; magnitude is an assumption | Deliriogenic-sedation / confounding-by-indication pathway |
| `hz_c_i1` | 0.04 | Interaction: hypoperfusion x hypoxaemia ('two-hit') | simulation assumption | Non-additive: raises hazard only when both exposures coincide |
| `hz_c_i2` | 0.015 | Interaction: metabolic x hypoperfusion | simulation assumption | Non-additive pathway |
| `hz_c_i3` | 0.008 | Interaction: EEG slowing x systemic severity above 0.8 | simulation assumption | Non-additive pathway |
| `hz_rec` | 12.0 | Protective factor exp(-hz_rec * recovery rate), recovery rate = 4-h average rate of fall of S per hour | simulation assumption | Improving patients have lower hazard |
| `hz_age_per_decade` | 0.22 | Log-hazard increment per decade of age (reference 65 y) | direction supported by cited literature; magnitude is an assumption | Older patients at higher risk |
| `hz_cm` | 0.08 | Log-hazard increment per comorbidity (reference 2) | simulation assumption | More comorbidity, higher risk |
| `hz_male` | 0.0 | Log-hazard increment for male sex | simulation assumption | Set to 0: published sex effects are inconsistent |
| `hz_frailty_sd` | 0.55 | SD of unobserved patient-level log-susceptibility (multiplies every pathway) | simulation assumption | Guarantees unexplained heterogeneity: identical physiology can have different outcomes |
| `hazard_scale` | 4.0 | Multiplier on the exposure-driven pathways (N, hypoperfusion, hypoxaemia, metabolic, interactions) | calibrated to marginal incidence only | Calibrated ONLY to the overall ~40% incidence by 60 h on a separate stream |
| `tau_H` | 2.0 | Time constant (h) of haemodynamic burden lag | simulation assumption | Speed of circulatory change |
| `tau_R` | 3.0 | Time constant (h) of respiratory burden lag | simulation assumption | Speed of respiratory change |
| `tau_M` | 6.0 | Time constant (h) of metabolic burden lag | simulation assumption | Slow metabolic accumulation |
| `tau_A` | 3.0 | Time constant (h) of autonomic dysfunction lag | simulation assumption |  |
| `tau_L` | 2.5 | Median lactate clearance time constant (h) | simulation assumption | Patient-specific multiplier exp(0.3 z) |
| `tau_G` | 3.0 | Time constant (h) of glucose lag | simulation assumption |  |
| `tau_K` | 14.0 | Time constant (h) of creatinine lag | simulation assumption | Creatinine moves over many hours |
| `tau_C` | 6.0 | Median time constant (h) of cerebral stress integration | simulation assumption | Brain integrates insults slowly |
| `tau_N` | 2.0 | Time constant (h) of the stochastic part of the EEG-slowing logit | simulation assumption |  |
| `w_pd` | 0.95 | Weight of delayed MAP-deficit input to cerebral stress | direction supported by cited literature; magnitude is an assumption | Hypotension -> later cerebral stress |
| `w_hx` | 0.85 | Weight of delayed hypoxaemia input | direction supported by cited literature; magnitude is an assumption | Hypoxaemia -> later cerebral stress |
| `w_met` | 0.75 | Weight of delayed metabolic input | direction supported by cited literature; magnitude is an assumption | Metabolic disturbance -> later cerebral stress |
| `w_si` | 0.38 | Weight of delayed systemic-inflammation input | direction supported by cited literature; magnitude is an assumption | Neuro-inflammation proxy |
| `gam_N` | 3.0 | Steepness of logistic map from cerebral stress to EEG-slowing state | simulation assumption | Threshold-like onset of slowing |
| `mu_H` | 20.0 | MAP fall (mmHg) per unit haemodynamic burden before vasopressors | simulation assumption |  |
| `vent_gain` | 0.45 | Fractional reduction of respiratory burden by mechanical ventilation | direction supported by cited literature; magnitude is an assumption | Ventilation raises SpO2, lowers RR variability |
| `kappa0` | 0.9 | Strength of shared central drive between EEG and HRV when healthy | simulation assumption | Brain-heart coupling hypothesis (Admiraal 2017: coupling disrupted in sepsis) |
| `kappa_lam` | 0.9 | Decay of that coupling with systemic severity and autonomic dysfunction | simulation assumption | Coupling weakens as illness worsens |

Cross-modal delays (patient-specific, log-normal, sigma 0.6; EXPERIMENTAL simulation parameters, scaled by `delay_scale`): MAP deficit -> cerebral stress median 75 min; hypoxaemia -> 110 min; metabolic -> 240 min; systemic inflammation -> 180 min; cerebral stress -> EEG slowing 60 min; EEG slowing -> autonomic dysfunction 90 min (clamped to 5 min - 12 h).

Scenario table (assumptions): circulatory: S0=1.1, dU=0.5, rho=0.35, t_resp_h=14.0, vH=1.8, vR=0.8, vM=1.0, vN=1.0, vA=1.0, epiH=2.5, epiR=0.6, epiM=0.8; respiratory: S0=1.0, dU=0.45, rho=0.35, t_resp_h=16.0, vH=0.8, vR=1.9, vM=1.0, vN=1.0, vA=0.9, epiH=0.6, epiR=2.5, epiM=0.8; neurological: S0=0.9, dU=0.4, rho=0.3, t_resp_h=18.0, vH=0.9, vR=0.9, vM=0.9, vN=1.9, vA=1.1, epiH=0.8, epiR=0.8, epiM=0.8; metabolic: S0=1.0, dU=0.45, rho=0.3, t_resp_h=16.0, vH=0.9, vR=0.9, vM=1.9, vN=1.1, vA=0.9, epiH=0.8, epiR=0.8, epiM=2.5; autonomic: S0=0.95, dU=0.4, rho=0.3, t_resp_h=16.0, vH=1.0, vR=0.9, vM=1.0, vN=1.1, vA=1.9, epiH=1.0, epiR=0.8, epiM=0.8; mixed_multisystem: S0=1.4, dU=0.7, rho=0.25, t_resp_h=22.0, vH=1.4, vR=1.4, vM=1.4, vN=1.4, vA=1.3, epiH=1.6, epiR=1.6, epiM=1.6; recovering_responsive: S0=1.0, dU=0.1, rho=0.75, t_resp_h=5.0, vH=1.0, vR=1.0, vM=1.0, vN=1.0, vA=1.0, epiH=0.8, epiR=0.8, epiM=0.8; stable: S0=0.55, dU=0.05, rho=0.4, t_resp_h=10.0, vH=0.6, vR=0.6, vM=0.6, vN=0.7, vA=0.7, epiH=0.3, epiR=0.3, epiM=0.3

## 8. Calibration (the only fitting step)
`hazard_scale` was set so that ≈ 40 % of simulated patients have a first SAE within 60 h (3,000-patient calibration stream, patient numbers 6,000,000+, never exported): incidence 40.3 %, ≤ 6 h 7.3 %, ≤ 24 h 24.7 %, median onset 18.7 h. Published SAE incidence spans roughly 9–76 % depending on definition (Sonneville 2023; Lu 2023). **No machine-learning score was used.** Other constants were set from first principles or to bring marginals near the published comparators (HR, MAP, lactate, creatinine, HRV) *before* any diagnostics; one structural bug (MAP below 35 mmHg) was fixed after verification and before diagnostics.

## 9. Live patients
Six candidates per narrative (300 independent simulations each from separate streams) were screened by rule — e.g. neurological scenario with onset 14–30 h; hypotension (< 60 mmHg for ≥ 1 h in the first 12 h) before an onset at 16–34 h; SpO2 < 90 % ≥ 1 h first; severe abnormalities (≥ 1 h MAP < 55 and lactate ≥ 4) with no SAE in 60 h; vasopressors started then stopped; fully stable. The first match is used unedited. This is selection, not manipulation, but live patients are *not* a random sample.

## 10. Sensitivity analysis (executed; `sensitivity_report.txt`)
One-at-a-time changes on 1,500 fresh patients each. Highlights: delays ×0.5 / ×2 shift median onset 18.4 → 20.8 h but leave incidence and window prevalence essentially unchanged and move a latest-value LogReg AP within noise (0.208 / 0.225 vs 0.206); halving or ×1.5 the EEG-slowing pathway moves incidence 33–41 % and LogReg AP 0.171–0.292 (the dominant knob); the hypotension pathway ×0.5/×1.5 barely changes anything; frailty SD 0.3 / 0.8 changes AP 0.279 / 0.187 (irreducible uncertainty); coupling strength (kappa0 = 0 vs 1.4) changes covariance structure only. These runs describe robustness; they are not a tuning loop.
```
SAE V3 PARAMETER SENSITIVITY (one-at-a-time; 1,500 independent patients per row from streams 7,000,000+; SIMULATED data)
Purpose: document how dataset-level properties depend on assumed/experimental parameters. NOT a tuning loop; nothing here changes the released dataset.
LR_latest27 = Logistic Regression on the 27 latest values (train 1,000 patients / test 500), target_sae_12h, windows with >=6 h history.
With 500 test patients, AP/AUROC differences below ~0.03 / 0.02 are within sampling noise (compare the baseline's bootstrap CIs in diagnostics_report.txt).

                           setting  incidence_60h  onset_le_6h_of_all  median_onset_h  prevalence_12h_windows  AUROC_delta_power_latest  LR_latest27_AUROC  LR_latest27_AP
                          baseline         0.3773              0.0773         19.0833                  0.0947                    0.6989             0.7387          0.2059
                       delays x0.5         0.3767              0.0813         18.4167                  0.0960                    0.7052             0.7382          0.2082
                         delays x2         0.3727              0.0673         20.7500                  0.0973                    0.7056             0.7494          0.2250
 EEG-slowing pathway hz_c_neu x0.5         0.3340              0.0660         20.1667                  0.0834                    0.6954             0.7260          0.1708
 EEG-slowing pathway hz_c_neu x1.5         0.4107              0.0880         19.0417                  0.1141                    0.7378             0.7772          0.2917
 hypotension pathway hz_c_hem x0.5         0.3687              0.0713         19.3333                  0.0938                    0.7004             0.7424          0.2202
 hypotension pathway hz_c_hem x1.5         0.3860              0.0813         19.0000                  0.0982                    0.7004             0.7388          0.2253
                    frailty SD 0.3         0.3787              0.0700         20.3333                  0.0991                    0.7319             0.7720          0.2793
                    frailty SD 0.8         0.3840              0.0833         18.7917                  0.0994                    0.6737             0.7064          0.1866
no brain-heart coupling (kappa0=0)         0.3773              0.0773         19.0833                  0.0947                    0.6991             0.7388          0.2064
    stronger coupling (kappa0=1.4)         0.3773              0.0773         19.0833                  0.0947                    0.6978             0.7378          0.2054

```

## 11. Diagnostics (executed once; `diagnostics_report.txt`)
Validation prevalence 10.2 % (12 h). Untuned Logistic Regression 28/55 features AP 0.266/0.269, AUROC 0.767/0.768; XGBoost 28/40/55 AP 0.254/0.250/0.262 — **no advantage for the nonlinear model**; best single feature (relative delta power) AP 0.241 (≈ 90 % of the full models'); ordered hourly features AP 0.267 vs order-shuffled 0.252 (small temporal gain); modalities are complementary (EEG 0.208, vitals 0.190, context + labs 0.226, all 0.260); time alone AUROC 0.55; age/sex/comorbidity alone AUROC 0.68; delayed-effect event studies show +0.03 (hypotension) and +0.05 (hypoxaemia) delta power 2–4 h after sustained episodes. A final-recording-length feature would give AUROC 0.84 — a **leak** that must never be used. These findings were not used to modify the simulator, and the Transformer has not been evaluated.

## 12. Intentionally not done
No hazard thresholds on EEG/MAP/HRV; no stronger deterioration for patients assigned a future event; no coefficient tuned to any model score; no use of the fresh test cohort for any decision; no claim of clinical realism or validation.

Scenario table (columns S0, dU, rho, t_resp_h, vH, vR, vM, vN, vA, epiH, epiR, epiM) is printed at the end of the coefficient table above.
