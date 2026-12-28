#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_robustness_v3.py -- OPTIONAL, SEPARATE robustness variant of a V3 split with realistic missingness.

The primary V3 benchmark is deliberately COMPLETE (no NaN).  Real ICU streams are not.  This script post-processes any V3 split
CSV into a variant with: (1) EEG outages (electrode detachment / artefact rejection), (2) ECG / blood-pressure / SpO2-RR-temperature
outages, (3) isolated dropped cells, (4) initial laboratory results not yet available for 30 % of patients.  All rates below are
ASSUMPTIONS, not measured.  Derived columns stay consistent (mean RR goes missing with heart rate; MAP/SBP/DBP together).  Targets,
static columns and treatment flags are untouched; no missingness-indicator columns are added.  Keep this file separate from the
complete-data benchmark.

python make_robustness_v3.py --in synthetic_sae_v3_validation.csv --out robustness/synthetic_sae_v3_validation_robustness.csv --seed 7
"""
import argparse, json, os
import numpy as np, pandas as pd

EEG = ["eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power", "eeg_alpha_delta_ratio",
       "eeg_burst_suppression_pct", "eeg_spectral_entropy", "eeg_mean_coherence"]
GROUPS = {"ecg_hr": ["ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms", "heart_rate_bpm"], "bp": ["sbp_mmhg", "dbp_mmhg", "map_mmhg"],
          "resp_temp": ["spo2_pct", "respiratory_rate_bpm", "temperature_c"]}
LABS = ["lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl"]
RATES = dict(eeg_outages_per_patient=1.2, eeg_outage_minutes=(15, 180), vital_outages_per_patient=1.5, vital_outage_minutes=(5, 45),
             isolated_cell_dropout=0.005, p_initial_labs_missing=0.30, initial_lab_delay_minutes=(60, 360))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    df = pd.read_csv(a.inp)
    pn = df.patient_id.str.slice(2).astype(int).to_numpy(); t = df.minutes_since_sepsis.to_numpy()
    st = np.r_[0, np.nonzero(pn[1:] != pn[:-1])[0] + 1]; en = np.r_[st[1:], len(df)]
    M = {c: np.zeros(len(df), bool) for c in EEG + sum(GROUPS.values(), []) + LABS}
    for s, e in zip(st, en):
        rng = np.random.default_rng(np.random.SeedSequence([a.seed, 77, int(pn[s])])); n = e - s
        for _ in range(rng.poisson(RATES["eeg_outages_per_patient"])):
            i = rng.integers(0, n); L = rng.integers(RATES["eeg_outage_minutes"][0] // 5, RATES["eeg_outage_minutes"][1] // 5 + 1)
            for c in EEG: M[c][s + i:min(s + i + L, e)] = True
        for _ in range(rng.poisson(RATES["vital_outages_per_patient"])):
            i = rng.integers(0, n); L = rng.integers(RATES["vital_outage_minutes"][0] // 5, RATES["vital_outage_minutes"][1] // 5 + 1)
            g = list(GROUPS)[rng.integers(0, 3)]
            for c in GROUPS[g]: M[c][s + i:min(s + i + L, e)] = True
        for g, cols in GROUPS.items():                       # isolated dropped cells (whole tied group together)
            drop = rng.random(n) < RATES["isolated_cell_dropout"]
            for c in cols: M[c][s:e] |= drop
        if rng.random() < RATES["p_initial_labs_missing"]:
            first = int(rng.integers(RATES["initial_lab_delay_minutes"][0], RATES["initial_lab_delay_minutes"][1] + 1))
            for c in LABS: M[c][s:e] |= (t[s:e] < first)
    out = df.copy()
    for c, m in M.items():
        out[c] = out[c].astype("float64"); out.loc[m, c] = np.nan
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    json.dump(dict(assumed_rates=RATES, seed=a.seed, source=os.path.basename(a.inp), missing_fraction={c: round(float(m.mean()), 4) for c, m in M.items()},
                   rows=len(df), note="Optional robustness variant; the primary V3 benchmark is complete."),
              open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=1)
    print({c: round(float(m.mean()), 3) for c, m in M.items() if m.any()})


if __name__ == "__main__":
    main()
