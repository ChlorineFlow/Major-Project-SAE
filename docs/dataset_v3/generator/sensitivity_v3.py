#!/usr/bin/env python3
"""
sensitivity_v3.py -- one-at-a-time sensitivity of dataset-level properties to the EXPERIMENTAL / ASSUMED simulation parameters.

Purpose: show how much the *qualitative* character of the simulated benchmark (incidence, onset timing, 12-h window prevalence,
informativeness of EEG slowing, a quick latest-value Logistic Regression) depends on the delay and hazard assumptions.
It is documentation of robustness, NOT a tuning loop: nothing here may be used to change the released dataset.
Uses its own patient streams (7,000,000+) and its own small cohorts; never touches the exported cohorts.
"""
import sys, time, json
import numpy as np, pandas as pd
import generate_v3 as g
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

N, SEED = 1500, 20261226
SETTINGS = [("baseline", {}), ("delays x0.5", {"delay_scale": 0.5}), ("delays x2", {"delay_scale": 2.0}),
            ("EEG-slowing pathway hz_c_neu x0.5", {"hz_c_neu": 0.015}), ("EEG-slowing pathway hz_c_neu x1.5", {"hz_c_neu": 0.045}),
            ("hypotension pathway hz_c_hem x0.5", {"hz_c_hem": 0.005}), ("hypotension pathway hz_c_hem x1.5", {"hz_c_hem": 0.015}),
            ("frailty SD 0.3", {"hz_frailty_sd": 0.3}), ("frailty SD 0.8", {"hz_frailty_sd": 0.8}),
            ("no brain-heart coupling (kappa0=0)", {"kappa0": 0.0}), ("stronger coupling (kappa0=1.4)", {"kappa0": 1.4})]


def run(over, sets=SETTINGS):
    P0 = dict(g.P); g.P.update(over)
    dfs, auds = [], []
    for i in range(0, N, 500):
        pn = [7_000_000 + j for j in range(i, i + 500)]
        zs, us, ab, Z, U = g.draw_batch(SEED, pn)
        r = g.simulate(zs, us, ab, Z, U)
        df, aud, _ = g.build_export(r, pn, "sens")
        dfs.append(df); auds.append(aud)
    g.P.clear(); g.P.update(P0)
    df, aud = pd.concat(dfs, ignore_index=True), pd.concat(auds, ignore_index=True)
    w = df[df.minutes_since_sepsis >= 360].copy(); w["pn"] = w.patient_id.str.slice(2).astype(int)
    tr, va = w[w.pn < 7_001_000], w[w.pn >= 7_001_000]
    F = g.FEATURES27; sc = StandardScaler().fit(tr[F])
    p = LogisticRegression(max_iter=300).fit(sc.transform(tr[F]), tr.target_sae_12h).predict_proba(sc.transform(va[F]))[:, 1]
    ev = aud[aud.event_indicator == 1]
    return dict(incidence_60h=float(aud.event_indicator.mean()), onset_le_6h_of_all=float(aud.early_onset_before_first_window.mean()),
                median_onset_h=float(ev.sae_onset_min.astype(float).median() / 60), prevalence_12h_windows=float(w.target_sae_12h.mean()),
                AUROC_delta_power_latest=float(roc_auc_score(va.target_sae_12h, va.eeg_delta_rel_power)),
                LR_latest27_AUROC=float(roc_auc_score(va.target_sae_12h, p)), LR_latest27_AP=float(average_precision_score(va.target_sae_12h, p)))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    sel = SETTINGS if part == "all" else (SETTINGS[:6] if part == "1" else SETTINGS[6:])
    rows = []
    for name, over in sel:
        t0 = time.time(); r = run(over); r["setting"] = name; rows.append(r); print(f"{name:42s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "setting") + f"  ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).round(4).to_csv(f"sensitivity_part_{part}.csv", index=False)
