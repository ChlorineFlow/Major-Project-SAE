#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
diagnostics_v3.py -- model-specific-bias / shortcut diagnostics for the SAE V3 simulation.

RULES THIS SCRIPT FOLLOWS (and which you should keep following):
  * uses ONLY the training and validation CSVs -- never the fresh test cohort;
  * reference models are NOT tuned and their scores must NOT be used to change the simulator;
  * a single pass is meant to be reported as-is (honest reporting if Logistic Regression / XGBoost still win).
Stages (each writes JSON into diag_work/; run in order, or use --stage all):
  features -> A (reference models, single features) -> B (temporal order, modality ablation) -> C (shortcuts, event studies) -> report
Windows: 72 x 5-min rows (6 h); prediction time = last row; sampled with stride 6 (every 30 min) to keep memory < 1 GB.
Predictors: 28 baseline (27 latest + MAP change over 60 min), 40 extended (+12 one-hour summaries), 55 (27 latest + MAP change + 27 six-hour means).
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

COLS = ["patient_id", "minutes_since_sepsis", "age_years", "sex_male", "comorbidity_count", "mechanical_ventilation",
        "sedation_level_sim_0_3", "vasopressor_exposure", "eeg_delta_rel_power", "eeg_theta_rel_power",
        "eeg_alpha_rel_power", "eeg_beta_rel_power", "eeg_alpha_delta_ratio", "eeg_burst_suppression_pct",
        "eeg_spectral_entropy", "eeg_mean_coherence", "ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms",
        "heart_rate_bpm", "sbp_mmhg", "dbp_mmhg", "map_mmhg", "spo2_pct", "respiratory_rate_bpm", "temperature_c",
        "lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl", "target_sae_6h", "target_sae_12h", "target_sae_24h"]
F27 = COLS[2:29]; TG = COLS[29:]
I = {c: i for i, c in enumerate(F27)}
EEG = [I[c] for c in F27[6:14]]; ECGV = [I[c] for c in F27[14:24]]; CTX = [I[c] for c in F27[0:6] + F27[24:27]]
W = "diag_work"


def pnum(s): return s.astype(str).str.slice(2).astype(np.int64).to_numpy()


def build(df, stride=6):
    pn = pnum(df.patient_id); X = df[F27].to_numpy(np.float64); t = df.minutes_since_sepsis.to_numpy()
    Y = df[TG].to_numpy(np.int8)
    st = np.r_[0, np.nonzero(pn[1:] != pn[:-1])[0] + 1]; en = np.r_[st[1:], len(df)]
    out = {k: [] for k in ("last", "dmap", "m6", "hourly", "eng", "y", "t", "pn", "L", "age")}
    HR, MP, SP, ADR, RM, SD, SB, DB, EN = (I[c] for c in ("heart_rate_bpm", "map_mmhg", "spo2_pct", "eeg_alpha_delta_ratio", "ecg_rmssd_ms", "ecg_sdnn_ms", "sbp_mmhg", "dbp_mmhg", "eeg_spectral_entropy"))
    D_, T_, A_, B_ = (I[c] for c in ("eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power"))
    for s, e in zip(st, en):
        n = e - s
        if n < 72: continue
        x = X[s:e]; off = int((pn[s] * 2654435761) % stride)
        idx = np.arange(71 + off, n, stride)
        if idx.size == 0: continue
        cs = np.vstack([np.zeros((1, 27)), np.cumsum(x, 0)]); cs2 = np.cumsum(np.vstack([np.zeros((1, 27)), x * x]), 0) if False else None
        csq = np.vstack([np.zeros((1, 27)), np.cumsum(x ** 2, 0)])
        m6 = (cs[idx + 1] - cs[idx - 71]) / 72.0
        hourly = np.stack([(cs[idx - 71 + 12 * (b + 1)] - cs[idx - 71 + 12 * b]) / 12.0 for b in range(6)], 1)
        m1 = (cs[idx + 1] - cs[idx - 11]) / 12.0
        sd1 = np.sqrt(np.maximum((csq[idx + 1] - csq[idx - 11]) / 12.0 - m1 ** 2, 0))
        spmin = sliding_window_view(x[:, SP], 12).min(1)[idx - 11]
        eng = np.c_[m1[:, HR], sd1[:, HR], m1[:, MP], sd1[:, MP], spmin, m1[:, ADR], x[idx, EN] - x[idx - 12, EN],
                    (x[idx, D_] + x[idx, T_]) / (x[idx, A_] + x[idx, B_]), m1[:, RM], m1[:, SD], x[idx, HR] / x[idx, SB], x[idx, SB] - x[idx, DB]]
        out["last"].append(x[idx]); out["dmap"].append(x[idx, MP] - x[idx - 12, MP]); out["m6"].append(m6); out["hourly"].append(hourly)
        out["eng"].append(eng); out["y"].append(Y[s:e][idx]); out["t"].append(t[s:e][idx]); out["pn"].append(np.full(idx.size, pn[s]))
        out["L"].append(np.full(idx.size, t[e - 1])); out["age"].append(x[idx, 0])
    return {k: np.concatenate(v).astype(np.float32 if k in ("last", "dmap", "m6", "hourly", "eng") else None) for k, v in out.items()}


def stage_features(a):
    os.makedirs(W, exist_ok=True)
    for sp in ("train", "validation"):
        t0 = time.time()
        df = pd.read_csv(os.path.join(a.data_dir, f"{a.prefix}_{sp}.csv"), dtype={c: np.float64 for c in COLS[1:]})
        F = build(df); del df
        np.savez_compressed(os.path.join(W, f"features_{sp}.npz"), **F)
        print(f"{sp}: {len(F['y']):,} sampled windows from {len(np.unique(F['pn'])):,} patients ({time.time() - t0:.0f}s)")


def load(sp):
    z = np.load(os.path.join(W, f"features_{sp}.npz")); return {k: z[k] for k in z.files}


def mats(F):
    M = {}
    M["28"] = np.c_[F["last"], F["dmap"]]; M["40"] = np.c_[M["28"], F["eng"]]; M["55"] = np.c_[F["last"], F["dmap"], F["m6"]]
    return M


def metrics(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return float(average_precision_score(y, p)), float(roc_auc_score(y, p))


def cboot(y, p, pn, n=100, seed=0):
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(seed); u, inv = np.unique(pn, return_inverse=True)
    groups = [np.nonzero(inv == k)[0] for k in range(len(u))]
    ap, au = [], []
    for _ in range(n):
        s = np.concatenate([groups[k] for k in rng.integers(0, len(u), len(u))])
        ap.append(average_precision_score(y[s], p[s])); au.append(roc_auc_score(y[s], p[s]))
    return [float(np.percentile(ap, 2.5)), float(np.percentile(ap, 97.5))], [float(np.percentile(au, 2.5)), float(np.percentile(au, 97.5))]


def lr(Xtr, ytr, Xva):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    return LogisticRegression(max_iter=400, C=1.0).fit(sc.transform(Xtr), ytr).predict_proba(sc.transform(Xva))[:, 1]


def xgb(Xtr, ytr, Xva, n=200, depth=5):
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=n, max_depth=depth, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                      n_jobs=1, eval_metric="logloss", random_state=0, verbosity=0)
    return m.fit(Xtr, ytr).predict_proba(Xva)[:, 1]


def dump(name, obj):
    os.makedirs(W, exist_ok=True); json.dump(obj, open(os.path.join(W, name + ".json"), "w"), indent=1)


def stage_A(a):
    tr, va = load("train"), load("validation"); Mt, Mv = mats(tr), mats(va)
    y12t, y12v = tr["y"][:, 1], va["y"][:, 1]; res = {"prevalence_val_12h": float(y12v.mean()), "n_train_windows": int(len(y12t)), "n_val_windows": int(len(y12v))}
    res["constant_probability"] = {"AP": float(y12v.mean()), "AUROC": 0.5}
    t0 = time.time()
    for name, key, fn in (("Logistic Regression 28 features", "28", lr), ("Logistic Regression 40 features", "40", lr), ("Logistic Regression 55 features", "55", lr),
                          ("XGBoost 28 features", "28", xgb), ("XGBoost 40 features", "40", xgb), ("XGBoost 55 features", "55", xgb)):
        p = fn(Mt[key], y12t, Mv[key]); ap, au = metrics(y12v, p); ci = cboot(y12v, p, va["pn"], 60) if key in ("28", "55") else (None, None)
        res[name] = {"AP": ap, "AUROC": au, "AP_CI95": ci[0], "AUROC_CI95": ci[1]}; print(f"{name}: AP {ap:.3f} AUROC {au:.3f} ({time.time() - t0:.0f}s)")
    for h, nm in ((0, "6h"), (2, "24h")):
        p = lr(Mt["55"], tr["y"][:, h], Mv["55"]); ap, au = metrics(va["y"][:, h], p)
        res[f"Logistic Regression 55 features, target {nm}"] = {"AP": ap, "AUROC": au, "prevalence": float(va["y"][:, h].mean())}
    names = F27 + ["map_change_1h"] + [f"{c}__6h_mean" for c in F27]
    sf = []
    for j, nm in enumerate(names):
        xt, xv = Mt["55"][:, j].astype(np.float64), Mv["55"][:, j].astype(np.float64)
        from sklearn.metrics import roc_auc_score
        sgn = 1.0 if roc_auc_score(y12t, xt) >= 0.5 else -1.0
        ap, au = metrics(y12v, sgn * xv); sf.append((nm, ap, au, sgn))
    sf.sort(key=lambda r: -r[1]); res["single_feature_top15"] = [{"feature": n, "AP": ap, "AUROC": au, "direction": "higher=riskier" if s > 0 else "lower=riskier"} for n, ap, au, s in sf[:15]]
    res["single_feature_best_AP"] = sf[0][1]
    dump("A", res)


def stage_B(a):
    tr, va = load("train"), load("validation"); y, yv = tr["y"][:, 1], va["y"][:, 1]; res = {}
    rng = np.random.default_rng(0); t0 = time.time()
    def run(name, Xt, Xv, fn=xgb):
        p = fn(Xt, y, Xv); ap, au = metrics(yv, p); res[name] = {"AP": ap, "AUROC": au, "n_features": int(Xt.shape[1])}; print(f"{name}: AP {ap:.3f} AUROC {au:.3f} ({time.time() - t0:.0f}s)")
    L = lambda F: F["last"]; dm = lambda F: F["dmap"][:, None]
    run("temporal: latest values only (28, no history)", np.c_[L(tr), dm(tr)], np.c_[L(va), dm(va)])
    run("temporal: 6-h means only (27, no latest values)", tr["m6"], va["m6"])
    run("temporal: latest + 6-h means (55)", np.c_[L(tr), dm(tr), tr["m6"]], np.c_[L(va), dm(va), va["m6"]])
    ht, hv = tr["hourly"].reshape(len(y), -1), va["hourly"].reshape(len(yv), -1)
    run("temporal: latest + 6 ordered hourly means per feature (190)", np.c_[L(tr), dm(tr), ht], np.c_[L(va), dm(va), hv])
    def shuf(h):
        h = h.copy(); idx = np.argsort(rng.random((h.shape[0], 6)), 1)
        return np.take_along_axis(h, idx[:, :, None], 1).reshape(len(h), -1)
    run("temporal: same 190 features but hourly order SHUFFLED within each window (control)", np.c_[L(tr), dm(tr), shuf(tr["hourly"])], np.c_[L(va), dm(va), shuf(va["hourly"])])
    for nm, cols in (("EEG only (8)", EEG), ("ECG+vitals only (10)", ECGV), ("context+labs only (9)", CTX), ("EEG + ECG/vitals (18)", EEG + ECGV),
                     ("EEG + context/labs (17)", EEG + CTX), ("ECG/vitals + context/labs (19)", ECGV + CTX), ("all three modalities (27)", list(range(27)))):
        run(f"modality: {nm}, latest + 6-h mean", np.c_[tr["last"][:, cols], tr["m6"][:, cols]], np.c_[va["last"][:, cols], va["m6"][:, cols]])
    run("nonlinearity: Logistic Regression on the same 55 features", np.c_[L(tr), dm(tr), tr["m6"]], np.c_[L(va), dm(va), va["m6"]], lr)
    dump("B", res)


def overlap(xp, xn, bins=40):
    lo, hi = np.percentile(np.r_[xp, xn], [0.5, 99.5]); h1, e = np.histogram(xp, bins, (lo, hi), density=True); h2, _ = np.histogram(xn, bins, (lo, hi), density=True)
    return float(np.minimum(h1, h2).sum() * (e[1] - e[0]))


def stage_C(a):
    tr, va = load("train"), load("validation"); y, yv = tr["y"][:, 1], va["y"][:, 1]; res = {}
    from sklearn.metrics import roc_auc_score
    p = xgb(tr["t"][:, None].astype(float), y, va["t"][:, None].astype(float)); res["time only (minutes since sepsis), XGBoost"] = dict(zip(("AP", "AUROC"), metrics(yv, p)))
    p = xgb(tr["last"][:, :3], y, va["last"][:, :3]); res["age, sex, comorbidity only, XGBoost"] = dict(zip(("AP", "AUROC"), metrics(yv, p)))
    p = xgb(tr["last"][:, 3:6], y, va["last"][:, 3:6]); res["ventilation, sedation, vasopressor flags only, XGBoost"] = dict(zip(("AP", "AUROC"), metrics(yv, p)))
    leak = (va["L"] - va["t"]).astype(float)
    res["LEAK DEMONSTRATION: (final recorded minute - current minute), not available prospectively"] = {"AUROC": float(roc_auc_score(yv, -leak)), "AP": metrics(yv, -leak)[0]}
    res["final recorded minute alone, not available prospectively"] = {"AUROC": float(roc_auc_score(yv, -va["L"].astype(float)))}
    pos, neg = va["last"][yv == 1], va["last"][yv == 0]
    rows = []
    for j in range(27):
        xp, xn = pos[:, j].astype(float), neg[:, j].astype(float); sd = np.sqrt((xp.var() + xn.var()) / 2) + 1e-12
        rows.append(dict(feature=F27[j], cohens_d=float((xp.mean() - xn.mean()) / sd), distribution_overlap=overlap(xp, xn), AUROC=float(roc_auc_score(yv, va["last"][:, j]))))
    res["positive_vs_negative_window_overlap_latest_values_validation"] = sorted(rows, key=lambda r: -abs(r["AUROC"] - 0.5))[:12]
    prev = pd.Series(yv).groupby(pd.cut(va["t"], [359, 720, 1080, 1440, 1800, 2160])).mean()
    res["12h-target prevalence by time since sepsis (validation windows)"] = {str(k): float(v) for k, v in prev.items()}
    if a.v2_train:
        v2 = pd.read_csv(a.v2_train, usecols=F27, nrows=300000); v3 = pd.read_csv(os.path.join(a.data_dir, f"{a.prefix}_train.csv"), usecols=F27, nrows=300000)
        X = np.vstack([v2.to_numpy(), v3.to_numpy()]); z = np.r_[np.zeros(len(v2)), np.ones(len(v3))]; idx = np.random.default_rng(0).permutation(len(z)); h = len(z) // 2
        pr = xgb(X[idx[:h]], z[idx[:h]], X[idx[h:]]); res["dataset-version identifiability (V2 vs V3 rows from 27 features), AUROC"] = float(roc_auc_score(z[idx[h:]], pr))
    else:
        res["dataset-version identifiability"] = "NOT EXECUTED: no V2 file supplied (use --v2-train PATH)"
    # event studies on raw rows (train + validation, subsample of patients)
    ev = {}
    dfs = [pd.read_csv(os.path.join(a.data_dir, f"{a.prefix}_{s}.csv"), usecols=["patient_id", "map_mmhg", "spo2_pct", "eeg_delta_rel_power", "eeg_spectral_entropy", "ecg_rmssd_ms", "lactate_mmol_l"]) for s in ("train", "validation")]
    d = pd.concat(dfs, ignore_index=True); pn = pnum(d.patient_id); st = np.r_[0, np.nonzero(pn[1:] != pn[:-1])[0] + 1]; en = np.r_[st[1:], len(d)]
    rng = np.random.default_rng(3); pick = rng.choice(len(st), 4000, replace=False)
    def studies(col, thr_lo, thr_hi, sustained=6, label=""):
        epi, ctl = [], []
        for k in pick:
            s, e = st[k], en[k]; n = e - s
            if n < 100: continue
            v = d[col].to_numpy()[s:e]; dl = d["eeg_delta_rel_power"].to_numpy()[s:e]; en_ = d["eeg_spectral_entropy"].to_numpy()[s:e]
            low = v < thr_lo; ok = ~np.convolve(low.astype(int), np.ones(12, int), "valid").astype(bool)   # 12 rows with no low value
            cand = [i for i in range(12, n - 60) if ok[i - 12] and low[i:i + sustained].all()]
            if cand:
                i = cand[0]; epi.append((dl[i + 24:i + 48].mean() - dl[i - 12:i].mean(), en_[i + 24:i + 48].mean() - en_[i - 12:i].mean(), dl[i - 12:i].mean()))
            hi = v >= thr_hi; good = [i for i in range(12, n - 60, 6) if hi[i - 12:i + 60].all()]
            if good:
                j = good[int(rng.integers(len(good)))]; ctl.append((dl[j + 24:j + 48].mean() - dl[j - 12:j].mean(), en_[j + 24:j + 48].mean() - en_[j - 12:j].mean(), dl[j - 12:j].mean()))
        e, c = np.array(epi), np.array(ctl)
        return {"n_episodes": len(e), "n_controls": len(c), "delta_power_change_2to4h_after_minus_1h_before_episode": float(e[:, 0].mean()), "control": float(c[:, 0].mean()),
                "difference_in_differences": float(e[:, 0].mean() - c[:, 0].mean()), "SE": float(np.sqrt(e[:, 0].var() / len(e) + c[:, 0].var() / len(c))),
                "entropy_change_DiD": float(e[:, 1].mean() - c[:, 1].mean())}
    ev["sustained hypotension (MAP<60 for >=30 min, preceded by 1 h >=62) vs matched non-hypotensive control times"] = studies("map_mmhg", 60, 65)
    ev["sustained hypoxaemia (SpO2<90 for >=30 min, preceded by 1 h >=93) vs control"] = studies("spo2_pct", 90, 93)
    res["delayed cross-modal event studies (descriptive; delta power 2-4 h after vs 1 h before)"] = ev
    dump("C", res)


def stage_version(a):
    """Needs --v2-dir. Dataset-version identifiability and cross-version transfer (TRAIN/VALIDATION only; V3 test untouched)."""
    from sklearn.metrics import roc_auc_score
    v2d = a.v2_dir; res = {}
    def rd(path): return pd.read_csv(path, usecols=COLS, dtype={c: np.float64 for c in COLS[1:]})[COLS]
    v2t, v2v = rd(os.path.join(v2d, "synthetic_sae_train.csv")), rd(os.path.join(v2d, "synthetic_sae_validation.csv"))
    v3t, v3v = rd(os.path.join(a.data_dir, f"{a.prefix}_train.csv")), rd(os.path.join(a.data_dir, f"{a.prefix}_validation.csv"))
    # 1) row-level identifiability, patient-disjoint evaluation
    rng = np.random.default_rng(0)
    def rows(df, n):
        ids = df.patient_id.unique(); half = set(rng.permutation(ids)[: len(ids) // 2])
        m = df.patient_id.isin(half); return df[m].sample(min(n, int(m.sum())), random_state=1)[F27], df[~m].sample(min(n, int((~m).sum())), random_state=2)[F27]
    a2, b2 = rows(v2t, 60000); a3, b3 = rows(v3t, 60000)
    Xa = np.vstack([a2, a3]); ya = np.r_[np.zeros(len(a2)), np.ones(len(a3))]; Xb = np.vstack([b2, b3]); yb = np.r_[np.zeros(len(b2)), np.ones(len(b3))]
    pr = xgb(Xa, ya, Xb); res["version_identifiability_AUROC_rows_27_features_patient_disjoint"] = float(roc_auc_score(yb, pr))
    sm = []
    for c in F27:
        d = (v3t[c].mean() - v2t[c].mean()) / (np.sqrt((v3t[c].var() + v2t[c].var()) / 2) + 1e-12)
        sm.append((c, float(d), float(roc_auc_score(np.r_[np.zeros(len(a2)), np.ones(len(a3))], np.r_[a2[c], a3[c]]))))
    res["largest_standardised_mean_differences_V3_minus_V2"] = [dict(feature=c, smd=d, single_feature_AUROC=u) for c, d, u in sorted(sm, key=lambda r: -abs(r[1]))[:10]]
    # 2) transfer of reference models between versions (12 h target, 28 predictors incl. MAP change recomputed from visible rows)
    W2t, W2v, W3t, W3v = (build(d) for d in (v2t, v2v, v3t, v3v))
    M = lambda F: np.c_[F["last"], F["dmap"]]; y = lambda F: F["y"][:, 1]
    res["prevalence_12h_windows"] = {"V2_train": float(y(W2t).mean()), "V2_val": float(y(W2v).mean()), "V3_train": float(y(W3t).mean()), "V3_val": float(y(W3v).mean())}
    comb_X = np.vstack([M(W2t), M(W3t)]); comb_y = np.r_[y(W2t), y(W3t)]
    tr = {"V2 train": (M(W2t), y(W2t)), "V3 train": (M(W3t), y(W3t)), "V2+V3 train": (comb_X, comb_y)}
    ev = {"V2 validation": (M(W2v), y(W2v)), "V3 validation": (M(W3v), y(W3v))}
    rows_ = []
    for tn, (Xt, yt) in tr.items():
        for mn, fn in (("LogReg28", lr), ("XGBoost28", xgb)):
            P = {en: fn(Xt, yt, Xv) for en, (Xv, yv) in ev.items()}
            for en, (Xv, yv) in ev.items():
                ap, au = metrics(yv, P[en]); rows_.append(dict(train_on=tn, model=mn, evaluate_on=en, AP=ap, AUROC=au, prevalence=float(yv.mean())))
            print(tn, mn, "done", flush=True)
    res["transfer"] = rows_
    dump("V", res)


def stage_report(a):
    A, B, C = (json.load(open(os.path.join(W, f"{k}.json"))) for k in "ABC"); L = []
    ap = lambda r: f"AP {r['AP']:.3f}" + (f" [{r['AP_CI95'][0]:.3f}-{r['AP_CI95'][1]:.3f}]" if r.get("AP_CI95") else "") + f", AUROC {r['AUROC']:.3f}" + (f" [{r['AUROC_CI95'][0]:.3f}-{r['AUROC_CI95'][1]:.3f}]" if r.get("AUROC_CI95") else "")
    L += ["SAE V3 MODEL-SPECIFIC-BIAS DIAGNOSTICS (SIMULATED DATA; TRAIN fit -> VALIDATION evaluation; fresh TEST NOT USED)", "=" * 100,
          f"Windows: {A['n_train_windows']:,} train / {A['n_val_windows']:,} validation (every 30 min, 6-h history); primary target = target_sae_12h; validation prevalence {A['prevalence_val_12h']:.3f}.",
          "Reference models are untuned defaults and are reported ONCE. They must not be used to adjust the simulator.", "",
          "A. REFERENCE MODELS (target_sae_12h)"]
    for k, v in A.items():
        if isinstance(v, dict) and "AP" in v and k != "constant_probability": L.append(f"  {k:55s} {ap(v)}" + (f"  (prevalence {v['prevalence']:.3f})" if "prevalence" in v else ""))
    L += [f"  {'Constant probability':55s} AP {A['constant_probability']['AP']:.3f}, AUROC 0.500", "", "  Best single features (latest value or 6-h mean, direction fixed on training data):"]
    L += [f"    {r['feature']:42s} AP {r['AP']:.3f} AUROC {r['AUROC']:.3f} ({r['direction']})" for r in A["single_feature_top15"][:10]]
    L += ["", "B. TEMPORAL ORDER, MODALITIES, NONLINEARITY (XGBoost unless stated)"] + [f"  {k:90s} AP {v['AP']:.3f} AUROC {v['AUROC']:.3f}" for k, v in B.items()]
    L += ["", "C. SHORTCUTS / CONFOUNDING"]
    for k, v in C.items():
        if k.startswith(("time only", "age,", "ventilation")): L.append(f"  {k:70s} AP {v['AP']:.3f} AUROC {v['AUROC']:.3f}")
        elif k.startswith(("LEAK", "final")): L.append(f"  {k}: " + ", ".join(f"{a_} {b:.3f}" for a_, b in v.items()))
    L.append(f"  12h prevalence by time since sepsis: {C['12h-target prevalence by time since sepsis (validation windows)']}")
    L.append(f"  {C['dataset-version identifiability'] if isinstance(C['dataset-version identifiability'], str) else C.get('dataset-version identifiability (V2 vs V3 rows from 27 features), AUROC')}")
    L += ["", "  Positive-vs-negative overlap (validation windows, latest values; overlap 1 = identical distributions):"]
    L += [f"    {r['feature']:28s} AUROC {r['AUROC']:.3f}  Cohen d {r['cohens_d']:+.2f}  overlap {r['distribution_overlap']:.2f}" for r in C["positive_vs_negative_window_overlap_latest_values_validation"]]
    L += ["", "  Delayed cross-modal event studies (descriptive):"]
    for k, v in C["delayed cross-modal event studies (descriptive; delta power 2-4 h after vs 1 h before)"].items(): L.append(f"    {k}: {json.dumps({a_: (round(b, 4) if isinstance(b, float) else b) for a_, b in v.items()})}")
    if os.path.exists(os.path.join(W, "V.json")):
        V = json.load(open(os.path.join(W, "V.json")))
        L += ["", "D. V2 vs V3 (V2 = your uploaded SAE_synthetic_v2.zip; validation cohorts only, V3 test untouched)",
              f"  Dataset-version identifiability: AUROC {V['version_identifiability_AUROC_rows_27_features_patient_disjoint']:.3f} (0.5 = indistinguishable; XGBoost on the 27 row-level features, patient-disjoint)",
              "  Largest standardised mean differences (V3 minus V2):"]
        L += [f"    {r['feature']:28s} SMD {r['smd']:+.2f}  single-feature AUROC {r['single_feature_AUROC']:.3f}" for r in V["largest_standardised_mean_differences_V3_minus_V2"][:8]]
        L += ["  12 h-target window prevalence: " + ", ".join(f"{k} {v:.3f}" for k, v in V["prevalence_12h_windows"].items()), "  Cross-version transfer (28 predictors, untuned defaults):"]
        L += [f"    train {r['train_on']:12s} {r['model']:10s} -> {r['evaluate_on']:14s} AP {r['AP']:.3f} AUROC {r['AUROC']:.3f} (prevalence {r['prevalence']:.3f})" for r in V["transfer"]]
    open("diagnostics_report.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--stage", default="all", choices=["features", "A", "B", "C", "version", "report", "all"])
    ap_.add_argument("--data-dir", default="."); ap_.add_argument("--prefix", default="synthetic_sae_v3"); ap_.add_argument("--v2-train", default=None); ap_.add_argument("--v2-dir", default=None)
    a = ap_.parse_args()
    for nm, fn in (("features", stage_features), ("A", stage_A), ("B", stage_B), ("C", stage_C), ("version", stage_version if a.v2_dir else (lambda _a: None)), ("report", stage_report)):
        if a.stage in (nm, "all"): fn(a)
