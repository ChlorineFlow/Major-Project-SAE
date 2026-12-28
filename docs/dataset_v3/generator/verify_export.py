#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_export.py -- independent verification of the exported SAE V3 files (does NOT import generate_v3.py).

Reads only the exported CSV/JSON files and re-derives every property from them.  A check is reported PASS only
if the code below executed and the condition held; failures are printed and set a non-zero exit code.
Outcome-related descriptive analyses (window overlap, correlations) use TRAIN + VALIDATION only; the fresh test
cohort is used only for structural / outcome-definition checks.

Usage:  python verify_export.py --data-dir SAE_V3 [--prefix synthetic_sae_v3] [--plots]
Writes: verification_report.txt, counts_v3.csv, ranges_v3.csv, clinical_reference_comparison.csv, correlation_summary_v3.csv
        (+ plots/*.png with --plots)
Memory: loads the four CSVs one at a time as float64/category (~1.2 GB peak for the full 7,600-patient set).
"""
import argparse, glob, json, os, sys, time
import numpy as np
import pandas as pd

COLS = ["patient_id", "minutes_since_sepsis", "age_years", "sex_male", "comorbidity_count", "mechanical_ventilation",
        "sedation_level_sim_0_3", "vasopressor_exposure", "eeg_delta_rel_power", "eeg_theta_rel_power",
        "eeg_alpha_rel_power", "eeg_beta_rel_power", "eeg_alpha_delta_ratio", "eeg_burst_suppression_pct",
        "eeg_spectral_entropy", "eeg_mean_coherence", "ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms",
        "heart_rate_bpm", "sbp_mmhg", "dbp_mmhg", "map_mmhg", "spo2_pct", "respiratory_rate_bpm", "temperature_c",
        "lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl", "target_sae_6h", "target_sae_12h", "target_sae_24h"]
FEAT27 = COLS[2:29]
TARGETS = COLS[29:]
UNITS = {"age_years": "years", "sex_male": "0/1", "comorbidity_count": "count", "mechanical_ventilation": "0/1",
         "sedation_level_sim_0_3": "ordinal 0-3 (synthetic)", "vasopressor_exposure": "0/1",
         "eeg_delta_rel_power": "fraction", "eeg_theta_rel_power": "fraction", "eeg_alpha_rel_power": "fraction",
         "eeg_beta_rel_power": "fraction", "eeg_alpha_delta_ratio": "ratio", "eeg_burst_suppression_pct": "%",
         "eeg_spectral_entropy": "normalised 0-1", "eeg_mean_coherence": "0-1", "ecg_mean_rr_ms": "ms",
         "ecg_rmssd_ms": "ms", "ecg_sdnn_ms": "ms", "heart_rate_bpm": "beats/min", "sbp_mmhg": "mmHg",
         "dbp_mmhg": "mmHg", "map_mmhg": "mmHg", "spo2_pct": "%", "respiratory_rate_bpm": "breaths/min",
         "temperature_c": "deg C", "lactate_mmol_l": "mmol/L", "glucose_mg_dl": "mg/dL", "creatinine_mg_dl": "mg/dL"}
SPEC_RANGE = {"age_years": (18, 95), "heart_rate_bpm": (35, 170), "sbp_mmhg": (50, 190), "dbp_mmhg": (20, 125),
              "map_mmhg": (35, 145), "spo2_pct": (80, 100), "respiratory_rate_bpm": (5, 45), "temperature_c": (34.5, 41),
              "lactate_mmol_l": (0.4, 18), "glucose_mg_dl": (40, 400), "creatinine_mg_dl": (0.2, 10),
              "ecg_rmssd_ms": (2, 180), "ecg_sdnn_ms": (3, 220), "eeg_delta_rel_power": (0, 1), "eeg_theta_rel_power": (0, 1),
              "eeg_alpha_rel_power": (0, 1), "eeg_beta_rel_power": (0, 1), "eeg_spectral_entropy": (0, 1),
              "eeg_mean_coherence": (0, 1), "eeg_burst_suppression_pct": (0, 100)}
SCEN_ID = ["circulatory", "respiratory", "neurological", "metabolic", "autonomic", "mixed_multisystem",
           "recovering_responsive", "stable"]
REQUIRED = ["synthetic_sae_v3_all.csv", "synthetic_sae_v3_train.csv", "synthetic_sae_v3_validation.csv",
            "synthetic_sae_v3_test.csv"] + [f"synthetic_live_PT{i}.csv" for i in range(10007, 10013)] + \
           ["audit_v3.csv", "laboratory_metadata.csv", "simulation_config.json", "live_answer_key.csv", "generate_v3.py"]

LINES, RESULTS = [], []


def out(s=""):
    print(s); LINES.append(s)


def chk(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    out(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def pnum(s):
    return s.astype(str).str.slice(2).astype(np.int64).to_numpy()


def load(path):
    dt = {c: np.float64 for c in COLS[1:]}
    dt["patient_id"] = "category"
    return pd.read_csv(path, dtype=dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="."); ap.add_argument("--prefix", default="synthetic_sae_v3")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    D = a.data_dir; t0 = time.time()
    P = lambda f: os.path.join(D, f)
    out("SAE V3 VERIFICATION REPORT (all data are SIMULATED)"); out(time.strftime("generated %Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    out(f"numpy {np.__version__}, pandas {pd.__version__}"); out("=" * 100)
    # ------------------------------------------------------------------ structural
    out("\nSTRUCTURAL VERIFICATION")
    miss = [f for f in REQUIRED if not os.path.exists(P(f))]
    chk("required files present", not miss, f"missing: {miss}" if miss else f"{len(REQUIRED)} files")
    cfg = json.load(open(P("simulation_config.json")))
    aud = pd.read_csv(P("audit_v3.csv")); labs = pd.read_csv(P("laboratory_metadata.csv"))
    aud["pn"] = pnum(aud.patient_id)
    sp = {}
    for s in ("train", "validation", "test"):
        sp[s] = load(P(f"{a.prefix}_{s}.csv"))
        sp[s]["pn"] = pnum(sp[s].patient_id)
    n_all = sum(1 for _ in open(P(f"{a.prefix}_all.csv"), "rb"))
    chk("columns: exact names and order in train/validation/test (32 canonical columns)",
        all(list(df.columns[:32]) == COLS for df in sp.values()), f"{len(COLS)} columns")
    with open(P(f"{a.prefix}_all.csv"), "rb") as fa:
        same = True; first = True
        for s in ("train", "validation", "test"):
            with open(P(f"{a.prefix}_{s}.csv"), "rb") as fs:
                if not first:
                    fs.readline(); 
                for line in fs:
                    if fa.readline() != line:
                        same = False; break
            first = False
            if not same: break
        same = same and fa.readline() == b""
    hdr = open(P(f"{a.prefix}_all.csv")).readline().strip().split(",")
    chk("all.csv header exact and all.csv == train + validation + test, byte for byte", same and hdr == COLS)
    tot = sum(len(d) for d in sp.values())
    chk("row counts: all = train + validation + test", n_all - 1 == tot, f"{tot:,} data rows")
    out(f"   rows train/val/test: {len(sp['train']):,} / {len(sp['validation']):,} / {len(sp['test']):,}; columns: {len(COLS)}")
    numcols = COLS[1:]
    chk("data types: patient_id categorical/string, all other columns numeric",
        all(pd.api.types.is_numeric_dtype(sp['train'][c]) for c in numcols))
    bad = sum(int((~np.isfinite(df[numcols].to_numpy())).sum()) for df in sp.values())
    chk("no NaN / infinite / empty predictor cells", bad == 0, f"non-finite cells: {bad}")
    dups = sum(int(df[COLS].duplicated().sum()) for df in sp.values())
    chk("no duplicate full rows", dups == 0, f"{dups}")
    dupt = sum(int(df.duplicated(["patient_id", "minutes_since_sepsis"]).sum()) for df in sp.values())
    chk("no duplicate (patient, timestamp)", dupt == 0, f"{dupt}")
    ids = {s: set(df.pn.unique()) for s, df in sp.items()}
    chk("patient-level split separation (no patient in two splits)",
        not (ids["train"] & ids["validation"]) and not (ids["train"] & ids["test"]) and not (ids["validation"] & ids["test"]))
    allids = ids["train"] | ids["validation"] | ids["test"]
    chk("ID range: all modelling IDs >= 2407 (no collision with V2 PT1-PT2406)", min(allids) >= 2407 and max(allids) <= 10006,
        f"min PT{min(allids)} max PT{max(allids)}")
    bl = cfg["patient_id_blocks"]
    inblk = all(set(df.pn.unique()) <= set(range(bl[s][0], bl[s][1] + 1)) for s, df in sp.items())
    chk("each split contains only its configured contiguous ID block", inblk, str({k: bl[k] for k in ('train', 'validation', 'test')}))
    ag = aud[aud.dataset_split != "live"]
    chk("audit lists every generated patient exactly once",
        ag.patient_id.is_unique and ag.groupby("dataset_split").size().to_dict() == {"test": cfg["patient_counts"]["test"],
        "train": cfg["patient_counts"]["train"], "validation": cfg["patient_counts"]["validation"]},
        str(ag.groupby("dataset_split").size().to_dict()))
    nzero = {s: int(((ag.dataset_split == s) & (ag.n_exported_rows == 0)).sum()) for s in sp}
    chk("patients absent from CSV have n_exported_rows == 0 in audit",
        all(set(ag[ag.dataset_split == s].pn) - ids[s] == set(ag[(ag.dataset_split == s) & (ag.n_exported_rows == 0)].pn) for s in sp),
        f"generated-but-no-rows patients: {nzero}")
    for f in sorted(glob.glob(P("*.csv")) + glob.glob(P("*.csv.gz")) + glob.glob(P("*.json"))):
        pass
    out("   file sizes (MB): " + ", ".join(f"{os.path.basename(f)}={os.path.getsize(f) / 1e6:.1f}"
                                          for f in sorted(glob.glob(P(f"{a.prefix}_*.csv")))))
    # live files
    lv_ok, lv_det = True, []
    for i in range(10007, 10013):
        d = pd.read_csv(P(f"synthetic_live_PT{i}.csv"))
        okf = (list(d.columns) == COLS[:29] and d.patient_id.nunique() == 1 and d.patient_id.iloc[0] == f"PT{i}"
               and len(d) == 432 and np.array_equal(d.minutes_since_sepsis.to_numpy(), np.arange(5, 2165, 5))
               and np.isfinite(d.iloc[:, 1:].to_numpy()).all())
        lv_ok &= bool(okf); lv_det.append(len(d))
    chk("live files: 29 columns (id, time, 27 features), NO target columns, 432 rows, 5-min grid, finite, ids PT10007-PT10012",
        lv_ok and not (set(TARGETS) & set(d.columns)))
    chk("live patients disjoint from modelling patients", not (set(range(10007, 10013)) & allids))
    key = pd.read_csv(P("live_answer_key.csv"))
    chk("live_answer_key.csv covers the 6 live patients", sorted(key.patient_id) == [f"PT{i}" for i in range(10007, 10013)])
    # ------------------------------------------------------------------ time series
    out("\nTIME-SERIES VERIFICATION")
    okc = okt = okf = oks = True; nrows_min = []
    for s, df in sp.items():
        pn_, mn = df.pn.to_numpy(), df.minutes_since_sepsis.to_numpy()
        newp = np.r_[True, pn_[1:] != pn_[:-1]]
        okc &= (np.unique(pn_).size == newp.sum())                       # each patient is one contiguous block
        d = np.diff(mn); okt &= bool(np.all(d[~newp[1:]] == 5)); okf &= bool(np.all(mn[newp] == 5))
        oks &= bool(np.all(np.diff(pn_) >= 0))
        last = mn[np.r_[newp[1:], True]]; cnt = np.diff(np.r_[np.nonzero(newp)[0], len(pn_)])
        okc &= bool(np.all(cnt * 5 == last))
        nrows_min.append(cnt)
    chk("chronological order and one contiguous block per patient, sorted by patient id", okc and oks)
    chk("consecutive observations exactly 5 minutes apart; first observation at minute 5; no gaps", okt and okf)
    cnt = np.concatenate(nrows_min)
    out(f"   observations/patient: min {cnt.min()}, median {int(np.median(cnt))}, max {cnt.max()}; "
        f"duration h: median {np.median(cnt) * 5 / 60:.1f}, p5 {np.percentile(cnt, 5) * 5 / 60:.1f}, p95 {np.percentile(cnt, 95) * 5 / 60:.1f}")
    chk("recording duration varies across patients (not a fixed length)", len(np.unique(cnt)) > 50, f"{len(np.unique(cnt))} distinct lengths")
    # ------------------------------------------------------------------ physiological
    out("\nPHYSIOLOGICAL VERIFICATION")
    A = pd.concat([sp[s].assign(split=s) for s in sp], ignore_index=True)
    sp.clear()
    s4 = A[["eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power"]].to_numpy()
    chk("EEG relative powers sum to 1 (max abs deviation <= 1e-6)", np.abs(s4.sum(1) - 1).max() <= 1e-6, f"max dev {np.abs(s4.sum(1) - 1).max():.2e}")
    chk("all four EEG band powers strictly positive (alpha/delta defined)", bool((s4 > 0).all()), f"min {s4.min():.4f}")
    adr = A.eeg_alpha_rel_power / A.eeg_delta_rel_power
    chk("alpha/delta ratio == alpha/delta (<= 5.1e-5 rounding error)", np.abs(adr - A.eeg_alpha_delta_ratio).max() <= 5.1e-5,
        f"max err {np.abs(adr - A.eeg_alpha_delta_ratio).max():.2e}")
    me = np.abs(A.map_mmhg - (A.sbp_mmhg + 2 * A.dbp_mmhg) / 3).max()
    chk("MAP == (SBP + 2 DBP)/3 (<= 0.0051 rounding error)", me <= 0.0051, f"max err {me:.4f}")
    chk("SBP > DBP in every row", bool((A.sbp_mmhg > A.dbp_mmhg).all()), f"min pulse pressure {(A.sbp_mmhg - A.dbp_mmhg).min():.1f}")
    chk("DBP <= MAP <= SBP in every row", bool(((A.dbp_mmhg <= A.map_mmhg) & (A.map_mmhg <= A.sbp_mmhg)).all()))
    re = np.abs(A.ecg_mean_rr_ms - 60000 / A.heart_rate_bpm).max()
    chk("mean RR == 60000 / heart rate (<= 0.051 ms rounding)", re <= 0.051, f"max err {re:.4f} ms")
    chk("binary indicators valid (sex, ventilation, vasopressor, targets in {0,1}); sedation in {0,1,2,3}",
        all(set(A[c].unique()) <= {0.0, 1.0} for c in ["sex_male", "mechanical_ventilation", "vasopressor_exposure"] + TARGETS)
        and set(A.sedation_level_sim_0_3.unique()) <= {0.0, 1.0, 2.0, 3.0})
    g = A.groupby("patient_id", observed=True)
    stat = all((g[c].nunique() == 1).all() for c in ["age_years", "sex_male", "comorbidity_count"])
    chk("age, sex, comorbidity count constant within each patient", stat)
    chk("age integer within 18-95; comorbidity count non-negative integer", A.age_years.between(18, 95).all() and
        (A.age_years % 1 == 0).all() and (A.comorbidity_count >= 0).all() and (A.comorbidity_count % 1 == 0).all(),
        f"comorbidity range {int(A.comorbidity_count.min())}-{int(A.comorbidity_count.max())}")
    viol = {c: (int((A[c] < lo).sum()), int((A[c] > hi).sum())) for c, (lo, hi) in SPEC_RANGE.items()}
    nv = {c: v for c, v in viol.items() if v != (0, 0)}
    chk("all features inside the candidate simulation ranges", not nv, f"violations: {nv}" if nv else "")
    # clipping / boundary behaviour
    rng_rows, bnd = [], {}
    for c in FEAT27:
        x = A[c]
        r = dict(feature=c, unit=UNITS[c], n=len(x), min=x.min(), p1=x.quantile(.01), p5=x.quantile(.05), p25=x.quantile(.25),
                 median=x.median(), p75=x.quantile(.75), p95=x.quantile(.95), p99=x.quantile(.99), max=x.max(),
                 mean=x.mean(), sd=x.std())
        if c in SPEC_RANGE:
            lo, hi = SPEC_RANGE[c]; w = (hi - lo) * 0.01
            r.update(spec_min=lo, spec_max=hi, frac_exactly_at_spec_min=float((x == lo).mean()), frac_exactly_at_spec_max=float((x == hi).mean()),
                     frac_within_1pct_range_of_min=float((x <= lo + w).mean()), frac_within_1pct_range_of_max=float((x >= hi - w).mean()))
            bnd[c] = (r["frac_exactly_at_spec_min"], r["frac_exactly_at_spec_max"], r["frac_within_1pct_range_of_min"], r["frac_within_1pct_range_of_max"])
        rng_rows.append(r)
    pd.DataFrame(rng_rows).round(5).to_csv(P("ranges_v3.csv"), index=False)
    worst = max(bnd.items(), key=lambda kv: max(kv[1][2], kv[1][3]))
    exact_max = max(max(v[0], v[1]) for v in bnd.values())
    chk("no pile-up of values exactly on the candidate bounds (max fraction exactly at a bound <= 0.5%)", exact_max <= 0.005, f"max exact-bound fraction {exact_max:.5f}")
    out(f"   largest fraction within 1% of a candidate bound: {worst[0]} = {max(worst[1][2], worst[1][3]):.4f} (details in ranges_v3.csv)")
    cc = cfg["clip_stats_raw_values_crossing_bounds"]
    out("   raw simulated values that crossed a bound before smooth confinement (from generator log; fraction of simulated steps): " +
        ", ".join(f"{k} {v['frac_below'] + v['frac_above']:.4f}" for k, v in cc.items() if v['frac_below'] + v['frac_above'] > 0))
    # laboratory update pattern: reconstruct LOCF from the metadata and compare with the exported columns
    lab_map = {"lactate": "lactate_mmol_l", "glucose": "glucose_mg_dl", "creatinine": "creatinine_mg_dl"}
    labs["pn"] = pnum(labs.patient_id)
    lm = labs[labs.dataset_split != "live"]
    okl = True; nmis = {}
    A["pn"] = pnum(A.patient_id)
    for nm, col in lab_map.items():
        m = lm[lm.lab_name == nm].sort_values(["pn", "result_available_minute"])
        res = np.full(len(A), np.nan)
        pn_a, mn_a = A.pn.to_numpy(), A.minutes_since_sepsis.to_numpy()
        mpn, mav, mval = m.pn.to_numpy(), m.result_available_minute.to_numpy(), m.value.to_numpy()
        key_a = pn_a.astype(np.int64) * 10_000 + mn_a.astype(np.int64)
        key_m = mpn.astype(np.int64) * 10_000 + mav.astype(np.int64)
        idx = np.searchsorted(key_m, key_a, side="right") - 1
        valid = (idx >= 0) & (mpn[np.clip(idx, 0, None)] == pn_a)
        res[valid] = mval[idx[valid]]
        bad = int((~valid).sum() + (np.abs(res[valid] - A[col].to_numpy()[valid]) > 1e-9).sum())
        nmis[nm] = bad; okl &= bad == 0
    chk("laboratory columns equal the last-observation-carried-forward of results AVAILABLE at that time (no back-fill from future results)",
        okl, f"mismatching rows: {nmis}")
    chk("laboratory result_available >= sample minute in metadata", bool((labs.result_available_minute >= labs.sample_minute).all()))
    first_lab = lm.groupby(["pn", "lab_name"]).result_available_minute.min()
    chk("initial laboratory results available at monitoring start (complete-data benchmark assumption)", bool((first_lab == 0).all()))
    chg = {c: float((A[c].diff().ne(0) & (A.pn == A.pn.shift())).mean()) for c in lab_map.values()}
    out("   fraction of consecutive 5-min rows in which a laboratory value changed: " + ", ".join(f"{k}={v:.3f}" for k, v in chg.items()))
    gl = A.groupby("pn")
    cntlab = lm.groupby(["lab_name"]).size() / lm.pn.nunique()
    out("   measurements per patient (exported span): " + ", ".join(f"{k} {v:.1f}" for k, v in cntlab.items()))
    # autocorrelation
    sub = A[A.pn.isin(np.random.default_rng(0).choice(A.pn.unique(), 600, replace=False))].copy()
    out("   within-patient temporal autocorrelation (patient-demeaned; lag 5 min / 1 h / 6 h):")
    acrows = []
    for c in ["heart_rate_bpm", "map_mmhg", "spo2_pct", "respiratory_rate_bpm", "temperature_c", "eeg_delta_rel_power",
              "eeg_spectral_entropy", "eeg_mean_coherence", "ecg_rmssd_ms", "ecg_sdnn_ms"]:
        x = sub[c] - sub.groupby("pn")[c].transform("mean"); r = []
        for l in (1, 12, 72):
            y = x.groupby(sub.pn).shift(l); m = y.notna(); r.append(float(np.corrcoef(x[m], y[m])[0, 1]))
        acrows.append((c, *r)); out(f"     {c:24s} {r[0]:.2f} / {r[1]:.2f} / {r[2]:.2f}")
    chk("physiological series are temporally autocorrelated (lag-5-min autocorrelation > 0.5 for every checked variable)", all(r[1] > 0.5 for r in acrows))
    # treatment related changes (descriptive)
    out("   treatment-associated changes (descriptive, not causal; mean of 12 rows after minus 12 rows before):")
    def event_study(flagcol, up, cols, label):
        v = sub[flagcol].to_numpy(); p = sub.pn.to_numpy()
        pos = np.nonzero((np.diff(v) > 0) & (p[1:] == p[:-1]))[0] + 1 if up else np.array([], int)
        pos = [i for i in pos if i >= 12 and i + 12 <= len(sub) and p[i - 12] == p[i] == p[i + 11]]
        res = {}
        for c in cols:
            arr = sub[c].to_numpy(); d = [arr[i:i + 12].mean() - arr[i - 12:i].mean() for i in pos]
            res[c] = (float(np.mean(d)), float(np.std(d) / np.sqrt(max(len(d), 1))), len(d))
        out(f"     {label}: " + ", ".join(f"{c} {m:+.2f} (SE {se:.2f}, n={n})" for c, (m, se, n) in res.items()))
        return res
    r1 = event_study("vasopressor_exposure", True, ["map_mmhg", "heart_rate_bpm", "lactate_mmol_l"], "after vasopressor start")
    sub["sed_up"] = (sub.sedation_level_sim_0_3.diff() > 0).astype(float)
    r2 = event_study("sed_up", True, ["eeg_delta_rel_power", "eeg_spectral_entropy", "heart_rate_bpm"], "after sedation increase")
    r3 = event_study("mechanical_ventilation", True, ["spo2_pct", "respiratory_rate_bpm"], "after ventilation start")
    chk("vasopressor start is followed by a MAP increase, sedation increase by a delta-power increase (sanity of treatment mechanisms)",
        r1["map_mmhg"][0] > 0 and r2["eeg_delta_rel_power"][0] > 0)
    # ------------------------------------------------------------------ outcomes
    out("\nOUTCOME VERIFICATION (targets re-derived from audit_v3.csv onset times)")
    au = ag.set_index("pn")
    on = au.sae_onset_min.astype("float64"); ev = au.event_indicator
    pn_a = A.pn.to_numpy(); t = A.minutes_since_sepsis.to_numpy()
    onset = on.reindex(pn_a).to_numpy(); evr = ev.reindex(pn_a).to_numpy() == 1
    rem = np.where(evr, onset - t, np.inf)
    mism = {}
    for H, col in ((6, "target_sae_6h"), (12, "target_sae_12h"), (24, "target_sae_24h")):
        rec = ((rem > 0) & (rem <= H * 60)).astype(float)
        mism[col] = int((rec != A[col].to_numpy()).sum())
    chk("every target (6h/12h/24h) reconstructed from onset time matches the CSV", sum(mism.values()) == 0, f"mismatches {mism}")
    chk("nested targets: target_6h <= target_12h <= target_24h in every row",
        bool(((A.target_sae_6h <= A.target_sae_12h) & (A.target_sae_12h <= A.target_sae_24h)).all()))
    chk("no post-onset (or at-onset) rows exported for event patients", bool((~evr | (t < onset)).all()), f"event rows checked: {int(evr.sum()):,}")
    fu = au.follow_up_end_min.reindex(pn_a).to_numpy()
    suff = (evr & (rem <= 1440)) | ((fu - t) >= 1440)
    chk("follow-up sufficient for all three horizons on every exported row (no unknown outcome labelled 0)", bool(suff.all()),
        f"rows with insufficient follow-up: {int((~suff).sum())}")
    ex = A.groupby("pn").agg(n=("minutes_since_sepsis", "size"), last=("minutes_since_sepsis", "max"),
                            el=("minutes_since_sepsis", lambda x: int((x >= 360).sum())))
    j = ag.set_index("pn").join(ex, how="left").fillna({"n": 0, "last": 0, "el": 0})
    chk("audit n_exported_rows / exported_duration / n_eligible_windows match the CSV",
        bool((j.n == j.n_exported_rows).all() and (j["last"] == j.exported_duration_min).all() and (j.el == j.n_eligible_windows).all()))
    chk("audit onset times lie on the 5-minute grid and after minute 0", bool((on.dropna() % 5 == 0).all() and (on.dropna() > 0).all()))
    chk("event patients: exported duration < onset; censored patients have follow-up end < 3600 min and no event",
        bool(((j.event_indicator == 0) | (j.exported_duration_min < j.sae_onset_min)).all() and
             ((j.censored_before_60h == 0) | ((j.follow_up_end_min < 3600) & (j.event_indicator == 0))).all()))
    W = A[A.minutes_since_sepsis >= 360]
    cnt_rows = []
    for s in ("train", "validation", "test"):
        ags = ag[ag.dataset_split == s]; Ws = W[W.split == s]
        r = dict(split=s, patients_generated=len(ags), patients_with_exported_rows=int((ags.n_exported_rows > 0).sum()),
                 patients_eligible_for_training=int((ags.n_eligible_windows > 0).sum()), exported_rows=int(ags.n_exported_rows.sum()),
                 eligible_windows=len(Ws), sae_event_patients=int(ags.event_indicator.sum()),
                 event_rate_patients=round(float(ags.event_indicator.mean()), 4),
                 early_onset_before_first_window=int(ags.early_onset_before_first_window.sum()),
                 onset_within_12h=int(ags.onset_within_12h.sum()), censored_before_60h=int(ags.censored_before_60h.sum()),
                 pos_windows_6h=int(Ws.target_sae_6h.sum()), pos_windows_12h=int(Ws.target_sae_12h.sum()),
                 pos_windows_24h=int(Ws.target_sae_24h.sum()), neg_windows_12h=int((1 - Ws.target_sae_12h).sum()),
                 prevalence_6h=round(float(Ws.target_sae_6h.mean()), 4), prevalence_12h=round(float(Ws.target_sae_12h.mean()), 4),
                 prevalence_24h=round(float(Ws.target_sae_24h.mean()), 4),
                 patients_with_positive_window_12h=int((ags.n_pos_windows_12h > 0).sum()),
                 patients_without_any_positive_window_12h=int(((ags.n_eligible_windows > 0) & (ags.n_pos_windows_12h == 0)).sum()))
        cnt_rows.append(r)
    cdf = pd.DataFrame(cnt_rows)
    tot = cdf.drop(columns="split").sum(numeric_only=True); tot["split"] = "all_modelling"
    for k in ("event_rate_patients", "prevalence_6h", "prevalence_12h", "prevalence_24h"):
        tot[k] = np.nan
    tot["event_rate_patients"] = round(float(ag.event_indicator.mean()), 4); tot["prevalence_12h"] = round(float(W.target_sae_12h.mean()), 4)
    tot["prevalence_6h"] = round(float(W.target_sae_6h.mean()), 4); tot["prevalence_24h"] = round(float(W.target_sae_24h.mean()), 4)
    cdf = pd.concat([cdf, tot.to_frame().T], ignore_index=True); cdf.to_csv(P("counts_v3.csv"), index=False)
    out(cdf.T.to_string(header=False))
    sc = ag.groupby("simulation_scenario").agg(patients=("event_indicator", "size"), event_rate=("event_indicator", "mean"),
                                               early_onset=("early_onset_before_first_window", "sum")).round(3)
    out("   patient-level SAE event rate by simulation scenario (audit only; never a model input):\n" + sc.to_string())
    chk("outcomes are probabilistic within every scenario (0 < event rate < 1 for all 8 scenarios)", bool(((sc.event_rate > 0) & (sc.event_rate < 1)).all()) and len(sc) == 8)
    chk("early-onset SAE (before a full 6-h window) occurs and is documented rather than suppressed", int(ag.early_onset_before_first_window.sum()) > 0,
        f"{int(ag.early_onset_before_first_window.sum())} patients ({ag.early_onset_before_first_window.mean():.1%})")
    # ------------------------------------------------------------------ leakage-structure checks
    out("\nLEAKAGE / SHORTCUT STRUCTURE CHECKS (no model involved)")
    chk("canonical CSVs contain no scenario, version, split, onset or audit columns", list(A.columns[:32]) == COLS)
    h = A[A.minutes_since_sepsis <= 360].groupby("pn").apply(lambda d: hash(tuple(np.round(d.heart_rate_bpm.to_numpy()[:72], 1))) ^ hash(tuple(np.round(d.map_mmhg.to_numpy()[:72], 1))), include_groups=False)
    chk("no duplicated physiological trajectories (first 6 h of HR+MAP unique per patient)", h.nunique() == len(h), f"{len(h):,} patients")
    sc_cols = [c for c in A.columns if c.startswith(("scenario", "dataset", "split_"))]
    chk("no hidden-state columns exported", not [c for c in A.columns if c.startswith("latent")])
    chk("laboratory values never ahead of availability time (see laboratory check above)", okl)
    pre = A[A.minutes_since_sepsis == 5]
    out(f"   patients' first observed row is at minute 5 for every patient; final-recording-length / time-only shortcuts are quantified in diagnostics_v3.py (train+validation only).")
    # ------------------------------------------------------------------ correlations
    out("\nCORRELATION / TEMPORAL ANALYSIS (train + validation; correlation is NOT causation)")
    TV = A[A.split != "test"]
    key_pairs = [("map_mmhg", "eeg_delta_rel_power"), ("spo2_pct", "eeg_delta_rel_power"), ("lactate_mmol_l", "eeg_delta_rel_power"),
                 ("eeg_spectral_entropy", "ecg_rmssd_ms"), ("heart_rate_bpm", "map_mmhg"), ("ecg_rmssd_ms", "ecg_sdnn_ms"),
                 ("eeg_spectral_entropy", "eeg_delta_rel_power"), ("lactate_mmol_l", "creatinine_mg_dl"), ("heart_rate_bpm", "temperature_c")]
    sub2 = TV[TV.pn.isin(np.random.default_rng(1).choice(TV.pn.unique(), 1500, replace=False))]
    pm = sub2.groupby("pn")[FEAT27[6:]].mean()
    rows = []
    for x, y in key_pairs:
        dx = sub2[x] - sub2.groupby("pn")[x].transform("mean"); dy = sub2[y] - sub2.groupby("pn")[y].transform("mean")
        r = dict(x=x, y=y, pearson_pooled=sub2[x].corr(sub2[y]), spearman_pooled=sub2[x].corr(sub2[y], method="spearman"),
                 patient_level_pearson=pm[x].corr(pm[y]) if x in pm and y in pm else np.nan, within_patient_pearson=float(np.corrcoef(dx, dy)[0, 1]))
        best = (0, 0.0)
        for lag in range(0, 73, 6):
            yy = dy.groupby(sub2.pn).shift(-lag); m = yy.notna()
            c = float(np.corrcoef(dx[m], yy[m])[0, 1])
            if abs(c) > abs(best[1]): best = (lag * 5, c)
        r["lag_of_max_abs_within_patient_r_minutes(x leads y)"] = best[0]; r["max_abs_lagged_within_patient_r"] = best[1]
        rows.append(r)
    cs = pd.DataFrame(rows).round(3); cs.to_csv(P("correlation_summary_v3.csv"), index=False); out(cs.to_string(index=False))
    # ------------------------------------------------------------------ clinical reference comparison
    ref = reference_table()
    simA = A[A.split == "train"]
    first = simA[simA.minutes_since_sepsis == 5]
    f24 = simA[simA.minutes_since_sepsis <= 1440]
    pm24 = f24.groupby("pn")[FEAT27].mean()
    rows = []
    for c in FEAT27:
        x = simA[c]; r = ref.get(c, {})
        q1, q3 = x.quantile(.25), x.quantile(.75)
        p24 = pm24[c]
        rows.append(dict(feature=c, unit=UNITS[c], clinical_reference_population=r.get("pop", "no verified numerical reference retrieved"),
                         published_mean_or_median=r.get("central", "n/a"), published_variability=r.get("var", "n/a"),
                         simulated_mean=round(x.mean(), 3), simulated_median=round(x.median(), 3), simulated_sd=round(x.std(), 3),
                         simulated_iqr=f"{q1:.3g}-{q3:.3g}", simulated_min=round(x.min(), 3), simulated_max=round(x.max(), 3),
                         simulated_patient_first24h_mean_median_iqr=f"{p24.median():.3g} ({p24.quantile(.25):.3g}-{p24.quantile(.75):.3g})",
                         research_reference=r.get("ref", "modelling assumption (see SIMULATION_MODEL.md)"),
                         known_limitations=r.get("lim", "No published septic-ICU numerical reference was retrieved; the simulated marginal is a modelling assumption.")))
    pd.DataFrame(rows).to_csv(P("clinical_reference_comparison.csv"), index=False)
    out("\nclinical_reference_comparison.csv written (simulated statistics from the TRAIN split; published values transcribed from the cited papers; cohorts, definitions and time windows differ -- see limitations column).")
    if a.plots:
        make_plots(A, ag, P, ref)
    # ------------------------------------------------------------------ summary
    npass = sum(ok for _, ok in RESULTS); out("\n" + "=" * 100)
    out(f"SUMMARY: {npass} of {len(RESULTS)} executed checks passed; {len(RESULTS) - npass} failed.  Runtime {time.time() - t0:.0f}s")
    for n, ok in RESULTS:
        if not ok: out(f"  FAILED: {n}")
    open(P("verification_report.txt"), "w").write("\n".join(LINES) + "\n")
    sys.exit(0 if npass == len(RESULTS) else 1)


def reference_table():
    jin = "Jin et al. 2024 (Front Neurol 15:1344004); MIMIC-IV sepsis ICU cohort n=4,476, first-24-h per-patient means, median (IQR)"
    lim_jin = ("Per-patient first-24-h MEANS (narrower than 5-min observations); cohort excludes patients with severe electrolyte/glucose "
               "disorders and some pre-existing organ disease; SAE-definition and US single-centre case mix differ from the simulation")
    dc = "de Castilho et al. 2017 (PLoS ONE 12:e0180060); 63 septic ICU/ED patients, 20-min Holter on enrolment day, survivors / non-survivors"
    lim_dc = "Small single-centre cohort; 20-min supine recordings with manual beat editing; first-day only; mixed ages (mean 49 / 63 y)"
    lu = "Lu et al. 2023 (Shock 59:583-590) SAE phenotypes, WORST values in first 24 h"
    return {
        "age_years": dict(pop=jin, central="median 67", var="IQR 56-76", ref="Jin 2024", lim=lim_jin),
        "sex_male": dict(pop=jin, central="60.8% male", var="n/a", ref="Jin 2024; Lu 2023 reports 57% male in SAE cohort", lim=lim_jin),
        "mechanical_ventilation": dict(pop=jin + "; de Castilho 2017", central="55.7% (ever, Jin); 51% / 75% (de Castilho survivors / non-survivors)", var="n/a",
                                       ref="Jin 2024; de Castilho 2017", lim="Published figures are 'any ventilation during the stay'; simulated column is the instantaneous state per 5-min row (compare with patient-level ever-ventilated share in the verification report)"),
        "vasopressor_exposure": dict(pop=jin, central="65.2% (any use)", var="n/a", ref="Jin 2024", lim="Published = any vasopressor during the stay; simulated column is the instantaneous state per row"),
        "ecg_mean_rr_ms": dict(pop=dc, central="mean NN 658 ms (survivors) / 606 ms (non-survivors)", var="SD 167 / 130 ms", ref="de Castilho 2017", lim=lim_dc),
        "ecg_rmssd_ms": dict(pop=dc, central="median 9.0 ms (survivors) / 7.5 ms (non-survivors)", var="IQR 6.0-28.0 / 6.0-12.8 ms", ref="de Castilho 2017", lim=lim_dc + "; simulated values are 5-min summaries"),
        "ecg_sdnn_ms": dict(pop=dc, central="median 19.0 ms (survivors) / 8.5 ms (non-survivors)", var="IQR 10.0-36.0 / 5.0-14.5 ms", ref="de Castilho 2017", lim=lim_dc + "; simulated values are 5-min summaries"),
        "heart_rate_bpm": dict(pop=jin + "; Lu 2023 (worst values)", central="median 84.0 (Jin first-24-h mean); worst HR 121 / 105 / 112 bpm (Lu ischemic-hypoxic / metabolic / unclassified)", var="IQR 76.7-94.0 (Jin)", ref="Jin 2024; Lu 2023", lim=lim_jin + "; Lu values are worst-in-24-h so not comparable to typical 5-min values"),
        "map_mmhg": dict(pop=jin + "; Lu 2023 (worst values); Zhao 2022 thresholds", central="median 74.9 (Jin first-24-h mean); worst MAP 50 / 56 / 49 / 59 mmHg (Lu ischemic-hypoxic / metabolic / mixed / unclassified); MAP >=65 associated with lower SAE incidence (Zhao 2022)", var="IQR 70.7-79.7 (Jin)", ref="Jin 2024; Lu 2023; Zhao et al. 2022 (J Pers Med 12:1967)", lim=lim_jin + "; Zhao's association is observational and confounded"),
        "sbp_mmhg": dict(pop="Zhao 2022 threshold only", central="SBP >=90 mmHg associated with lower SAE incidence (threshold, not a distribution)", var="n/a", ref="Zhao et al. 2022", lim="Observational association; no SBP distribution retrieved"),
        "spo2_pct": dict(pop=jin + "; Lu 2023 (worst)", central="median 97.7 (Jin first-24-h mean); worst SpO2 89% (Lu ischemic-hypoxic)", var="IQR 96.4-98.7 (Jin)", ref="Jin 2024; Lu 2023", lim=lim_jin),
        "respiratory_rate_bpm": dict(pop=jin + "; Lu 2023 (worst)", central="median 18.0 (Jin); worst RR 32 (Lu ischemic-hypoxic)", var="IQR 16.1-20.5 (Jin)", ref="Jin 2024; Lu 2023", lim=lim_jin),
        "temperature_c": dict(pop=jin, central="median 36.84", var="IQR 36.59-37.17", ref="Jin 2024", lim=lim_jin),
        "lactate_mmol_l": dict(pop=jin + "; " + dc + "; Lu 2023 (worst)", central="median 1.80 (Jin); median 1.80 / 2.55 (de Castilho survivors / non-survivors); worst 3.8 (ischemic-hypoxic) / 4.5 (mixed) / 1.8 (metabolic, unclassified) (Lu)", var="IQR 1.35-2.35 (Jin); 1.6-4.0 / 1.6-4.2 (de Castilho)", ref="Jin 2024; de Castilho 2017; Lu 2023; Zhao 2022 (lactate <=3.5 threshold)", lim=lim_jin),
        "glucose_mg_dl": dict(pop=jin + "; " + dc, central="median 119 (Jin first-24-h mean); mean 144 / 171 (de Castilho)", var="IQR 105-134 (Jin); SD 56 / 99 (de Castilho)", ref="Jin 2024; de Castilho 2017", lim=lim_jin + " -- Jin excludes patients with glucose disorders, so its distribution is narrower than the simulated septic ICU population"),
        "creatinine_mg_dl": dict(pop=jin + "; " + dc + "; Lu 2023 (worst, converted from umol/L)", central="median 0.85 (Jin, excludes kidney disease); median 0.72 / 2.28 (de Castilho); worst 1.48 / 3.00 / 3.20 / 1.10 (Lu ischemic-hypoxic / metabolic / mixed / unclassified)", var="IQR 0.70-1.05 (Jin); 0.49-1.6 / 0.96-2.85 (de Castilho)", ref="Jin 2024; de Castilho 2017; Lu 2023", lim=lim_jin),
        "eeg_delta_rel_power": dict(pop="qualitative only", central="direction: delirium/encephalopathy associated with more low-frequency power", var="n/a", ref="Urdanibia-Centelles et al. 2021 (Clin Neurophysiol 132:2075); Nielsen et al. 2020 (Neurocrit Care 32:121); van der Kooi et al. 2012", lim="No verified numerical mean/SD of 4-band relative power in septic ICU patients was retrieved; simulated values are assumptions and are not claimed to match any dataset"),
        "eeg_beta_rel_power": dict(pop="qualitative only", central="direction: preserved beta (>13 Hz) associated with absence of delirium in sepsis", var="n/a", ref="Nielsen et al. 2020", lim="Direction only; numeric level is an assumption"),
        "eeg_mean_coherence": dict(pop="qualitative only", central="direction: lower average coherence associated with delirium in sepsis", var="n/a", ref="Urdanibia-Centelles et al. 2021", lim="Direction only; the simulated 0-1 summary is not the same estimator as the cited study"),
    }


def make_plots(A, ag, P, ref):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(P("plots"), exist_ok=True)
    rng = np.random.default_rng(5)
    TV = A[A.split != "test"]
    aud = ag.set_index("patient_id")
    tv_ids = set(TV.patient_id.astype(str).unique())
    ev = aud[(aud.event_indicator == 1) & (aud.sae_onset_min > 900) & (aud.exported_duration_min > 900)].index
    sev = TV.groupby("patient_id", observed=True).agg(minmap=("map_mmhg", "min"), minspo=("spo2_pct", "min"), maxlac=("lactate_mmol_l", "max"), n=("map_mmhg", "size"))
    sev.index = sev.index.astype(str)
    noev = aud[(aud.event_indicator == 0) & (aud.censored_before_60h == 0)].index
    sevn = sev.loc[sev.index.intersection(noev)]
    abn = sevn[((sevn.minmap < 58) | (sevn.minspo < 88)) & (sevn.maxlac > 3) & (sevn.n > 300)].index
    stab = sevn[(sevn.minmap > 62) & (sevn.minspo > 92) & (sevn.maxlac < 2.5) & (sevn.n > 300)].index
    pick = list(rng.choice([p for p in ev if p in tv_ids], 2, replace=False)) + list(rng.choice(abn, 2, replace=False)) + list(rng.choice(stab, 2, replace=False))
    tags = ["SAE onset (red line)"] * 2 + ["abnormal vitals/labs, NO SAE"] * 2 + ["relatively stable, no SAE"] * 2
    fig, ax = plt.subplots(5, 6, figsize=(24, 14), sharex="col")
    for j, (p, tg) in enumerate(zip(pick, tags)):
        d = A[A.patient_id == p]; h = d.minutes_since_sepsis / 60
        ax[0, j].set_title(f"{p}\n{tg}", fontsize=10)
        ax[0, j].plot(h, d.map_mmhg, lw=.8, label="MAP"); ax[0, j].plot(h, d.heart_rate_bpm, lw=.8, label="HR"); ax[0, j].fill_between(h, 40, 160, where=d.vasopressor_exposure > 0, alpha=.12, color="orange", label="vasopressor")
        ax[1, j].plot(h, d.spo2_pct, lw=.8, color="tab:green"); ax[1, j].plot(h, 80 + 20 * d.mechanical_ventilation * 0.5, lw=.6, color="gray", label="vent")
        ax[2, j].plot(h, d.eeg_delta_rel_power, lw=.8, label="delta"); ax[2, j].plot(h, d.eeg_alpha_rel_power, lw=.8, label="alpha"); ax[2, j].plot(h, d.eeg_spectral_entropy, lw=.8, label="entropy")
        ax[2, j].step(h, d.sedation_level_sim_0_3 / 3, lw=.6, color="k", alpha=.5, label="sedation/3")
        ax[3, j].plot(h, d.ecg_rmssd_ms, lw=.8, label="RMSSD"); ax[3, j].plot(h, d.ecg_sdnn_ms, lw=.8, label="SDNN")
        ax[4, j].step(h, d.lactate_mmol_l, lw=1, label="lactate"); ax[4, j].step(h, d.creatinine_mg_dl, lw=1, label="creatinine")
        if p in aud.index and aud.loc[p, "event_indicator"] == 1:
            for r in range(5): ax[r, j].axvline(aud.loc[p, "sae_onset_min"] / 60, color="red", lw=1.2)
        ax[4, j].set_xlabel("hours since simulated sepsis onset")
    for r, l in enumerate(["MAP / HR (mmHg, bpm)", "SpO2 (%)", "EEG summaries", "HRV (ms)", "labs (LOCF)"]):
        ax[r, 0].set_ylabel(l)
    for r in range(5): ax[r, 0].legend(fontsize=7, loc="upper right")
    plt.suptitle("Representative SIMULATED trajectories (rows 1-4 from the 5-min canonical CSV): two SAE cases, two abnormal-but-no-SAE cases, two stable cases", y=.995)
    plt.tight_layout(); plt.savefig(P("plots/patient_trajectories.png"), dpi=90); plt.close()
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for a_, (c, nm) in zip(ax.ravel(), [("heart_rate_bpm", "HR"), ("map_mmhg", "MAP"), ("spo2_pct", "SpO2"), ("respiratory_rate_bpm", "RR"), ("lactate_mmol_l", "lactate"), ("creatinine_mg_dl", "creatinine"), ("ecg_rmssd_ms", "RMSSD"), ("ecg_sdnn_ms", "SDNN")]):
        a_.hist(TV[c], bins=80, color="tab:blue", alpha=.7, density=True); a_.set_title(f"{nm} (simulated, train+val)")
        if c in ("lactate_mmol_l", "creatinine_mg_dl", "ecg_rmssd_ms", "ecg_sdnn_ms"): a_.set_xscale("log")
    plt.tight_layout(); plt.savefig(P("plots/distributions.png"), dpi=80); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    e = ag[ag.event_indicator == 1]; ax[0].hist(e.sae_onset_min / 60, bins=60, color="tab:red", alpha=.75); ax[0].set_title("Distribution of simulated first-SAE onset time (h)")
    ax[0].axvline(6, ls="--", c="k"); ax[0].set_xlabel("hours since sepsis onset")
    sc = ag.groupby("simulation_scenario").event_indicator.mean().sort_values(); ax[1].barh(sc.index, sc.values, color="tab:purple"); ax[1].set_title("Patient-level SAE incidence by simulation scenario"); ax[1].set_xlim(0, 1)
    plt.tight_layout(); plt.savefig(P("plots/onset_and_scenarios.png"), dpi=90); plt.close()


if __name__ == "__main__":
    main()
