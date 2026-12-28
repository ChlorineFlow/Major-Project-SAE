#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_v2_v3.py -- combine the existing SAE V2 cohort with the SAE V3 cohort WITHOUT re-splitting anything.

  train(V2) + train(V3)            -> combined_train.csv
  validation(V2) + validation(V3)  -> combined_validation.csv
  test(V2)  (frozen)               -> v2_frozen_test.csv   (only the old precomputed MAP-change column is dropped)
  test(V3)  (fresh)                -> v3_fresh_test.csv
  dataset_mapping.csv, merge_report.txt

Nothing is randomly re-split; no V2 test patient enters development data; version / scenario are written ONLY to
dataset_mapping.csv (never into a model-input CSV).

Usage
  python merge_v2_v3.py --v2-dir PATH_TO_V2 --v3-dir SAE_V3 --out-dir merged
  python merge_v2_v3.py --v2-train a.csv --v2-val b.csv --v2-test c.csv --v3-dir SAE_V3 --out-dir merged [--v2-audit audit_v2.csv]
If the V2 files cannot be found the script stops WITHOUT creating any merged file (exit code 2).
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd

COLS = ["patient_id", "minutes_since_sepsis", "age_years", "sex_male", "comorbidity_count", "mechanical_ventilation",
        "sedation_level_sim_0_3", "vasopressor_exposure", "eeg_delta_rel_power", "eeg_theta_rel_power",
        "eeg_alpha_rel_power", "eeg_beta_rel_power", "eeg_alpha_delta_ratio", "eeg_burst_suppression_pct",
        "eeg_spectral_entropy", "eeg_mean_coherence", "ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms",
        "heart_rate_bpm", "sbp_mmhg", "dbp_mmhg", "map_mmhg", "spo2_pct", "respiratory_rate_bpm", "temperature_c",
        "lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl", "target_sae_6h", "target_sae_12h", "target_sae_24h"]
OLD_MAP_CHANGE = "map_change_1h_mmhg"
FEAT27, TARGETS = COLS[2:29], COLS[29:]
# generous plausibility windows used only to flag unit / definition mismatches (not clinical thresholds)
UNIT_WINDOW = {"heart_rate_bpm": (20, 230), "sbp_mmhg": (30, 260), "dbp_mmhg": (10, 160), "map_mmhg": (20, 200), "spo2_pct": (50, 100.01),
               "respiratory_rate_bpm": (2, 70), "temperature_c": (30, 43), "lactate_mmol_l": (0.1, 30), "glucose_mg_dl": (20, 800),
               "creatinine_mg_dl": (0.1, 20), "ecg_mean_rr_ms": (250, 1800), "ecg_rmssd_ms": (0.5, 400), "ecg_sdnn_ms": (0.5, 500),
               "eeg_delta_rel_power": (0, 1), "eeg_theta_rel_power": (0, 1), "eeg_alpha_rel_power": (0, 1), "eeg_beta_rel_power": (0, 1),
               "eeg_spectral_entropy": (0, 1), "eeg_mean_coherence": (0, 1), "eeg_burst_suppression_pct": (0, 100), "age_years": (18, 110)}
LINES, FAILS, WARNS = [], [], []


def out(s=""):
    print(s); LINES.append(s)


def ok(name, cond, detail="", warn_only=False):
    tag = "PASS" if cond else ("WARN" if warn_only else "FAIL")
    out(f"[{tag}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond: (WARNS if warn_only else FAILS).append(name)


def find(v2dir, key):
    c = [f for f in glob.glob(os.path.join(v2dir, "**", "*.csv"), recursive=True) if key in os.path.basename(f).lower()
         and "audit" not in os.path.basename(f).lower() and "live" not in os.path.basename(f).lower() and "all" not in os.path.basename(f).lower()]
    return sorted(c)[0] if c else None


def pn(s): return s.astype(str).str.slice(2).astype(np.int64)


def load(path, label, drop_old=True):
    df = pd.read_csv(path)
    extra = set(df.columns) - set(COLS) - {OLD_MAP_CHANGE}; miss = set(COLS) - set(df.columns)
    ok(f"{label}: all 32 canonical columns present", not miss, f"missing {sorted(miss)}")
    ok(f"{label}: no unexpected extra columns", not extra, f"extra {sorted(extra)}")
    if miss: sys.exit(f"cannot continue: {label} lacks {sorted(miss)}")
    had = OLD_MAP_CHANGE in df.columns
    out(f"   {label}: {len(df):,} rows, {df.patient_id.nunique():,} patients; precomputed '{OLD_MAP_CHANGE}' column {'found and REMOVED' if had else 'not present'}")
    return df[COLS].copy()


def checks(df, label, ref_kind):
    num = df[COLS[1:]].to_numpy(float)
    ok(f"{label}: no NaN/inf", np.isfinite(num).all())
    ids = df.patient_id.astype(str)
    ok(f"{label}: patient ids look like PT<number>", ids.str.fullmatch(r"PT\d+").all())
    p = pn(df.patient_id).to_numpy(); t = df.minutes_since_sepsis.to_numpy()
    new = np.r_[True, p[1:] != p[:-1]]
    ok(f"{label}: each patient is one contiguous block", len(np.unique(p)) == new.sum())
    d = np.diff(t)[~new[1:]]
    ok(f"{label}: timestamps strictly increasing within patient", bool((d > 0).all()), f"min step {d.min() if len(d) else 'n/a'}")
    ok(f"{label}: 5-minute grid (all steps == 5)", bool((d == 5).all()), f"steps seen {sorted(set(d.astype(int)))[:6]}", warn_only=True)
    ok(f"{label}: no duplicate (patient, minute)", not df.duplicated(["patient_id", "minutes_since_sepsis"]).any())
    bad = {c: (float(df[c].min()), float(df[c].max())) for c, (lo, hi) in UNIT_WINDOW.items() if df[c].min() < lo or df[c].max() > hi}
    ok(f"{label}: feature ranges consistent with the documented units", not bad, f"outside plausibility window: {bad}", warn_only=True)
    s4 = df[["eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power"]].sum(1)
    ok(f"{label}: EEG relative powers sum to 1 (tol 1e-3)", float((s4 - 1).abs().max()) < 1e-3, f"max dev {float((s4 - 1).abs().max()):.2e}", warn_only=True)
    ok(f"{label}: MAP = (SBP+2DBP)/3 (tol 0.1)", float((df.map_mmhg - (df.sbp_mmhg + 2 * df.dbp_mmhg) / 3).abs().max()) < 0.1, warn_only=True)
    ok(f"{label}: mean RR = 60000/HR (tol 1 ms)", float((df.ecg_mean_rr_ms - 60000 / df.heart_rate_bpm).abs().max()) < 1.0, warn_only=True)
    ok(f"{label}: alpha/delta ratio = alpha/delta (abs tol 1e-4 + 0.1% relative)", bool(((df.eeg_alpha_rel_power / df.eeg_delta_rel_power - df.eeg_alpha_delta_ratio).abs() <= 1e-4 + 1e-3 * df.eeg_alpha_delta_ratio.abs()).all()), warn_only=True)
    st = df.groupby("patient_id", observed=True)[["age_years", "sex_male", "comorbidity_count"]].nunique()
    ok(f"{label}: age, sex, comorbidity constant per patient", bool((st == 1).all().all()))
    ok(f"{label}: nested targets 6h <= 12h <= 24h", bool(((df.target_sae_6h <= df.target_sae_12h) & (df.target_sae_12h <= df.target_sae_24h)).all()))
    ok(f"{label}: targets binary", set(np.unique(df[TARGETS].to_numpy())) <= {0, 1})
    # target-definition consistency: once positive, a target must stay positive until the end of the (pre-onset) record, and the three
    # horizons must imply the same onset time  (first 24h-positive row + 24 h == first 12h-positive row + 12 h == first 6h-positive row + 6 h)
    g = df.assign(pn=p).groupby("pn")
    f24 = g.apply(lambda x: x.minutes_since_sepsis[x.target_sae_24h == 1].min(), include_groups=False)
    f12 = g.apply(lambda x: x.minutes_since_sepsis[x.target_sae_12h == 1].min(), include_groups=False)
    f6 = g.apply(lambda x: x.minutes_since_sepsis[x.target_sae_6h == 1].min(), include_groups=False)
    # onset consistency: first-positive rows of the three horizons must be exactly 12 h and 6 h apart, evaluated only where the earlier
    # horizon is not already positive on the very first exported row (left-censored cases carry no information about the onset)
    m1 = f24.notna() & f12.notna() & (f24 > 5); m2 = f12.notna() & f6.notna() & (f12 > 5)
    c1 = float((f24[m1] + 720 == f12[m1]).mean()) if m1.any() else np.nan
    c2 = float((f12[m2] + 360 == f6[m2]).mean()) if m2.any() else np.nan
    ok(f"{label}: first-positive rows of 24h/12h/6h targets are exactly 12 h and 6 h apart (one consistent onset)",
       all(np.isnan(c) or c > 0.999 for c in (c1, c2)), f"24h->12h {c1:.4f} (n={int(m1.sum())}), 12h->6h {c2:.4f} (n={int(m2.sum())})")
    mono = (df.assign(pn=p).groupby("pn").target_sae_24h.apply(lambda x: bool((np.diff(x.to_numpy()) >= 0).all()), include_groups=False)).mean()
    ok(f"{label}: target_24h never returns to 0 after turning 1 (no post-onset rows)", mono > 0.999, f"{mono:.4f} of patients", warn_only=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir"); ap.add_argument("--v2-train"); ap.add_argument("--v2-val"); ap.add_argument("--v2-test")
    ap.add_argument("--v2-audit", help="optional V2 patient table with patient_id and (optionally) scenario / follow-up columns")
    ap.add_argument("--v3-dir", default="."); ap.add_argument("--prefix", default="synthetic_sae_v3"); ap.add_argument("--out-dir", default="merged")
    a = ap.parse_args()
    v2 = {"train": a.v2_train, "val": a.v2_val, "test": a.v2_test}
    if a.v2_dir:
        for k, key in (("train", "train"), ("val", "val"), ("test", "test")):
            v2[k] = v2[k] or find(a.v2_dir, key)
    if not all(v2.values()) or not all(os.path.exists(f) for f in v2.values()):
        print("V2 files not found (train/validation/test):", v2, "\nNo merged files were created. Provide --v2-dir or --v2-train/--v2-val/--v2-test.")
        sys.exit(2)
    os.makedirs(a.out_dir, exist_ok=True)
    out("SAE V2 + V3 MERGE REPORT"); out("=" * 90)
    D = {}
    for ver, files in (("V2", v2), ("V3", {"train": os.path.join(a.v3_dir, f"{a.prefix}_train.csv"), "val": os.path.join(a.v3_dir, f"{a.prefix}_validation.csv"),
                                         "test": os.path.join(a.v3_dir, f"{a.prefix}_test.csv")})):
        for sp, f in files.items():
            D[(ver, sp)] = load(f, f"{ver} {sp} ({os.path.basename(f)})")
    out("\nUnits/definitions, chronology and target checks per file")
    P = {}
    for k, df in D.items(): P[k] = checks(df, f"{k[0]} {k[1]}", k[0])
    out("\nPatient-id uniqueness and separation")
    sets = {k: set(np.unique(v)) for k, v in P.items()}
    keys = list(sets)
    clash = [(a_, b_, len(sets[a_] & sets[b_])) for i, a_ in enumerate(keys) for b_ in keys[i + 1:] if sets[a_] & sets[b_]]
    ok("no patient id appears in more than one file (V2/V3 and train/validation/test all disjoint)", not clash, f"overlaps {clash}")
    v2ids = set().union(*[sets[k] for k in keys if k[0] == "V2"]); v3ids = set().union(*[sets[k] for k in keys if k[0] == "V3"])
    ok("V2 ids (PT1..PT2406 expected) and V3 ids (PT2407.. expected) do not collide", not (v2ids & v3ids), f"V2 range {min(v2ids)}-{max(v2ids)}, V3 range {min(v3ids)}-{max(v3ids)}")
    out("\nComparison of V2 and V3 feature scales (first-pass unit check; medians)")
    cmp = pd.DataFrame({"V2_median": D[("V2", "train")][FEAT27].median(), "V3_median": D[("V3", "train")][FEAT27].median()})
    cmp["ratio"] = (cmp.V3_median / cmp.V2_median.replace(0, np.nan)).round(2); out(cmp.round(3).to_string())
    big = cmp[(cmp.ratio > 3) | (cmp.ratio < 1 / 3)]
    ok("no feature median differs by more than 3x between V2 and V3 (would suggest a unit/definition mismatch)", big.empty, f"{list(big.index)}", warn_only=True)
    out("\nCensoring / follow-up compatibility")
    for k in (("V2", "train"), ("V3", "train")):
        d = D[k]; last = d.groupby("patient_id", observed=True).minutes_since_sepsis.max()
        out(f"   {k[0]} train: last recorded minute median {last.median():.0f}, max {last.max():.0f}; patients with any positive 24h label {(d.groupby('patient_id', observed=True).target_sae_24h.max() == 1).mean():.3f}")
    out("   MANUAL CHECK REQUIRED: the CSVs cannot show whether V2 non-event patients had >= 24 h of outcome follow-up after their last row. "
        "V3 guarantees it (60 h follow-up, 24-36 h export, unknown-label rows removed). Confirm from the V2 generator before treating V2 negatives as comparable.")
    if FAILS:
        out(f"\nSTOPPED: {len(FAILS)} hard check(s) failed; no merged files written."); open(os.path.join(a.out_dir, "merge_report.txt"), "w").write("\n".join(LINES)); sys.exit(1)
    # -------------------------------------------------------------------------------- write outputs
    cat = lambda x, y: pd.concat([x, y], ignore_index=True)
    outs = {"combined_train.csv": cat(D[("V2", "train")], D[("V3", "train")]), "combined_validation.csv": cat(D[("V2", "val")], D[("V3", "val")]),
            "v2_frozen_test.csv": D[("V2", "test")], "v3_fresh_test.csv": D[("V3", "test")]}
    for fn, df in outs.items(): df[COLS].to_csv(os.path.join(a.out_dir, fn), index=False)
    aud3 = pd.read_csv(os.path.join(a.v3_dir, "audit_v3.csv")); sc3 = aud3.set_index("patient_id").simulation_scenario
    sc2 = {}
    if a.v2_audit and os.path.exists(a.v2_audit):
        a2 = pd.read_csv(a.v2_audit); col = next((c for c in a2.columns if "scenario" in c.lower()), None)
        sc2 = a2.set_index("patient_id")[col].to_dict() if col else {}
    rows = []
    for (ver, sp), df in D.items():
        split = {"train": "train", "val": "validation", "test": "test_v2_frozen" if ver == "V2" else "test_v3_fresh"}[sp]
        for pid in df.patient_id.astype(str).unique():
            rows.append((pid, ver, split, (sc3.get(pid, "n/a") if ver == "V3" else sc2.get(pid, "not_available_for_V2"))))
    pd.DataFrame(rows, columns=["patient_id", "dataset_version", "split", "simulation_scenario"]).to_csv(os.path.join(a.out_dir, "dataset_mapping.csv"), index=False)
    out("\nOUTPUT SUMMARY (patients with at least one exported row)")
    for fn, df in outs.items(): out(f"   {fn:26s} {df.patient_id.nunique():6,d} patients {len(df):10,d} rows")
    out("   Expected patient totals when every generated V3 patient has rows: train 1,920+5,800=7,720; validation 240+800=1,040; V2 test 240; V3 test 1,000.")
    out("   A few V3 patients (very early onset or early censoring) legitimately have no exported rows; they remain in audit_v3.csv.")
    out(f"\nChecks: {len(WARNS)} warning(s): {WARNS}" if WARNS else "\nAll checks passed.")
    out("dataset_mapping.csv holds version/scenario for subgroup analysis ONLY -- do not use it as a model input.")
    open(os.path.join(a.out_dir, "merge_report.txt"), "w").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
