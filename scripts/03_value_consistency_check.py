"""
scripts/03_value_consistency_check.py - V3-2 data audit, group 3
Flags, ordinal ranges, patient-constant fields, documented ranges, formula checks, redundancy,
laboratory schedule and last-result-carried-forward. Saves evidence to reports/audit/.
Run from the project root:  python scripts/03_value_consistency_check.py
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, META = ROOT / "data" / "raw", ROOT / "data" / "metadata"
OUT = ROOT / "reports" / "audit"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SPLITS = {"train": "synthetic_sae_v3_train.csv", "validation": "synthetic_sae_v3_validation.csv",
          "test": "synthetic_sae_v3_test.csv"}
BANDS = ["eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power"]
LABCOL = {"lactate": "lactate_mmol_l", "glucose": "glucose_mg_dl", "creatinine": "creatinine_mg_dl"}
BINARY = ["sex_male", "mechanical_ventilation", "vasopressor_exposure",
          "target_sae_6h", "target_sae_12h", "target_sae_24h"]
STATIC = ["age_years", "sex_male", "comorbidity_count"]

results = []   # (split, check, passed, detail)


def check(split, name, ok, detail=""):
    results.append((split, name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {split}: {name}" + (f"  ({detail})" if detail else ""))


def locf_mismatches(pn, t, values, lm):
    """Rows whose lab column differs from the last result available at that minute."""
    m = lm.sort_values(["pn", "result_available_minute"])
    mpn = m["pn"].to_numpy(np.int64)
    mav = m["result_available_minute"].to_numpy(np.int64)
    mval = m["value"].to_numpy(float)
    key_a, key_m = pn * 10000 + t, mpn * 10000 + mav
    idx = np.searchsorted(key_m, key_a, side="right") - 1
    valid = (idx >= 0) & (mpn[np.clip(idx, 0, None)] == pn)
    return int((~valid).sum()) + int((np.abs(mval[idx[valid]] - values[valid]) > 1e-6).sum())


def main():
    t0 = time.time()
    spec = pd.read_csv(META / "ranges_v3.csv").set_index("feature")[["spec_min", "spec_max"]].dropna()
    lab = pd.read_csv(RAW / "laboratory_metadata.csv")
    lab["pn"] = lab["patient_id"].str.slice(2).astype(np.int64)
    resid_rows, treat_rows, keep = [], [], {}

    for split, fname in SPLITS.items():
        print(f"\n--- {split} ---")
        df = pd.read_csv(RAW / fname)
        pn = df["patient_id"].str.slice(2).astype(np.int64).to_numpy()
        t = df["minutes_since_sepsis"].to_numpy(np.int64)

        for c in BINARY:
            check(split, f"{c} contains only 0 and 1", df[c].isin([0, 1]).all())
        check(split, "sedation level only 0, 1, 2 or 3", df["sedation_level_sim_0_3"].isin([0, 1, 2, 3]).all())
        check(split, "comorbidity count is a whole number from 0 to 8", df["comorbidity_count"].between(0, 8).all(),
              f"max {df['comorbidity_count'].max()}")
        check(split, "age is a whole number from 18 to 95", df["age_years"].between(18, 95).all(),
              f"{df['age_years'].min()}-{df['age_years'].max()}")
        check(split, "targets are nested: 6 h <= 12 h <= 24 h",
              ((df["target_sae_6h"] <= df["target_sae_12h"]) & (df["target_sae_12h"] <= df["target_sae_24h"])).all())
        nun = df.groupby("patient_id")[STATIC].nunique()
        check(split, "age, sex and comorbidity count are constant within every patient", bool((nun == 1).all().all()),
              f"{len(nun):,} patients")

        out_of = {}
        for feat, r in spec.iterrows():
            lo, hi = r["spec_min"], r["spec_max"]
            nl, nh = int((df[feat] < lo).sum()), int((df[feat] > hi).sum())
            if nl or nh:
                out_of[feat] = (nl, nh)
        check(split, f"all {len(spec)} features with a documented range stay inside it "
                     "(ranges describe the export, they are not clinical limits)", not out_of, str(out_of) if out_of else "")

        s4 = df[BANDS].to_numpy()
        e_sum = s4.sum(1) - 1
        check(split, "the four EEG band fractions sum to 1 (tolerance 1e-6)", float(np.abs(e_sum).max()) <= 1e-6,
              f"max deviation {np.abs(e_sum).max():.2e}")
        check(split, "all four band fractions are strictly positive (alpha/delta is defined)", bool((s4 > 0).all()),
              f"smallest {s4.min():.4f}")
        e_adr = df["eeg_alpha_rel_power"] / df["eeg_delta_rel_power"] - df["eeg_alpha_delta_ratio"]
        check(split, "alpha/delta ratio equals alpha / delta (4-decimal rounding)", float(e_adr.abs().max()) <= 6e-5,
              f"max error {e_adr.abs().max():.2e}")
        e_map = df["map_mmhg"] - (df["sbp_mmhg"] + 2 * df["dbp_mmhg"]) / 3
        check(split, "MAP equals (SBP + 2 DBP) / 3 (tolerance 0.0051)", float(e_map.abs().max()) <= 0.0051,
              f"max error {e_map.abs().max():.4f} mmHg")
        e_rr = df["ecg_mean_rr_ms"] - 60000 / df["heart_rate_bpm"]
        check(split, "mean RR equals 60000 / heart rate (tolerance 0.051 ms)", float(e_rr.abs().max()) <= 0.051,
              f"max error {e_rr.abs().max():.4f} ms")
        check(split, "SBP is above DBP in every row", bool((df["sbp_mmhg"] > df["dbp_mmhg"]).all()),
              f"smallest pulse pressure {(df['sbp_mmhg'] - df['dbp_mmhg']).min():.1f} mmHg")
        check(split, "DBP <= MAP <= SBP in every row",
              bool(((df["dbp_mmhg"] <= df["map_mmhg"]) & (df["map_mmhg"] <= df["sbp_mmhg"])).all()))
        for q, e, tol in (("EEG sum - 1", e_sum, 1e-6), ("alpha/delta ratio", e_adr.to_numpy(), 6e-5),
                          ("MAP formula", e_map.to_numpy(), 0.0051), ("mean RR formula", e_rr.to_numpy(), 0.051)):
            resid_rows.append(dict(split=split, quantity=q, max_abs_error=float(np.abs(e).max()), tolerance=tol))
        if split == "train":
            keep = {"MAP - (SBP + 2 DBP)/3  [mmHg]": e_map.to_numpy(), "mean RR - 60000/HR  [ms]": e_rr.to_numpy(),
                    "sum of 4 EEG fractions - 1": e_sum, "alpha/delta ratio - alpha/delta": e_adr.to_numpy()}
            pairs = [("map_mmhg", "sbp_mmhg"), ("map_mmhg", "dbp_mmhg"), ("eeg_alpha_rel_power", "eeg_alpha_delta_ratio"),
                     ("eeg_delta_rel_power", "eeg_alpha_rel_power"), ("eeg_delta_rel_power", "eeg_spectral_entropy"),
                     ("ecg_rmssd_ms", "ecg_sdnn_ms"), ("ecg_mean_rr_ms", "heart_rate_bpm")]
            red = [dict(feature_a=a, feature_b=b, pearson_r=round(float(df[a].corr(df[b])), 4)) for a, b in pairs]
            red.append(dict(feature_a="ecg_mean_rr_ms", feature_b="60000/heart_rate_bpm",
                            pearson_r=round(float(df["ecg_mean_rr_ms"].corr(60000 / df["heart_rate_bpm"])), 4)))
            red_df = pd.DataFrame(red)

        lm_split = lab[lab["dataset_split"] == split]
        for name, col in LABCOL.items():
            lm = lm_split[lm_split["lab_name"] == name]
            bad = locf_mismatches(pn, t, df[col].to_numpy(float), lm)
            check(split, f"{col} equals the last result available at that minute (no future values)", bad == 0,
                  f"{bad} rows differ")
            check(split, f"every patient has {name} results in laboratory_metadata.csv",
                  set(np.unique(pn).tolist()) <= set(lm["pn"].tolist()))

        ever = df.groupby("patient_id")[["mechanical_ventilation", "vasopressor_exposure"]].max()
        sed = df["sedation_level_sim_0_3"].value_counts(normalize=True).reindex([0, 1, 2, 3]).fillna(0)
        treat_rows.append(dict(split=split, rows=len(df),
                               ventilated_rows_pct=round(100 * df["mechanical_ventilation"].mean(), 1),
                               vasopressor_rows_pct=round(100 * df["vasopressor_exposure"].mean(), 1),
                               patients_ever_ventilated_pct=round(100 * ever["mechanical_ventilation"].mean(), 1),
                               patients_ever_vasopressor_pct=round(100 * ever["vasopressor_exposure"].mean(), 1),
                               sedation0_pct=round(100 * sed[0], 1), sedation1_pct=round(100 * sed[1], 1),
                               sedation2_pct=round(100 * sed[2], 1), sedation3_pct=round(100 * sed[3], 1)))
        del df

    print("\n--- laboratory schedule (all splits) ---")
    lm = lab[lab["dataset_split"].isin(SPLITS)].sort_values(["patient_id", "lab_name", "sample_index"]).copy()
    check("all", "every result becomes available at or after its sample minute",
          bool((lm["result_available_minute"] >= lm["sample_minute"]).all()))
    check("all", "initial results (sample 0) of every patient are available at minute 0",
          bool((lm.loc[lm["sample_index"] == 0, "result_available_minute"] == 0).all()))
    lm["dt_h"] = lm.groupby(["patient_id", "lab_name"])["sample_minute"].diff() / 60
    rep = lm[lm["sample_index"] == 1]
    stat_rows = []
    for name in LABCOL:
        d = lm.loc[lm["lab_name"] == name, "dt_h"].dropna()
        q = d.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        top = rep.loc[rep["lab_name"] == name, "sample_minute"].value_counts(normalize=True).iloc[0]
        stat_rows.append(dict(lab=name, results=int((lm["lab_name"] == name).sum()), repeat_intervals=len(d),
                              interval_h_p5=round(q[0.05], 2), p25=round(q[0.25], 2), median=round(q[0.5], 2),
                              p75=round(q[0.75], 2), p95=round(q[0.95], 2), min=round(d.min(), 2),
                              largest_share_of_patients_with_same_first_repeat_minute=round(float(top), 4)))
        check("all", f"{name}: no single first-repeat minute is shared by more than 10% of patients "
                     "(V2 used one fixed schedule for everyone)", top < 0.10, f"largest share {top:.3f}")
    stats_df = pd.DataFrame(stat_rows)
    print(stats_df.to_string(index=False))

    resid_df, treat_df = pd.DataFrame(resid_rows), pd.DataFrame(treat_rows)
    print("\nFormula residuals (max absolute error vs tolerance)")
    print(resid_df.to_string(index=False))
    print("\nRedundant feature pairs (train, Pearson r) - interpret ablations and importances with this in mind")
    print(red_df.to_string(index=False))
    print("\nTreatment summary (descriptive)")
    print(treat_df.to_string(index=False))

    pd.DataFrame(results, columns=["split", "check", "passed", "detail"]).to_csv(OUT / "03_checks.csv", index=False)
    resid_df.to_csv(OUT / "03_formula_residuals.csv", index=False)
    red_df.to_csv(OUT / "03_redundancy_pairs.csv", index=False)
    stats_df.to_csv(OUT / "03_lab_interval_stats.csv", index=False)
    treat_df.to_csv(OUT / "03_treatment_summary.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for a, (title, arr) in zip(ax.ravel(), keep.items()):
        a.hist(arr, bins=80, color="tab:blue")
        a.set_yscale("log")
        a.set_title(title)
        a.set_ylabel("rows (log scale)")
    fig.suptitle("Formula residuals, train split (rounding-level only)")
    fig.tight_layout()
    fig.savefig(FIG / "03_formula_residuals.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for j, name in enumerate(LABCOL):
        d = lm.loc[lm["lab_name"] == name, "dt_h"].dropna().clip(upper=30)
        ax[0, j].hist(d, bins=60, color="tab:green")
        ax[0, j].set_title(f"{name}: hours between samples")
        ax[0, j].set_xlabel("hours (clipped at 30)")
        ax[1, j].hist(rep.loc[rep["lab_name"] == name, "sample_minute"] / 60, bins=60, color="tab:orange")
        ax[1, j].set_title(f"{name}: time of the first repeat sample")
        ax[1, j].set_xlabel("hours since sepsis onset")
        ax[0, j].set_ylabel("samples")
        ax[1, j].set_ylabel("patients")
    fig.suptitle("Laboratory schedules are patient-specific and value-dependent (all splits)")
    fig.tight_layout()
    fig.savefig(FIG / "03_lab_schedule.png", dpi=130)
    plt.close(fig)
    print(f"\nSaved tables and figures to {OUT.relative_to(ROOT)}")

    ok = sum(r[2] for r in results)
    print(f"\nSUMMARY: {ok} of {len(results)} checks passed ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok == len(results) else 1)


if __name__ == "__main__":
    main()