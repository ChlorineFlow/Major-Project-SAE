"""
scripts/05_shortcut_audit.py - V3-2 data audit, group 5: leakage and shortcuts
Measures how much outcome information sits in things that are NOT physiology and must stay out of the inputs:
record length, elapsed time, the laboratory clock (how often results arrive), static fields, and the patient id.
Uses TRAIN and VALIDATION only. The test split is not read by this script, and nothing here selects or tunes a model.
Records stop at onset in V3, so record length reveals the outcome by construction: it is measured here and never used.
Run from the project root:  python scripts/05_shortcut_audit.py
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, META = ROOT / "data" / "raw", ROOT / "data" / "metadata"
OUT = ROOT / "reports" / "audit"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FIRST_ELIGIBLE_MIN, WINDOW_MIN, N_BOOT, SEED = 360, 360, 100, 2026
LABS = {"lactate": "lactate_mmol_l", "glucose": "glucose_mg_dl", "creatinine": "creatinine_mg_dl"}
COLS = ["patient_id", "minutes_since_sepsis", "age_years", "sex_male", "comorbidity_count",
        "lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl", "target_sae_6h", "target_sae_12h", "target_sae_24h"]

checks, rows = [], []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def load(split):
    df = pd.read_csv(RAW / f"synthetic_sae_v3_{split}.csv", usecols=COLS)
    df["pn"] = df["patient_id"].str.slice(2).astype(np.int64)
    df["L"] = df.groupby("pn")["minutes_since_sepsis"].transform("max")       # final recorded minute (retrospective)
    return df


def boot_ci(y, p, pn):
    rng = np.random.default_rng(SEED)
    codes, uniq = pd.factorize(pn)
    aps, aus = [], []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        aps.append(average_precision_score(y, p, sample_weight=w))
        aus.append(roc_auc_score(y, p, sample_weight=w))
    return np.percentile(aps, [2.5, 97.5]), np.percentile(aus, [2.5, 97.5])


def record(name, target, y, p, pn, prospective, fit_on="train"):
    ap, au = float(average_precision_score(y, p)), float(roc_auc_score(y, p))
    (a_lo, a_hi), (u_lo, u_hi) = boot_ci(y, p, pn)
    prev = float(y.mean())
    rows.append(dict(baseline=name, fit_on=fit_on, evaluated_on="validation", target=target, windows=len(y), prevalence=round(prev, 4),
                     AP=round(ap, 4), AP_ci_low=round(float(a_lo), 4), AP_ci_high=round(float(a_hi), 4),
                     AP_lift_over_prevalence=round(ap / prev, 2), AUROC=round(au, 4),
                     AUROC_ci_low=round(float(u_lo), 4), AUROC_ci_high=round(float(u_hi), 4),
                     available_prospectively="yes" if prospective else "NO (retrospective leak)"))
    print(f"{name:62s} {target:>4}  AP {ap:.3f} [{a_lo:.3f}-{a_hi:.3f}]  lift {ap / prev:4.2f}  AUROC {au:.3f}  "
          f"{'' if prospective else '<-- NOT AVAILABLE PROSPECTIVELY'}")


def lr_scores(Xtr, ytr, Xva):
    sc = StandardScaler().fit(Xtr)
    return LogisticRegression(max_iter=300).fit(sc.transform(Xtr), ytr).predict_proba(sc.transform(Xva))[:, 1]


def main():
    t0 = time.time()
    print("This script reads train and validation only; the test split is not opened.\n")
    audit = pd.read_csv(META / "audit_v3.csv")
    audit["pn"] = audit["patient_id"].str.slice(2).astype(np.int64)
    audit = audit.set_index("pn")
    tr, va = load("train"), load("validation")

    # ---------- laboratory clock: results that became available inside each 6 h window ----------
    lab = pd.read_csv(RAW / "laboratory_metadata.csv", usecols=["patient_id", "dataset_split", "lab_name", "result_available_minute"])
    lab = lab[lab["dataset_split"].isin(["train", "validation"])]
    lab["pn"] = lab["patient_id"].str.slice(2).astype(np.int64)
    keys = {n: np.sort(g["pn"].to_numpy() * 10000 + g["result_available_minute"].to_numpy())
            for n, g in lab.groupby("lab_name")}

    def lab_counts(w):
        k = w["pn"].to_numpy() * 10000
        t = w["minutes_since_sepsis"].to_numpy()
        return np.column_stack([np.searchsorted(keys[n], k + t, side="right") - np.searchsorted(keys[n], k + t - WINDOW_MIN, side="right")
                                for n in LABS])

    # sanity: counted results can never be fewer than observed value changes in the carried-forward column
    ok_all, eq = True, []
    sub = tr[tr["pn"] <= tr["pn"].min() + 300]
    for n, col in LABS.items():
        for _, g in sub.groupby("pn"):
            changes = int((g[col].diff().fillna(0) != 0).sum())
            k = keys[n]
            base = g["pn"].iloc[0] * 10000
            res = int(np.searchsorted(k, base + g["minutes_since_sepsis"].max(), side="right") - np.searchsorted(k, base, side="right"))
            ok_all &= changes <= res
            eq.append(changes == res)
    check("lab result counts from laboratory_metadata.csv are never below the value changes seen in the data",
          ok_all, f"{100 * np.mean(eq):.1f}% of patient-labs have changes == results (repeats of the same value are invisible)")

    # ---------- patient level: record length by outcome ----------
    pl = tr.groupby("pn").agg(rows=("minutes_since_sepsis", "size"), last=("minutes_since_sepsis", "max"))
    pl = pl.join(audit[["event_indicator"]])
    pl["hours"] = pl["last"] / 60
    summ = pl.groupby("event_indicator")["hours"].describe(percentiles=[0.05, 0.5, 0.95])[["count", "mean", "5%", "50%", "95%"]].round(2)
    summ.index = ["no SAE within 60 h", "SAE within 60 h"]
    print("\nRecorded duration (hours) by patient outcome, train")
    print(summ.to_string())
    summ.to_csv(OUT / "05_record_length_by_outcome.csv")
    au_len = float(roc_auc_score(pl["event_indicator"], -pl["last"]))
    el = pl[pl["last"] >= FIRST_ELIGIBLE_MIN]
    au_len_el = float(roc_auc_score(el["event_indicator"], -el["last"]))
    print(f"patient-level AUROC of 'shorter record -> SAE': all patients {au_len:.3f}; patients with an eligible window {au_len_el:.3f}")
    ev_p = pl[pl["event_indicator"] == 1]["hours"]
    nev_p = pl[pl["event_indicator"] == 0]["hours"]
    print(f"median recorded hours: SAE patients {ev_p.median():.1f}, non-SAE patients {nev_p.median():.1f}")
    au_id = float(roc_auc_score(pl["event_indicator"], pl.index.to_numpy()))
    check("patient id number carries no outcome information (patient-level AUROC within 0.47-0.53)", abs(au_id - 0.5) <= 0.03,
          f"AUROC {au_id:.3f}")

    # ---------- window level baselines (train fit -> validation evaluation) ----------
    wtr = tr[tr["minutes_since_sepsis"] >= FIRST_ELIGIBLE_MIN].reset_index(drop=True)
    wva = va[va["minutes_since_sepsis"] >= FIRST_ELIGIBLE_MIN].reset_index(drop=True)
    print(f"\nEligible windows: train {len(wtr):,}, validation {len(wva):,}. All numbers below are MEASUREMENTS, not pass/fail tests.")
    print("lift = AP divided by the validation prevalence of that target (1.00 = no skill)\n")
    b_tr, b_va = (wtr["minutes_since_sepsis"] // 60).astype(int), (wva["minutes_since_sepsis"] // 60).astype(int)
    for h in (6, 12, 24):
        tgt = f"target_sae_{h}h"
        prev_by_bin = wtr.groupby(b_tr)[tgt].mean()
        p = b_va.map(prev_by_bin).fillna(wtr[tgt].mean()).to_numpy()
        record("elapsed time only (1-hour bins fitted on train)", f"{h}h", wva[tgt].to_numpy(), p, wva["pn"].to_numpy(), True)
        if h == 12:
            time_curve = pd.DataFrame({"hour": prev_by_bin.index, "train_prevalence": prev_by_bin.values,
                                       "validation_prevalence": wva.groupby(b_va)[tgt].mean().reindex(prev_by_bin.index).values})
    y12 = wva["target_sae_12h"].to_numpy()
    m_tr, m_va = wtr["minutes_since_sepsis"] >= 720, wva["minutes_since_sepsis"] >= 720
    prev12 = wtr[m_tr].groupby(b_tr[m_tr])["target_sae_12h"].mean()
    p = b_va[m_va].map(prev12).fillna(wtr.loc[m_tr, "target_sae_12h"].mean()).to_numpy()
    record("elapsed time only, windows from hour 12 onward (post-hoc sensitivity)", "12h", y12[m_va.to_numpy()], p,
           wva["pn"].to_numpy()[m_va.to_numpy()], True)
    record("static fields only: age, sex, comorbidity count (logistic regression)", "12h", y12,
           lr_scores(wtr[["age_years", "sex_male", "comorbidity_count"]].to_numpy(float), wtr["target_sae_12h"].to_numpy(),
                     wva[["age_years", "sex_male", "comorbidity_count"]].to_numpy(float)), wva["pn"].to_numpy(), True)
    ctr, cva = lab_counts(wtr), lab_counts(wva)
    print(f"mean results per 6 h window: lactate {ctr[:, 0].mean():.2f}, glucose {ctr[:, 1].mean():.2f}, creatinine {ctr[:, 2].mean():.2f}")
    record("laboratory clock only: number of new results in the window (logistic regression, upper bound)", "12h", y12,
           lr_scores(ctr.astype(float), wtr["target_sae_12h"].to_numpy(), cva.astype(float)), wva["pn"].to_numpy(), True)
    record("LEAK: final recorded minute of the patient (shorter record = riskier)", "12h", y12, -wva["L"].to_numpy(float),
           wva["pn"].to_numpy(), False)
    record("LEAK: recorded time still to come, final minute - current minute", "12h", y12,
           -(wva["L"] - wva["minutes_since_sepsis"]).to_numpy(float), wva["pn"].to_numpy(), False)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "05_shortcut_baselines.csv", index=False)
    time_curve.to_csv(OUT / "05_time_only_curve.csv", index=False)
    pd.DataFrame(checks, columns=["check", "passed", "detail"]).to_csv(OUT / "05_checks.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].hist(nev_p, bins=np.arange(0, 37, 1), alpha=0.55, density=True, label=f"no SAE within 60 h (n={len(nev_p):,})")
    ax[0].hist(ev_p, bins=np.arange(0, 37, 1), alpha=0.55, density=True, label=f"SAE within 60 h (n={len(ev_p):,})")
    ax[0].set_xlabel("recorded duration (hours)")
    ax[0].set_ylabel("share of patients")
    ax[0].set_title("Record length reveals the outcome (train)")
    ax[0].legend(fontsize=8)
    ax[1].plot(time_curve["hour"], time_curve["train_prevalence"], marker="o", ms=3, label="train (fit)")
    ax[1].plot(time_curve["hour"], time_curve["validation_prevalence"], marker="s", ms=3, label="validation (observed)")
    ax[1].set_xlabel("hours since sepsis onset")
    ax[1].set_ylabel("share of windows with 12 h target = 1")
    ax[1].set_title("Elapsed-time-only baseline")
    ax[1].legend(fontsize=8)
    r12 = res[res["target"] == "12h"].drop_duplicates("baseline", keep="first")
    short = {"elapsed time only (1-hour bins fitted on train)": "time only", "elapsed time only, windows from hour 12 onward (post-hoc sensitivity)": "time only, from h12",
             "static fields only: age, sex, comorbidity count (logistic regression)": "static fields",
             "laboratory clock only: number of new results in the window (logistic regression, upper bound)": "lab clock",
             "LEAK: final recorded minute of the patient (shorter record = riskier)": "LEAK final minute",
             "LEAK: recorded time still to come, final minute - current minute": "LEAK time to end"}
    colors = ["tab:red" if b.startswith("LEAK") else "tab:blue" for b in r12["baseline"]]
    ax[2].bar([short[b] for b in r12["baseline"]], r12["AP_lift_over_prevalence"], color=colors,
              yerr=[r12["AP_lift_over_prevalence"] - r12["AP_ci_low"] / r12["prevalence"], r12["AP_ci_high"] / r12["prevalence"] - r12["AP_lift_over_prevalence"]],
              capsize=3)
    ax[2].axhline(1.0, color="k", ls="--", lw=1)
    ax[2].set_ylabel("AP lift over prevalence (1 = no skill)")
    ax[2].set_title("Non-physiology baselines, 12 h target (validation)")
    ax[2].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIG / "05_shortcut_audit.png", dpi=130)
    plt.close(fig)

    ok = sum(c[1] for c in checks)
    print(f"\nSaved tables and figure to {OUT.relative_to(ROOT)}")
    print(f"\nSUMMARY: {ok} of {len(checks)} structural checks passed; {len(rows)} baselines measured ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok == len(checks) else 1)


if __name__ == "__main__":
    main()