"""
scripts/07_eda_train.py - V3-3 exploratory data analysis on TRAINING patients only.
Opens only the train CSV (plus the audit key for outcome labels and onset times). Validation and test are not read.
Everything is descriptive and in-sample: it explains the data and motivates the experiments, it does not select models.
Windows are not independent (neighbouring windows share 71 of 72 readings), so no p-values are reported.
Run from the project root:  python scripts/07_eda_train.py
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, META = ROOT / "data" / "raw", ROOT / "data" / "metadata"
OUT = ROOT / "reports" / "eda"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

GROUPS = {
    "context": ["age_years", "sex_male", "comorbidity_count", "mechanical_ventilation", "sedation_level_sim_0_3", "vasopressor_exposure"],
    "EEG": ["eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power", "eeg_alpha_delta_ratio",
            "eeg_burst_suppression_pct", "eeg_spectral_entropy", "eeg_mean_coherence"],
    "ECG": ["ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms"],
    "vitals": ["heart_rate_bpm", "sbp_mmhg", "dbp_mmhg", "map_mmhg", "spo2_pct", "respiratory_rate_bpm", "temperature_c"],
    "labs": ["lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl"],
}
FEATS = [c for g in GROUPS.values() for c in g]
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
TARGET, FIRST_ELIGIBLE_MIN = "target_sae_12h", 360
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def smd(a, b):
    return float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12))


def overlap(a, b, bins=40):
    lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
    if hi <= lo:
        return 1.0
    ha, e = np.histogram(a, bins, (lo, hi), density=True)
    hb, _ = np.histogram(b, bins, (lo, hi), density=True)
    return float(np.minimum(ha, hb).sum() * (e[1] - e[0]))


def med_iqr(s, d=1):
    q = s.quantile([0.25, 0.5, 0.75])
    return f"{q[0.5]:.{d}f} ({q[0.25]:.{d}f}-{q[0.75]:.{d}f})"


def n_pct(s):
    return f"{int(s.sum()):,} ({100 * s.mean():.1f}%)"


def event_study(df, pn, flag, feats, label, up_only=True):
    """mean of the next 12 readings minus the previous 12, around each 0->1 (or level-up) transition inside one patient."""
    f = df[flag].to_numpy()
    same = np.r_[False, pn[1:] == pn[:-1]]
    start = (f[1:] > f[:-1]) & same[1:]
    idx = np.nonzero(start)[0] + 1
    n = len(df)
    idx = idx[(idx >= 12) & (idx + 12 <= n)]
    idx = idx[(pn[idx - 12] == pn[idx]) & (pn[idx + 11] == pn[idx])]
    rows = []
    for c in feats:
        cs = np.r_[0.0, np.cumsum(df[c].to_numpy(float))]
        d = (cs[idx + 12] - cs[idx]) / 12 - (cs[idx] - cs[idx - 12]) / 12
        rows.append(dict(event=label, feature=c, n_transitions=len(idx), mean_change=float(d.mean()), se=float(d.std() / np.sqrt(len(d)))))
    return rows


def main():
    t0 = time.time()
    print("This script reads the TRAIN split only (validation and test are not opened).\n")
    audit = pd.read_csv(META / "audit_v3.csv")
    audit["pn"] = audit["patient_id"].str.slice(2).astype(np.int64)
    audit = audit[audit["dataset_split"] == "train"].set_index("pn")
    counts = pd.read_csv(META / "counts_v3.csv").set_index("split").loc["train"]
    df = pd.read_csv(RAW / "synthetic_sae_v3_train.csv")
    pn = df["patient_id"].str.slice(2).astype(np.int64).to_numpy()
    t = df["minutes_since_sepsis"].to_numpy()
    elig = t >= FIRST_ELIGIBLE_MIN
    y = df[TARGET].to_numpy()
    check("train patients with rows equal counts_v3.csv", len(np.unique(pn)) == int(counts["patients_with_exported_rows"]), f"{len(np.unique(pn)):,}")
    check("eligible windows equal counts_v3.csv", int(elig.sum()) == int(counts["eligible_windows"]), f"{int(elig.sum()):,}")
    check("positive 12 h windows equal counts_v3.csv", int(y[elig].sum()) == int(counts["pos_windows_12h"]), f"{int(y[elig].sum()):,}")

    # ---------------- Table 1 (patient level) ----------------
    pat = df.groupby(pn).agg(age=("age_years", "first"), male=("sex_male", "first"), comorbidities=("comorbidity_count", "first"),
                             ever_ventilated=("mechanical_ventilation", "max"), ever_vasopressor=("vasopressor_exposure", "max"),
                             max_sedation=("sedation_level_sim_0_3", "max"), recorded_hours=("minutes_since_sepsis", lambda s: s.max() / 60))
    first = df[df["minutes_since_sepsis"] == 5].set_index(pn[df["minutes_since_sepsis"].to_numpy() == 5])
    first = first[["heart_rate_bpm", "map_mmhg", "spo2_pct", "respiratory_rate_bpm", "temperature_c", "lactate_mmol_l",
                   "glucose_mg_dl", "creatinine_mg_dl", "eeg_delta_rel_power", "eeg_spectral_entropy", "ecg_rmssd_ms"]]
    pat = pat.join(first).join(audit["event_indicator"])
    pat["sedation_ge2_ever"] = (pat["max_sedation"] >= 2).astype(int)
    cont = [("age", "Age, years"), ("comorbidities", "Comorbidity count"), ("recorded_hours", "Recorded duration, h (leaks the outcome)"),
            ("heart_rate_bpm", "First reading: heart rate, bpm"), ("map_mmhg", "First reading: MAP, mmHg"),
            ("spo2_pct", "First reading: SpO2, %"), ("respiratory_rate_bpm", "First reading: respiratory rate"),
            ("temperature_c", "First reading: temperature, C"), ("lactate_mmol_l", "First reading: lactate, mmol/L"),
            ("glucose_mg_dl", "First reading: glucose, mg/dL"), ("creatinine_mg_dl", "First reading: creatinine, mg/dL"),
            ("eeg_delta_rel_power", "First reading: EEG delta fraction"), ("eeg_spectral_entropy", "First reading: EEG spectral entropy"),
            ("ecg_rmssd_ms", "First reading: RMSSD, ms")]
    binary = [("male", "Male sex"), ("ever_ventilated", "Ever ventilated (in record)"), ("ever_vasopressor", "Ever on vasopressor (in record)"),
              ("sedation_ge2_ever", "Sedation level >= 2 at some time")]
    ev, ne = pat[pat["event_indicator"] == 1], pat[pat["event_indicator"] == 0]
    rows = [dict(variable="Patients", all=f"{len(pat):,}", SAE=f"{len(ev):,}", no_SAE=f"{len(ne):,}", SMD="")]
    for c, lab in cont:
        d = 2 if c in ("eeg_delta_rel_power", "eeg_spectral_entropy") else 1
        rows.append(dict(variable=lab, all=med_iqr(pat[c], d), SAE=med_iqr(ev[c], d), no_SAE=med_iqr(ne[c], d), SMD=f"{smd(ev[c], ne[c]):+.2f}"))
    for c, lab in binary:
        rows.append(dict(variable=lab, all=n_pct(pat[c]), SAE=n_pct(ev[c]), no_SAE=n_pct(ne[c]), SMD=f"{smd(ev[c], ne[c]):+.2f}"))
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "07_table1_train.csv", index=False)
    print("\nTable 1: training patients (continuous: median (IQR); SMD = standardised mean difference SAE minus no SAE)")
    print(t1.to_string(index=False))

    # ---------------- window-level separation (12 h target) ----------------
    W = df.loc[elig, FEATS].reset_index(drop=True)
    yw = y[elig]
    pos, neg = W[yw == 1], W[yw == 0]
    sep = []
    for c in FEATS:
        sep.append(dict(feature=c, group=GROUP_OF[c], mean_positive=pos[c].mean(), mean_negative=neg[c].mean(), smd=smd(pos[c], neg[c]),
                        auroc=float(roc_auc_score(yw, W[c])), overlap=overlap(pos[c].to_numpy(), neg[c].to_numpy())))
    sep = pd.DataFrame(sep)
    sep["abs_auroc_dev"] = (sep["auroc"] - 0.5).abs()
    sep = sep.sort_values("abs_auroc_dev", ascending=False)
    sep.round(4).to_csv(OUT / "07_feature_separation_train.csv", index=False)
    grp = sep.groupby("group").agg(features=("feature", "size"), mean_abs_smd=("smd", lambda s: s.abs().mean()),
                                   best_abs_auroc_dev=("abs_auroc_dev", "max"), mean_overlap=("overlap", "mean")).round(3)
    grp.to_csv(OUT / "07_group_separation_train.csv")
    print("\nLatest value at the window end: positive vs negative 12 h windows (train, in-sample, descriptive; AUROC below 0.5 = lower value is riskier)")
    print(sep.head(12).round(3).to_string(index=False))
    print("\nBy modality group")
    print(grp.to_string())
    check("separation computed for all 27 features", len(sep) == 27)

    # ---------------- correlation structure ----------------
    corr = W.corr()
    corr.round(4).to_csv(OUT / "07_correlation_matrix_train.csv")
    iu = np.triu_indices(len(FEATS), 1)
    pairs = pd.DataFrame({"a": np.array(FEATS)[iu[0]], "b": np.array(FEATS)[iu[1]], "r": corr.to_numpy()[iu]})
    pairs["abs_r"] = pairs["r"].abs()
    top = pairs.sort_values("abs_r", ascending=False).head(10)
    print("\nStrongest correlations between features (eligible windows, last row)")
    print(top[["a", "b", "r"]].round(3).to_string(index=False))
    cross = pairs[[GROUP_OF[a] != GROUP_OF[b] for a, b in zip(pairs["a"], pairs["b"])]].sort_values("abs_r", ascending=False).head(8)
    print("\nStrongest correlations ACROSS modality groups")
    print(cross[["a", "b", "r"]].round(3).to_string(index=False))

    # ---------------- confounding by treatment ----------------
    sed = df.loc[elig, ["sedation_level_sim_0_3", "eeg_delta_rel_power", "eeg_spectral_entropy"]].assign(y=yw)
    st = sed.groupby(["sedation_level_sim_0_3", "y"]).agg(windows=("y", "size"), mean_delta=("eeg_delta_rel_power", "mean"),
                                                          mean_entropy=("eeg_spectral_entropy", "mean")).round(4).reset_index()
    prev = sed.groupby("sedation_level_sim_0_3")["y"].mean().round(4).rename("positive_share").reset_index()
    st = st.merge(prev, on="sedation_level_sim_0_3")
    st.to_csv(OUT / "07_sedation_eeg_train.csv", index=False)
    print("\nEEG by sedation level and 12 h outcome (windows): sedation moves the EEG whether or not SAE follows")
    print(st.to_string(index=False))
    es = (event_study(df, pn, "vasopressor_exposure", ["map_mmhg", "heart_rate_bpm", "lactate_mmol_l"], "vasopressor start")
          + event_study(df.assign(sed_level=df["sedation_level_sim_0_3"]), pn, "sed_level", ["eeg_delta_rel_power", "eeg_spectral_entropy", "heart_rate_bpm"], "sedation level increase")
          + event_study(df, pn, "mechanical_ventilation", ["spo2_pct", "respiratory_rate_bpm"], "ventilation start"))
    es = pd.DataFrame(es)
    es.round(4).to_csv(OUT / "07_treatment_event_study_train.csv", index=False)
    print("\nChange in the mean of the next 12 readings versus the previous 12 around a treatment change (descriptive, not causal)")
    print(es.round(3).to_string(index=False))

    # ---------------- peri-onset profiles ----------------
    onset = audit["sae_onset_min"]
    on_row = onset.reindex(pn).to_numpy(float)
    is_ev = audit["event_indicator"].reindex(pn).to_numpy() == 1
    nonev = df.loc[~is_ev, FEATS]
    mu, sd = nonev.mean(), nonev.std()
    show = ["eeg_delta_rel_power", "eeg_spectral_entropy", "eeg_mean_coherence", "map_mmhg", "spo2_pct", "ecg_rmssd_ms", "lactate_mmol_l", "heart_rate_bpm"]
    rem = on_row - t
    m = is_ev & (rem > 0) & (rem <= 1440)
    hb = np.ceil(rem[m] / 60).astype(int)
    Z = ((df.loc[m, show] - mu[show]) / sd[show]).assign(hours_before_onset=hb, pn=pn[m])
    prof = Z.groupby("hours_before_onset").agg(**{c: (c, "mean") for c in show}, patients=("pn", "nunique")).reset_index()
    prof.round(4).to_csv(OUT / "07_peri_onset_profiles_train.csv", index=False)
    print("\nPeri-onset profile (z-score vs non-event rows, event patients, hours before onset)")
    print(prof.iloc[[0, 3, 7, 11, 15, 19, 23]].round(2).to_string(index=False))

    # ---------------- figures ----------------
    top12 = sep.head(12)["feature"].tolist()
    fig, ax = plt.subplots(3, 4, figsize=(16, 9))
    for a, c in zip(ax.ravel(), top12):
        lo, hi = np.percentile(W[c], [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        a.hist(neg[c], bins=bins, alpha=0.5, density=True, label="no SAE in 12 h")
        a.hist(pos[c], bins=bins, alpha=0.5, density=True, label="SAE within 12 h")
        r = sep.set_index("feature").loc[c]
        a.set_title(f"{c}\nAUROC {r['auroc']:.2f}, overlap {r['overlap']:.2f}", fontsize=9)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Latest value at the window end, train windows: substantial overlap even for the best features", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "07_feature_separation.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATS)))
    ax.set_yticks(range(len(FEATS)))
    ax.set_xticklabels(FEATS, rotation=90, fontsize=7)
    ax.set_yticklabels(FEATS, fontsize=7)
    edge = np.cumsum([len(g) for g in GROUPS.values()]) - 0.5
    for e in edge[:-1]:
        ax.axhline(e, color="k", lw=0.6)
        ax.axvline(e, color="k", lw=0.6)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title("Pearson correlation of the 27 features (train windows, last row); lines separate modality groups")
    fig.tight_layout()
    fig.savefig(FIG / "07_correlation_heatmap.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for lab, yy in (("no SAE in 12 h", 0), ("SAE within 12 h", 1)):
        s = st[st["y"] == yy]
        ax[0].plot(s["sedation_level_sim_0_3"], s["mean_delta"], marker="o", label=lab)
        ax[1].plot(s["sedation_level_sim_0_3"], s["mean_entropy"], marker="o", label=lab)
    ax[0].set_title("Mean EEG delta fraction by sedation level")
    ax[1].set_title("Mean spectral entropy by sedation level")
    for a in ax[:2]:
        a.set_xlabel("sedation level (synthetic 0-3)")
        a.set_xticks([0, 1, 2, 3])
        a.legend(fontsize=8)
    lab_es = es.assign(name=es["event"] + ": " + es["feature"])
    ax[2].barh(lab_es["name"], lab_es["mean_change"], xerr=1.96 * lab_es["se"], color="tab:green")
    ax[2].axvline(0, color="k", lw=0.8)
    ax[2].set_title("Change after a treatment change (next 12 minus previous 12 readings)")
    ax[2].tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "07_confounding.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for a, c in zip(ax.ravel(), show):
        a.plot(-prof["hours_before_onset"], prof[c], marker="o", ms=3, color="tab:red")
        a.axhline(0, color="k", lw=0.8)
        a.set_title(c, fontsize=9)
        a.set_xlabel("hours relative to SAE onset")
        a.set_ylabel("z vs non-event rows")
    fig.suptitle("Average deviation before SAE onset (event patients, train; descriptive, not matched for elapsed time)")
    fig.tight_layout()
    fig.savefig(FIG / "07_peri_onset.png", dpi=110)
    plt.close(fig)

    rng = np.random.default_rng(7)
    ag = df.groupby(pn).agg(minmap=("map_mmhg", "min"), minspo=("spo2_pct", "min"), maxlac=("lactate_mmol_l", "max"),
                            meandelta=("eeg_delta_rel_power", "mean"), n=("minutes_since_sepsis", "size")).join(audit[["event_indicator", "sae_onset_min", "censored_before_60h"]])
    ev_c = ag[(ag.event_indicator == 1) & (ag.sae_onset_min.between(1080, 1800)) & (ag.n > 250)].index.to_numpy()
    sev_c = ag[(ag.event_indicator == 0) & (ag.censored_before_60h == 0) & (ag.n > 300) & ((ag.minmap < 58) | (ag.minspo < 88)) &
               (ag.maxlac > 3) & (ag.meandelta > 0.5)].index.to_numpy()
    pick = list(rng.choice(ev_c, 3, replace=False)) + list(rng.choice(sev_c, 3, replace=False))
    fig, ax = plt.subplots(5, 6, figsize=(24, 13), sharex="col")
    for j, p in enumerate(pick):
        d = df[pn == p]
        h = d["minutes_since_sepsis"] / 60
        ax[0, j].set_title(f"PT{p}: " + ("SAE onset (red)" if j < 3 else "severe abnormalities, NO SAE"), fontsize=10)
        ax[0, j].plot(h, d["map_mmhg"], lw=0.8, label="MAP")
        ax[0, j].plot(h, d["heart_rate_bpm"], lw=0.8, label="HR")
        ax[0, j].fill_between(h, 40, 160, where=d["vasopressor_exposure"] > 0, alpha=0.12, color="orange")
        ax[1, j].plot(h, d["spo2_pct"], lw=0.8, color="tab:green")
        ax[2, j].plot(h, d["eeg_delta_rel_power"], lw=0.8, label="delta")
        ax[2, j].plot(h, d["eeg_spectral_entropy"], lw=0.8, label="entropy")
        ax[2, j].step(h, d["sedation_level_sim_0_3"] / 3, lw=0.6, color="k", alpha=0.5, label="sedation/3")
        ax[3, j].plot(h, d["ecg_rmssd_ms"], lw=0.8, label="RMSSD")
        ax[3, j].plot(h, d["ecg_sdnn_ms"], lw=0.8, label="SDNN")
        ax[4, j].step(h, d["lactate_mmol_l"], lw=1, label="lactate")
        ax[4, j].step(h, d["creatinine_mg_dl"], lw=1, label="creatinine")
        if j < 3:
            for r in range(5):
                ax[r, j].axvline(ag.loc[p, "sae_onset_min"] / 60, color="red", lw=1.2)
        ax[4, j].set_xlabel("hours since sepsis onset")
    for r, lab in enumerate(["MAP / HR", "SpO2 (%)", "EEG summaries", "HRV (ms)", "labs (carried forward)"]):
        ax[r, 0].set_ylabel(lab)
        if r != 1:
            ax[r, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Train examples: patients can look equally abnormal with and without a later SAE", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG / "07_example_trajectories.png", dpi=90)
    plt.close(fig)

    pd.DataFrame(checks, columns=["check", "passed", "detail"]).to_csv(OUT / "07_checks.csv", index=False)
    ok = sum(c[1] for c in checks)
    print(f"\nSaved tables and figures to {OUT.relative_to(ROOT)}")
    print(f"\nSUMMARY: {ok} of {len(checks)} consistency checks passed ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok == len(checks) else 1)


if __name__ == "__main__":
    main()