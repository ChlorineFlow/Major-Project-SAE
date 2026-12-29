"""
scripts/04_label_audit.py - V3-2 data audit, group 4: labels
Recompute every target from the audit key (target = 1 iff 0 < onset - t <= horizon), nesting, no post-onset rows,
no 1-to-0 flips, follow-up sufficiency, per-patient positive-window counts, earliest onset, events beyond the
visible record, onset distribution, replay-patient label flips and the MAP-change worked example.
The audit key is used here for VERIFICATION ONLY. It is never a model input.
Run from the project root:  python scripts/04_label_audit.py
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
RAW, LIVE, META = ROOT / "data" / "raw", ROOT / "data" / "live", ROOT / "data" / "metadata"
OUT = ROOT / "reports" / "audit"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SPLITS = {"train": "synthetic_sae_v3_train.csv", "validation": "synthetic_sae_v3_validation.csv",
          "test": "synthetic_sae_v3_test.csv"}
HORIZONS = (6, 12, 24)
STEP, FIRST_ELIGIBLE_MIN, WINDOW_ROWS = 5, 360, 72
TARGETS = [f"target_sae_{h}h" for h in HORIZONS]

results = []


def check(split, name, ok, detail=""):
    results.append((split, name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {split}: {name}" + (f"  ({detail})" if detail else ""))


def main():
    t0 = time.time()
    audit = pd.read_csv(META / "audit_v3.csv")
    audit["pn"] = audit["patient_id"].str.slice(2).astype(np.int64)
    audit = audit.set_index("pn")
    summary, prev_rows, examples = [], [], {}

    for split, fname in SPLITS.items():
        print(f"\n--- {split} ---")
        df = pd.read_csv(RAW / fname, usecols=["patient_id", "minutes_since_sepsis"] + TARGETS)
        pn = df["patient_id"].str.slice(2).astype(np.int64).to_numpy()
        t = df["minutes_since_sepsis"].to_numpy(np.int64)
        a = audit[audit["dataset_split"] == split]
        onset = a["sae_onset_min"].reindex(pn).to_numpy(float)          # NaN where no event
        ev = a["event_indicator"].reindex(pn).to_numpy() == 1
        follow = a["follow_up_end_min"].reindex(pn).to_numpy(float)
        rem = np.where(ev, onset - t, np.inf)

        for h in HORIZONS:
            rec = ((rem > 0) & (rem <= h * 60)).astype(int)
            bad = int((rec != df[f"target_sae_{h}h"].to_numpy()).sum())
            check(split, f"every target_sae_{h}h row equals 'onset falls in (t, t + {h} h]' from the audit key",
                  bad == 0, f"{bad} mismatches in {len(df):,} rows")
        check(split, "no exported row is at or after the patient's onset", int((ev & (t >= onset)).sum()) == 0)
        same = np.r_[False, pn[1:] == pn[:-1]]
        flips = sum(int(((np.diff(df[c].to_numpy()) < 0) & same[1:]).sum()) for c in TARGETS)
        check(split, "no target flips from 1 back to 0 inside a patient", flips == 0, f"{flips} flips")
        suff = (ev & (rem <= 1440)) | ((follow - t) >= 1440)
        check(split, "every row has full 24 h follow-up or an event inside 24 h (no unknown outcome labelled 0)",
              bool(suff.all()), f"{int((~suff).sum())} rows lack follow-up")

        elig = t >= FIRST_ELIGIBLE_MIN
        codes, uniq = pd.factorize(pn)
        for h in HORIZONS:
            pos = (rem > 0) & (rem <= h * 60) & elig
            rec_cnt = pd.Series(np.bincount(codes[pos], minlength=len(uniq)), index=uniq)
            aud_cnt = a[f"n_pos_windows_{h}h"].reindex(uniq)
            check(split, f"per-patient positive {h} h window counts equal the audit",
                  bool((rec_cnt.to_numpy() == aud_cnt.to_numpy()).all()), f"{len(uniq):,} patients compared")
        absent = a[~a.index.isin(uniq)]
        check(split, "patients missing from the CSV have zero rows and zero positive windows in the audit",
              bool((absent["n_exported_rows"] == 0).all() and (absent["n_pos_windows_24h"] == 0).all()),
              f"{len(absent)} patients without rows")

        e = a[a["event_indicator"] == 1]
        on = e["sae_onset_min"].astype(float)
        check(split, "onset times are positive multiples of 5 minutes", bool(((on % STEP == 0) & (on > 0)).all()),
              f"earliest onset {int(on.min())} min, latest {int(on.max())} min")
        check(split, "early_onset_before_first_window flag equals (event and onset <= 360 min)",
              bool((a["early_onset_before_first_window"] == ((a["event_indicator"] == 1) &
                                                               (a["sae_onset_min"].astype(float) <= 360)).astype(int)).all()))
        check(split, "onset_within_12h flag equals (event and onset <= 720 min)",
              bool((a["onset_within_12h"] == ((a["event_indicator"] == 1) &
                                               (a["sae_onset_min"].astype(float) <= 720)).astype(int)).all()))
        check(split, "event patients: exported record ends before the onset",
              bool((e["exported_duration_min"] < e["sae_onset_min"].astype(float)).all()))
        check(split, "censored patients have no event and follow-up shorter than 60 h",
              bool(((a["censored_before_60h"] == 0) | ((a["event_indicator"] == 0) & (a["follow_up_end_min"] < 3600))).all()))

        beyond = int((e["exported_duration_min"] < on - STEP).sum())
        summary.append(dict(
            split=split, patients_generated=len(a), patients_with_rows=len(uniq), event_patients=len(e),
            event_rate=round(len(e) / len(a), 4), early_onset_le_6h=int(a["early_onset_before_first_window"].sum()),
            onset_le_12h=int(a["onset_within_12h"].sum()), censored=int(a["censored_before_60h"].sum()),
            events_beyond_visible_record=beyond, earliest_onset_min=int(on.min()),
            median_onset_h=round(float(on.median()) / 60, 1),
            pct_events_after_36h=round(100 * float((on > 2160).mean()), 1)))
        if split == "train":
            h_bin = (t[elig] // 60).astype(int)
            for h in HORIZONS:
                y = df[f"target_sae_{h}h"].to_numpy()[elig]
                s = pd.Series(y).groupby(h_bin).mean()
                for hb, v in s.items():
                    prev_rows.append(dict(horizon_h=h, hour_since_sepsis=int(hb), prevalence=round(float(v), 4)))
            cand = [p for p in a[(a["event_indicator"] == 1) & (a["sae_onset_min"].astype(float).between(1200, 1800)) &
                                 (a["n_exported_rows"] > 300)].index[:2]]
            for p in cand:
                m = pn == p
                examples[p] = (t[m], df.loc[m, TARGETS].to_numpy(), float(audit.loc[p, "sae_onset_min"]))
        del df

    summ = pd.DataFrame(summary)
    print("\nLabel summary per split")
    print(summ.to_string(index=False))
    summ.to_csv(OUT / "04_label_summary.csv", index=False)
    pd.DataFrame(prev_rows).to_csv(OUT / "04_prevalence_by_hour_train.csv", index=False)

    print("\nPatient-level event rate by simulation scenario (audit only - the scenario is never a model input)")
    g = audit[audit["dataset_split"].isin(SPLITS)].groupby("simulation_scenario").agg(
        patients=("event_indicator", "size"), events=("event_indicator", "sum"),
        early_onset=("early_onset_before_first_window", "sum"))
    g["event_rate"] = (g["events"] / g["patients"]).round(3)
    g = g.sort_values("event_rate", ascending=False)
    print(g.to_string())
    g.to_csv(OUT / "04_scenario_event_rates.csv")
    check("all", "every scenario has an event rate strictly between 0 and 1 (outcomes are probabilistic)",
          bool(((g["event_rate"] > 0) & (g["event_rate"] < 1)).all()),
          f"{g['event_rate'].min():.3f} to {g['event_rate'].max():.3f}")

    print("\n--- replay patients (label flips from the answer key; the replay files carry no labels) ---")
    key = pd.read_csv(META / "live_answer_key.csv")
    rows = []
    for _, r in key.iterrows():
        pid = r["patient_id"]
        a_on = audit.loc[int(pid[2:]), "sae_onset_min"]
        check("live", f"{pid}: answer key onset equals audit onset",
              (pd.isna(r["sae_onset_min"]) and pd.isna(a_on)) or float(r["sae_onset_min"]) == float(a_on))
        d = pd.read_csv(LIVE / f"synthetic_live_{pid}.csv", usecols=["minutes_since_sepsis", "map_mmhg"])
        if pd.notna(r["sae_onset_min"]):
            on = int(r["sae_onset_min"])
            rows.append(dict(patient_id=pid, scenario=r["demo_scenario"], onset_min=on,
                             target_24h_turns_on_at_min=max(on - 1440, STEP), target_12h_turns_on_at_min=on - 720,
                             target_6h_turns_on_at_min=on - 360, last_row_before_onset_min=on - STEP))
        mp = d["map_mmhg"]
        chg = mp - mp.shift(12)
        check("live", f"{pid}: MAP change map[-1]-map[-13] is undefined (NaN) for the first 12 rows, never zero-filled",
              int(chg.isna().sum()) == 12 and int((chg.iloc[:12].notna()).sum()) == 0, f"{int(chg.isna().sum())} NaN rows")
    fl = pd.DataFrame(rows)
    print(fl.to_string(index=False))
    fl.to_csv(OUT / "04_live_label_flips.csv", index=False)
    pid = key.loc[key["sae_onset_min"].notna(), "patient_id"].iloc[0]
    d = pd.read_csv(LIVE / f"synthetic_live_{pid}.csv", usecols=["minutes_since_sepsis", "map_mmhg"]).set_index("minutes_since_sepsis")
    tx = 400
    ex = pd.DataFrame({"patient": [pid], "minute_now": [tx], "map_now": [d.loc[tx, "map_mmhg"]], "minute_60_min_earlier": [tx - 60],
                       "map_60_min_earlier": [d.loc[tx - 60, "map_mmhg"]]})
    ex["map_change_1h"] = (ex["map_now"] - ex["map_60_min_earlier"]).round(2)
    print("\nMAP-change worked example (endpoint at minute 400; 13th reading counted back from the endpoint is minute 340)")
    print(ex.to_string(index=False))
    ex.to_csv(OUT / "04_map_change_example.csv", index=False)

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for split in SPLITS:
        x = audit[(audit["dataset_split"] == split) & (audit["event_indicator"] == 1)]["sae_onset_min"].astype(float) / 60
        ax[0].hist(x, bins=np.arange(0, 61, 2), alpha=0.5, label=f"{split} (n={len(x):,})", density=True)
    ax[0].axvline(6, color="k", ls="--", lw=1)
    ax[0].text(6.5, ax[0].get_ylim()[1] * 0.92, "first full 6 h window", fontsize=8)
    ax[0].set_xlabel("hours since sepsis onset")
    ax[0].set_ylabel("share of event patients")
    ax[0].set_title("When SAE onset happens (event patients)")
    ax[0].legend(fontsize=8)
    pv = pd.DataFrame(prev_rows)
    for h in HORIZONS:
        s = pv[pv["horizon_h"] == h]
        ax[1].plot(s["hour_since_sepsis"], s["prevalence"], marker="o", ms=3, label=f"{h} h target")
    ax[1].set_xlabel("hours since sepsis onset (prediction time)")
    ax[1].set_ylabel("share of windows with target = 1")
    ax[1].set_title("Positive-window prevalence over time (train)")
    ax[1].legend(fontsize=8)
    ax[2].barh(g.index, g["event_rate"], color="tab:purple")
    ax[2].set_xlim(0, 1)
    ax[2].set_xlabel("share of patients with SAE within 60 h")
    ax[2].set_title("Event rate by simulation scenario (audit only)")
    fig.tight_layout()
    fig.savefig(FIG / "04_onset_prevalence_scenarios.png", dpi=130)
    plt.close(fig)

    if examples:
        fig, ax = plt.subplots(len(examples), 1, figsize=(10, 3.2 * len(examples)), squeeze=False)
        for k, (p, (tt, yy, on)) in enumerate(examples.items()):
            for j, h in enumerate(HORIZONS):
                ax[k, 0].step(tt / 60, yy[:, j] + 0.06 * j, where="post", label=f"{h} h target")
            ax[k, 0].axvline(on / 60, color="red", lw=1.2)
            ax[k, 0].text(on / 60 + 0.2, 0.5, "SAE onset (record ends just before)", color="red", fontsize=8)
            ax[k, 0].set_title(f"PT{p}: targets turn on 24 h, 12 h and 6 h before onset")
            ax[k, 0].set_xlabel("hours since sepsis onset")
            ax[k, 0].legend(fontsize=8, loc="center left")
        fig.tight_layout()
        fig.savefig(FIG / "04_label_timeline_examples.png", dpi=130)
        plt.close(fig)

    pd.DataFrame(results, columns=["split", "check", "passed", "detail"]).to_csv(OUT / "04_checks.csv", index=False)
    ok = sum(r[2] for r in results)
    print(f"\nSaved tables and figures to {OUT.relative_to(ROOT)}")
    print(f"\nSUMMARY: {ok} of {len(results)} checks passed ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok == len(results) else 1)


if __name__ == "__main__":
    main()