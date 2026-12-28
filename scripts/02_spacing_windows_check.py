"""
scripts/02_spacing_windows_check.py - V3-2 data audit, group 2
Ordering, 5-minute spacing, time range, duplicates, 72-row window counts, split separation.
Run from the project root:  python scripts/02_spacing_windows_check.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, META = ROOT / "data" / "raw", ROOT / "data" / "metadata"
SPLITS = {"train": "synthetic_sae_v3_train.csv", "validation": "synthetic_sae_v3_validation.csv",
          "test": "synthetic_sae_v3_test.csv"}
WINDOW_LEN, STEP, MAX_MIN, FIRST_ELIGIBLE_MIN = 72, 5, 2160, 360
V2_TEST_EVENT_PATIENTS = 68          # V2 fact, used only for selection criterion 4

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def runs(pn, t):
    """New run at every patient change or time gap; position of each row inside its run."""
    new_patient = np.r_[True, pn[1:] != pn[:-1]]
    continues = np.r_[False, (t[1:] - t[:-1]) == STEP]
    new_run = new_patient | ~continues
    idx = np.arange(len(t))
    start = np.maximum.accumulate(np.where(new_run, idx, 0))
    return new_patient, idx - start


def all_equals_union():
    parts = [RAW / f for f in SPLITS.values()]
    with open(RAW / "synthetic_sae_v3_all.csv", "rb") as fa:
        header = fa.readline()
        for p in parts:
            with open(p, "rb") as fp:
                if fp.readline() != header:
                    return False
                for line in fp:
                    if fa.readline() != line:
                        return False
        return fa.readline() == b""


def main():
    t0 = time.time()
    counts = pd.read_csv(META / "counts_v3.csv").set_index("split")
    audit = pd.read_csv(META / "audit_v3.csv")
    audit["pn"] = audit["patient_id"].str.slice(2).astype(int)
    audit_split = dict(zip(audit["pn"], audit["dataset_split"]))
    sets, event_windows = {}, {}
    table = []

    for split, fname in SPLITS.items():
        print(f"\n--- {split} ---")
        df = pd.read_csv(RAW / fname, usecols=["patient_id", "minutes_since_sepsis",
                                                "target_sae_6h", "target_sae_12h", "target_sae_24h"])
        pn = df["patient_id"].str.slice(2).astype(np.int64).to_numpy()
        t = df["minutes_since_sepsis"].to_numpy(np.int64)
        new_patient, pos = runs(pn, t)
        n_pat = len(np.unique(pn))
        sets[split] = set(np.unique(pn).tolist())

        check(f"{split}: rows sorted by patient id", bool(np.all(np.diff(pn) >= 0)))
        check(f"{split}: each patient is one contiguous block", int(new_patient.sum()) == n_pat,
              f"{int(new_patient.sum()):,} blocks, {n_pat:,} patients")
        check(f"{split}: first reading of every patient is at minute 5", bool(np.all(t[new_patient] == STEP)))
        steps = np.diff(t)[~new_patient[1:]]
        check(f"{split}: every step inside a patient is exactly 5 minutes (no gaps, repeats, reversals)",
              bool(np.all(steps == STEP)), f"{int((steps != STEP).sum())} bad steps")
        check(f"{split}: all minutes are multiples of 5 and at most {MAX_MIN}",
              bool(np.all(t % STEP == 0) and t.max() <= MAX_MIN), f"max minute {t.max()}")
        dup = int(pd.Series(pn * 100000 + t).duplicated().sum())
        check(f"{split}: no duplicate (patient, minute) pairs", dup == 0, f"{dup} duplicates")

        cnt = np.diff(np.r_[np.nonzero(new_patient)[0], len(t)])
        print(f"rows per patient: min {cnt.min()}, median {int(np.median(cnt))}, max {cnt.max()}; "
              f"duration (h): median {np.median(cnt) * 5 / 60:.1f}, max {cnt.max() * 5 / 60:.1f}")

        ends = pos >= WINDOW_LEN - 1
        n_win = int(ends.sum())
        check(f"{split}: windows from run logic equal rows with minute >= {FIRST_ELIGIBLE_MIN}",
              n_win == int((t >= FIRST_ELIGIBLE_MIN).sum()), f"{n_win:,}")
        y = {h: df[f"target_sae_{h}h"].to_numpy()[ends] for h in (6, 12, 24)}
        c = counts.loc[split]
        check(f"{split}: eligible windows equal counts_v3.csv", n_win == int(c["eligible_windows"]),
              f"{n_win:,} vs {int(c['eligible_windows']):,}")
        for h in (6, 12, 24):
            check(f"{split}: positive {h} h windows equal counts_v3.csv", int(y[h].sum()) == int(c[f"pos_windows_{h}h"]),
                  f"{int(y[h].sum()):,} vs {int(c[f'pos_windows_{h}h']):,}")
        prev = y[12].mean()
        check(f"{split}: 12 h window prevalence equals counts_v3.csv", abs(prev - float(c["prevalence_12h"])) < 2e-4,
              f"{prev:.4f}")
        elig_pat = len(np.unique(pn[ends]))
        pos_pat = len(np.unique(pn[ends][y[12] == 1]))
        check(f"{split}: patients with at least one eligible window equal counts_v3.csv",
              elig_pat == int(c["patients_eligible_for_training"]), f"{elig_pat:,}")
        check(f"{split}: patients with a positive 12 h window equal counts_v3.csv",
              pos_pat == int(c["patients_with_positive_window_12h"]), f"{pos_pat:,}")
        event_windows[split] = pos_pat
        table.append((split, len(t), n_pat, n_win, int(y[12].sum()), round(prev, 4), pos_pat))
        del df

    print("\n--- across splits and files ---")
    s = list(sets)
    overlap = {f"{a}&{b}": len(sets[a] & sets[b]) for i, a in enumerate(s) for b in s[i + 1:]}
    check("no patient appears in two splits", all(v == 0 for v in overlap.values()), str(overlap))
    live_ids = set(range(10007, 10013))
    check("replay patients PT10007-PT10012 are in no split", all(not (live_ids & v) for v in sets.values()))
    wrong = sum(1 for sp, ids in sets.items() for i in ids if audit_split.get(i) != sp)
    check("audit dataset_split agrees with the file each patient is in", wrong == 0, f"{wrong} disagreements")
    gen = audit[audit["dataset_split"].isin(SPLITS)].groupby("dataset_split").size()
    check("audit patients per split equal patients_generated in counts_v3.csv",
          all(int(gen[sp]) == int(counts.loc[sp, "patients_generated"]) for sp in SPLITS), str(gen.to_dict()))
    check("synthetic_sae_v3_all.csv equals train + validation + test, byte for byte", all_equals_union())

    print("\nSummary table (windows = eligible 72-row windows; 12 h target)")
    print(pd.DataFrame(table, columns=["split", "rows", "patients", "windows", "positive_12h", "prevalence_12h",
                                       "patients_with_positive_window"]).to_string(index=False))
    ev = audit[audit["dataset_split"].isin(SPLITS)].groupby("dataset_split")["event_indicator"].sum()
    print("\nSAE event patients per split (audit, includes early-onset patients with no window):", ev.to_dict())
    check(f"selection criterion 4: test event patients with a positive window >= V2's {V2_TEST_EVENT_PATIENTS}",
          event_windows["test"] >= V2_TEST_EVENT_PATIENTS, f"V3 test {event_windows['test']}")

    print(f"\nSUMMARY: {sum(results)} of {len(results)} checks passed ({time.time() - t0:.0f} s)")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()