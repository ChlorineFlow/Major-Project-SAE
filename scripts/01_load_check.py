"""
scripts/01_load_check.py - V3-2 data audit, group 1
Files, shapes, column names/order, dtypes, memory, missing/infinite values, patient-id blocks, counts.
Run from the project root:  python scripts/01_load_check.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, LIVE, META = ROOT / "data" / "raw", ROOT / "data" / "live", ROOT / "data" / "metadata"

COLS = ["patient_id", "minutes_since_sepsis", "age_years", "sex_male", "comorbidity_count",
        "mechanical_ventilation", "sedation_level_sim_0_3", "vasopressor_exposure",
        "eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power",
        "eeg_alpha_delta_ratio", "eeg_burst_suppression_pct", "eeg_spectral_entropy", "eeg_mean_coherence",
        "ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms",
        "heart_rate_bpm", "sbp_mmhg", "dbp_mmhg", "map_mmhg", "spo2_pct", "respiratory_rate_bpm",
        "temperature_c", "lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl",
        "target_sae_6h", "target_sae_12h", "target_sae_24h"]
INT_COLS = ["minutes_since_sepsis", "age_years", "sex_male", "comorbidity_count", "mechanical_ventilation",
            "sedation_level_sim_0_3", "vasopressor_exposure", "glucose_mg_dl",
            "target_sae_6h", "target_sae_12h", "target_sae_24h"]
SPLITS = {"train": "synthetic_sae_v3_train.csv", "validation": "synthetic_sae_v3_validation.csv",
          "test": "synthetic_sae_v3_test.csv"}

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def main():
    t0 = time.time()
    print(f"Project root: {ROOT}\n")
    raw_files = list(SPLITS.values()) + ["synthetic_sae_v3_all.csv", "laboratory_metadata.csv"]
    live_files = [f"synthetic_live_PT{i}.csv" for i in range(10007, 10013)]
    meta_files = ["audit_v3.csv", "counts_v3.csv", "ranges_v3.csv", "live_answer_key.csv", "simulation_config.json"]
    missing = [str(d / f) for d, fs in ((RAW, raw_files), (LIVE, live_files), (META, meta_files))
               for f in fs if not (d / f).exists()]
    check("all 16 expected data files exist", not missing,
          f"missing: {missing}" if missing else "5 raw + 6 live + 5 metadata")
    if missing:
        sys.exit(1)

    cfg = json.loads((META / "simulation_config.json").read_text())
    blocks = cfg["patient_id_blocks"]
    counts = pd.read_csv(META / "counts_v3.csv").set_index("split")
    audit = pd.read_csv(META / "audit_v3.csv")

    for split, fname in SPLITS.items():
        print(f"\n--- {split}: {fname} ---")
        df = pd.read_csv(RAW / fname)
        print(f"shape {df.shape}, memory {df.memory_usage(deep=True).sum() / 1e6:.0f} MB")
        print(df.dtypes.value_counts().to_string())
        check(f"{split}: 32 columns", df.shape[1] == 32, str(df.shape[1]))
        check(f"{split}: column names and order exactly as documented", list(df.columns) == COLS)
        check(f"{split}: patient_id is text, every other column numeric",
              pd.api.types.is_string_dtype(df["patient_id"]) and all(pd.api.types.is_numeric_dtype(df[c]) for c in COLS[1:]))
        not_int = [c for c in INT_COLS if not pd.api.types.is_integer_dtype(df[c])]
        check(f"{split}: flag/count/target/minute columns are integer dtype", not not_int, f"not integer: {not_int}")
        bad = sum(int((~np.isfinite(df[c].to_numpy(dtype=float))).sum()) for c in COLS[1:])
        check(f"{split}: no missing or infinite values", bad == 0, f"{bad} bad cells")

        ids = df["patient_id"].str.extract(r"^PT(\d+)$")[0]
        check(f"{split}: every patient_id looks like PT<number>", ids.notna().all())
        pn = ids.astype(int)
        lo, hi = blocks[split]
        check(f"{split}: patient ids inside the documented block PT{lo}-PT{hi}", pn.min() >= lo and pn.max() <= hi,
              f"found PT{pn.min()}-PT{pn.max()}")
        n_pat = pn.nunique()
        want_rows, want_pat = int(counts.loc[split, "exported_rows"]), int(counts.loc[split, "patients_with_exported_rows"])
        check(f"{split}: row count equals counts_v3.csv", len(df) == want_rows, f"{len(df):,} vs {want_rows:,}")
        check(f"{split}: patients with rows equals counts_v3.csv", n_pat == want_pat, f"{n_pat:,} vs {want_pat:,}")
        a = audit[audit["dataset_split"] == split]
        check(f"{split}: audit n_exported_rows adds up to the row count", int(a["n_exported_rows"].sum()) == len(df))
        check(f"{split}: audit patients with rows are exactly the CSV patients",
              set(a.loc[a["n_exported_rows"] > 0, "patient_id"]) == set(df["patient_id"].unique()))
        del df

    print("\n--- replay (live) files ---")
    for i in range(10007, 10013):
        d = pd.read_csv(LIVE / f"synthetic_live_PT{i}.csv")
        ok = (list(d.columns) == COLS[:29] and len(d) == 432 and d["patient_id"].nunique() == 1
              and d["patient_id"].iloc[0] == f"PT{i}" and not any(c.startswith("target_") for c in d.columns))
        check(f"live PT{i}: 29 columns, 432 rows, one patient, no target columns", ok)

    print("\n--- metadata ---")
    check("audit has one row per generated patient plus the 6 live patients",
          len(audit) == int(counts.loc["all_modelling", "patients_generated"]) + 6, f"{len(audit):,} rows")
    check("audit patient ids are unique", audit["patient_id"].is_unique)
    lab = pd.read_csv(RAW / "laboratory_metadata.csv", nrows=5)
    check("laboratory_metadata.csv has the documented columns",
          list(lab.columns) == ["patient_id", "dataset_split", "lab_name", "sample_index", "sample_minute",
                                "result_available_minute", "value", "unit"])

    print(f"\nSUMMARY: {sum(results)} of {len(results)} checks passed ({time.time() - t0:.0f} s)")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()