"""
scripts/09_features_preprocess.py - V3-4: build the three pre-defined tabular feature sets, prove batch == live feature code,
fit the preprocessor on TRAINING data only and save it as JSON (artifacts/preprocessor_v3.json).
Reads train (fit + checks) and validation (equality and shape checks only; nothing is scored). The test split is not opened.
Run from the project root:  python scripts/09_features_preprocess.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml import data as D  # noqa: E402
from ml import features as F  # noqa: E402
from ml.preprocess import Preprocessor  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT, ART = ROOT / "reports" / "audit", ROOT / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)
ART.mkdir(parents=True, exist_ok=True)
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def batch_vs_live(a, n, seed):
    eng, m72 = F.engineered_for_endpoints(a.X, a.ends), F.window_mean_for_endpoints(a.X, a.ends)
    idx = np.random.default_rng(seed).choice(len(a.ends), n, replace=False)
    d_eng = d_mean = d_map = 0.0
    for i in idx:
        w = D.get_window(a.X, a.ends[i])
        d_eng = max(d_eng, float(np.max(np.abs(eng[i] - F.engineered_from_window(w)) / (1e-3 + np.abs(eng[i])))))
        d_mean = max(d_mean, float(np.max(np.abs(m72[i] - F.window_mean_from_window(w)) / (1e-3 + np.abs(m72[i])))))
        d_map = max(d_map, abs(D.window_map_change(w[:, D.MAP_INDEX]) - float(a.map_change[i])))
    return d_eng, d_mean, d_map, eng


def main():
    t0 = time.time()
    print("Reads train (fit and checks) and validation (shape and equality checks only). The test split is not opened.\n")
    print("--- train ---")
    df = D.load_csv(RAW / "synthetic_sae_v3_train.csv")
    a = D.to_arrays(df)
    d_eng, d_mean, d_map, eng = batch_vs_live(a, 2000, 0)
    check("batch engineered features equal the live (single-window) code on 2,000 random train windows", d_eng < 1e-4, f"max relative difference {d_eng:.1e}")
    check("batch 6-hour means equal the live code on the same windows", d_mean < 1e-4, f"max relative difference {d_mean:.1e}")
    check("endpoint MAP change equals the live code (map[-1] - map[-13])", d_map < 1e-3, f"max difference {d_map:.1e}")
    sets = F.tabular_sets(a.X, a.ends, a.map_change)
    for k, M in sets.items():
        check(f"train {k}: {len(a.ends):,} windows x {len(F.FEATURE_SETS[k])} columns, all finite, float32",
              M.shape == (len(a.ends), len(F.FEATURE_SETS[k])) and bool(np.isfinite(M).all()) and M.dtype == np.float32, str(M.shape))
    pre = Preprocessor().fit(a.X, a.map_change, eng)
    pre.save(ART / "preprocessor_v3.json")
    check("preprocessor was fitted on exactly the training rows and windows", pre.n_rows == len(df) and pre.n_windows == len(a.ends),
          f"{pre.n_rows:,} rows, {pre.n_windows:,} windows")
    p2 = Preprocessor.load(ART / "preprocessor_v3.json")
    check("saved JSON reloads and gives identical transforms", np.allclose(p2.transform_tabular(sets["extended40"][:500], "extended40"),
                                                                            pre.transform_tabular(sets["extended40"][:500], "extended40")))
    Z = pre.transform_tabular(sets["mean72_55"], "mean72_55")
    nb = [i for i in range(27) if D.SEQ_COLS[i] not in ("sex_male", "mechanical_ventilation", "vasopressor_exposure")]
    check("train standardisation: non-binary latest-value columns have mean 0 and SD 1 over windows' rows basis (within 0.15, windows vs rows)",
          bool(np.all(np.abs(Z[:, nb].mean(axis=0)) < 0.15) and np.all(np.abs(Z[:, nb].std(axis=0) - 1) < 0.15)),
          f"max |mean| {np.abs(Z[:, nb].mean(axis=0)).max():.3f}, SD range {Z[:, nb].std(axis=0).min():.2f}-{Z[:, nb].std(axis=0).max():.2f}")
    stats = pd.DataFrame({"feature": D.SEQ_COLS, "train_row_mean": pre.seq_mean, "train_row_std": pre.seq_std})
    stats = pd.concat([stats, pd.DataFrame({"feature": ["map_change_1h"] + F.ENGINEERED_COLS, "train_row_mean": [pre.mc_mean] + list(pre.eng_mean),
                                            "train_row_std": [pre.mc_std] + list(pre.eng_std)})], ignore_index=True)
    stats.round(5).to_csv(OUT / "09_preprocessor_stats.csv", index=False)
    rows = [dict(feature_set=k, columns=len(v), first=v[0], last=v[-1], windows_train=len(a.ends)) for k, v in F.FEATURE_SETS.items()]
    pd.DataFrame(rows).to_csv(OUT / "09_feature_sets.csv", index=False)
    pd.DataFrame({"feature_set": [k for k, v in F.FEATURE_SETS.items() for _ in v], "position": [i for v in F.FEATURE_SETS.values() for i in range(len(v))],
                  "feature": [n for v in F.FEATURE_SETS.values() for n in v]}).to_csv(OUT / "09_feature_set_columns.csv", index=False)
    del df, a, sets, eng, Z

    print("\n--- validation (shape and equality checks only) ---")
    dv = D.load_csv(RAW / "synthetic_sae_v3_validation.csv")
    av = D.to_arrays(dv)
    d_eng, d_mean, d_map, engv = batch_vs_live(av, 2000, 1)
    check("validation: batch features equal the live code on 2,000 random windows", max(d_eng, d_mean) < 1e-4 and d_map < 1e-3,
          f"max relative difference {max(d_eng, d_mean):.1e}")
    sv = F.tabular_sets(av.X, av.ends, av.map_change)
    check("validation: all three sets finite and correctly shaped",
          all(bool(np.isfinite(M).all()) and M.shape[1] == len(F.FEATURE_SETS[k]) for k, M in sv.items()), f"{len(av.ends):,} windows")
    Zv = pre.transform_seq(av.X)
    print(f"validation rows standardised with TRAIN statistics: largest |mean| {np.abs(Zv[:, nb].mean(axis=0)).max():.3f}, "
          f"SD range {Zv[:, nb].std(axis=0).min():.2f}-{Zv[:, nb].std(axis=0).max():.2f} (small values = no distribution shift)")
    print("\nFeature sets defined (columns per set):")
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(checks, columns=["check", "passed", "detail"]).to_csv(OUT / "09_checks.csv", index=False)
    ok = sum(c[1] for c in checks)
    print(f"\nSaved artifacts/preprocessor_v3.json and tables in reports/audit")
    print(f"\nSUMMARY: {ok} of {len(checks)} checks passed ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok == len(checks) else 1)


if __name__ == "__main__":
    main()