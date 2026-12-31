"""
scripts/08_data_module_check.py - V3-4 gate evidence: ml/data.py reproduces the audited window counts on every split and on
the replay files. Structural only: counts, shapes, run integrity and MAP change. No model, no scoring of any split.
Run from the project root:  python scripts/08_data_module_check.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml import data as D  # noqa: E402

RAW, LIVE, META = ROOT / "data" / "raw", ROOT / "data" / "live", ROOT / "data" / "metadata"
OUT = ROOT / "reports" / "audit"
OUT.mkdir(parents=True, exist_ok=True)
checks, rows = [], []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def main():
    t0 = time.time()
    counts = pd.read_csv(META / "counts_v3.csv").set_index("split")
    rng = np.random.default_rng(0)
    for split in ("train", "validation", "test"):
        print(f"\n--- {split} ---")
        df = D.load_csv(RAW / f"synthetic_sae_v3_{split}.csv")
        a = D.to_arrays(df)
        c = counts.loc[split]
        check(f"{split}: windows from ml.data equal counts_v3.csv", len(a.ends) == int(c["eligible_windows"]), f"{len(a.ends):,}")
        for j, h in enumerate((6, 12, 24)):
            check(f"{split}: positive {h} h windows equal counts_v3.csv", int(a.Y[:, j].sum()) == int(c[f"pos_windows_{h}h"]), f"{int(a.Y[:, j].sum()):,}")
        check(f"{split}: patients with at least one window equal counts_v3.csv", len(np.unique(a.pn)) == int(c["patients_eligible_for_training"]),
              f"{len(np.unique(a.pn)):,}")
        check(f"{split}: earliest endpoint is minute 360 and MAP change is finite at every endpoint",
              int(a.t.min()) == D.FIRST_ENDPOINT_MIN and bool(np.isfinite(a.map_change).all()), f"min minute {int(a.t.min())}")
        s = rng.choice(len(a.ends), 20000, replace=False)
        pn_all, t_all = df["pn"].to_numpy(), df[D.TIME_COL].to_numpy()
        ok = all(len(np.unique(pn_all[e - 71:e + 1])) == 1 and t_all[e] - t_all[e - 71] == 355 for e in a.ends[s])
        check(f"{split}: 20,000 random windows hold 72 readings of one patient with exactly 5-minute steps", ok)
        pandas_mc = (df["map_mmhg"] - df.groupby(D.run_ids(df))["map_mmhg"].shift(12)).to_numpy()[a.ends]
        check(f"{split}: MAP change equals the independent pandas shift(12) computation",
              bool(np.allclose(pandas_mc, a.map_change, atol=1e-4)), f"max difference {np.abs(pandas_mc - a.map_change).max():.1e}")
        rows.append(dict(split=split, rows=len(df), windows=len(a.ends), pos_6h=int(a.Y[:, 0].sum()), pos_12h=int(a.Y[:, 1].sum()),
                         pos_24h=int(a.Y[:, 2].sum()), map_change_mean=round(float(a.map_change.mean()), 3),
                         map_change_sd=round(float(a.map_change.std()), 3), map_change_p1=round(float(np.percentile(a.map_change, 1)), 2),
                         map_change_p99=round(float(np.percentile(a.map_change, 99)), 2), X_mb=round(a.X.nbytes / 1e6, 1)))
        del df, a

    print("\n--- replay files ---")
    for i in range(10007, 10013):
        df = D.load_csv(LIVE / f"synthetic_live_PT{i}.csv")
        a = D.to_arrays(df)
        pandas_mc = (df["map_mmhg"] - df["map_mmhg"].shift(12)).to_numpy()[a.ends]
        check(f"live PT{i}: 361 windows from minute 360 to 2160, no targets, MAP change equals pandas shift(12)",
              len(a.ends) == 361 and int(a.t.min()) == 360 and int(a.t.max()) == 2160 and a.Y is None and np.allclose(pandas_mc, a.map_change, atol=1e-4))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "08_endpoint_summary.csv", index=False)
    print("\nEndpoint arrays produced by ml/data.py")
    print(res.to_string(index=False))
    ok = sum(c[1] for c in checks)
    print(f"\nSUMMARY: {ok} of {len(checks)} checks passed ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok == len(checks) else 1)


if __name__ == "__main__":
    main()