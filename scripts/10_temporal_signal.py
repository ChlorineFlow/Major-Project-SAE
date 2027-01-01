"""
scripts/10_temporal_signal.py - V3-3: does history carry information beyond the latest reading? (logistic regression only)
Pre-registered in docs/FEATURE_SETS.md BEFORE any validation modelling. Fits on TRAIN, evaluates on VALIDATION (12 h target); the test
split is not opened. No tuning: C = 1.0 fixed, scaler from artifacts/preprocessor_v3.json (fitted on training data only).
Sets: latest (28); mean_k only (27 means of the last k readings + MAP change); latest + mean_k (55), k = 6, 12, 24, 48, 72 readings.
Implementation choice made before running: every third training window is used (15 minutes apart; neighbours share 71 of 72 readings).
Decision rule (fixed in advance): history HELPS only if the paired patient-level 95% interval of AP(latest+mean_k) - AP(latest)
excludes zero AND the difference is at least 0.01. All k are reported.
Run from the project root:  python scripts/10_temporal_signal.py
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml import data as D  # noqa: E402
from ml import features as F  # noqa: E402
from ml.preprocess import Preprocessor  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
RAW, ART = ROOT / "data" / "raw", ROOT / "artifacts"
OUT, AUD = ROOT / "reports" / "diagnostics", ROOT / "reports" / "audit"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
KS, N_BOOT, SEED, MIN_GAIN = (6, 12, 24, 48, 72), 1000, 2026, 0.01
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def prep(y, p, codes):
    o = np.argsort(-p, kind="stable")
    ps = p[o]
    group_end = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])       # last window of each distinct score (ties = one threshold)
    return y[o].astype(float), codes[o], group_end


def wap(ys, cs, ge, counts):
    w = counts[cs]
    wy = w * ys
    cw, cwy = np.cumsum(w)[ge], np.cumsum(wy)[ge]
    tp = np.diff(cwy, prepend=0.0)
    return float((tp * cwy / np.maximum(cw, 1)).sum() / cwy[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=3, help="use every n-th training window (default 3)")
    args = ap.parse_args()
    t0 = time.time()
    print(f"Fit on train (every {args.stride}-th window), evaluate on validation. The test split is not opened.\n")
    pre = Preprocessor.load(ART / "preprocessor_v3.json")
    dtr = D.load_csv(RAW / "synthetic_sae_v3_train.csv")
    atr = D.to_arrays(dtr)
    check("preprocessor statistics come from exactly the training rows", pre.n_rows == len(dtr) and pre.n_windows == len(atr.ends),
          f"{pre.n_rows:,} rows")
    sel = np.arange(0, len(atr.ends), args.stride)
    ends_tr, mc_tr, y_tr = atr.ends[sel], atr.map_change[sel], atr.Y[sel, 1]
    cs_tr = F.cumulative_rows(atr.X)
    dva = D.load_csv(RAW / "synthetic_sae_v3_validation.csv")
    ava = D.to_arrays(dva)
    cs_va = F.cumulative_rows(ava.X)
    y_va = ava.Y[:, 1]
    codes = pd.factorize(ava.pn)[0]
    prevalence = float(y_va.mean())
    print(f"train windows used {len(sel):,} of {len(atr.ends):,}; validation windows {len(y_va):,}; validation prevalence {prevalence:.4f}; "
          f"validation patients {codes.max() + 1:,}\n")

    def design(a, ends, mc, cs, kind, k):
        latest = pre.transform_seq(a.X[ends])
        mcz = pre.transform_map_change(mc)[:, None]
        if kind == "latest":
            return np.hstack([latest, mcz])
        means = pre.transform_seq(F.window_mean_for_endpoints(a.X, ends, k, cs=cs))
        return np.hstack([means, mcz]) if kind == "mean" else np.hstack([latest, mcz, means])

    def names(kind, k):
        lat, mn = D.SEQ_COLS + ["map_change_1h"], [f"{c}__mean{k}" for c in D.SEQ_COLS]
        return lat if kind == "latest" else (mn + ["map_change_1h"] if kind == "mean" else lat + mn)

    specs = [("latest", "latest", None)] + [(f"mean{k}_only", "mean", k) for k in KS] + [(f"latest+mean{k}", "both", k) for k in KS]
    rng = np.random.default_rng(SEED)
    draws = np.stack([np.bincount(rng.integers(0, codes.max() + 1, codes.max() + 1), minlength=codes.max() + 1) for _ in range(N_BOOT)])
    res, boot, coefs = {}, {}, []
    for name, kind, k in specs:
        Xtr, Xva = design(atr, ends_tr, mc_tr, cs_tr, kind, k), design(ava, ava.ends, ava.map_change, cs_va, kind, k)
        lr = LogisticRegression(C=1.0, max_iter=500).fit(Xtr, y_tr)
        p = lr.predict_proba(Xva)[:, 1]
        ys, cc, ge = prep(y_va, p, codes)
        boot[name] = np.array([wap(ys, cc, ge, d) for d in draws])
        full = wap(ys, cc, ge, np.ones(codes.max() + 1))
        sk = float(average_precision_score(y_va, p))
        res[name] = dict(set=name, kind=kind, k_readings=k or 0, n_features=Xtr.shape[1], AP=sk, AUROC=float(roc_auc_score(y_va, p)),
                         Brier=float(brier_score_loss(y_va, p)), AP_lo=float(np.percentile(boot[name], 2.5)), AP_hi=float(np.percentile(boot[name], 97.5)),
                         converged=bool(lr.n_iter_[0] < 500), fast_ap_gap=abs(full - sk))
        coefs += [dict(set=name, feature=f, coefficient=float(c)) for f, c in zip(names(kind, k), lr.coef_[0])]
        print(f"{name:16s} features {Xtr.shape[1]:2d}  AP {sk:.4f}  AUROC {res[name]['AUROC']:.4f}  Brier {res[name]['Brier']:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        del Xtr, Xva

    check("fast tie-aware bootstrap AP equals scikit-learn AP on the full validation set (all 11 models)",
          max(r["fast_ap_gap"] for r in res.values()) < 1e-9, f"max gap {max(r['fast_ap_gap'] for r in res.values()):.1e}")
    check("all logistic regressions converged within 500 iterations", all(r["converged"] for r in res.values()))
    tab = pd.DataFrame(res.values())
    tab["prevalence"] = prevalence
    tab["AP_lift"] = tab["AP"] / prevalence
    base = boot["latest"]
    diffs = []
    for name in tab["set"]:
        d = boot[name] - base
        ap_d = res[name]["AP"] - res["latest"]["AP"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        diffs.append(dict(set=name, AP_diff_vs_latest=ap_d, diff_lo=float(lo), diff_hi=float(hi),
                          rule_helps=bool(name.startswith("latest+") and lo > 0 and ap_d >= MIN_GAIN)))
    tab = tab.merge(pd.DataFrame(diffs), on="set")
    tab.round(5).to_csv(OUT / "10_temporal_signal.csv", index=False)
    pd.DataFrame(coefs).round(5).to_csv(OUT / "10_coefficients.csv", index=False)

    show = tab[["set", "n_features", "AP", "AP_lo", "AP_hi", "AP_lift", "AUROC", "Brier", "AP_diff_vs_latest", "diff_lo", "diff_hi"]].round(4)
    print("\nValidation results, 12 h target (AP with patient-level 95% bootstrap interval; difference = paired vs latest)")
    print(show.to_string(index=False))
    print("\nPre-registered decision rule for each k (history helps only if the paired interval excludes 0 AND the gain is at least 0.01)")
    for k in KS:
        r = tab[tab["set"] == f"latest+mean{k}"].iloc[0]
        print(f"  k = {k:2d} readings ({k * 5:3d} min): AP gain {r['AP_diff_vs_latest']:+.4f} [{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}] -> "
              f"{'HELPS' if r['rule_helps'] else 'NO DEMONSTRATED BENEFIT'}")
    ref = pd.read_csv(AUD / "05_shortcut_baselines.csv")
    ref = ref[(ref["target"] == "12h") & (ref["available_prospectively"] == "yes")]
    print("\nReference rows (validation, from script 05): constant prevalence "
          f"{prevalence:.3f}; " + "; ".join(f"{r['baseline'][:28]}... AP {r['AP']:.3f}" for _, r in ref.iterrows()))

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(KS))
    for fam, col, lab in (("mean", "tab:orange", "mean of last k only"), ("both", "tab:green", "latest + mean of last k")):
        s = tab[tab["kind"] == fam].sort_values("k_readings")
        ax[0].errorbar(x, s["AP"], yerr=[s["AP"] - s["AP_lo"], s["AP_hi"] - s["AP"]], marker="o", capsize=3, color=col, label=lab)
        if fam == "both":
            both = s
    b = tab[tab["set"] == "latest"].iloc[0]
    ax[0].axhline(b["AP"], color="tab:blue", label="latest reading only")
    ax[0].axhspan(b["AP_lo"], b["AP_hi"], color="tab:blue", alpha=0.12)
    ax[0].axhline(prevalence, color="k", ls="--", lw=1, label="prevalence (no skill)")
    for _, r in ref.iterrows():
        if r["baseline"].startswith(("static", "laboratory")):
            ax[0].axhline(r["AP"], color="gray", ls=":", lw=1)
            ax[0].text(len(KS) - 0.95, r["AP"], r["baseline"].split(":")[0][:14], fontsize=7, color="gray")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"{k}\n({k * 5} min)" for k in KS])
    ax[0].set_xlabel("readings averaged (k)")
    ax[0].set_ylabel("validation AP, 12 h target")
    ax[0].set_title("Logistic regression: latest vs history summaries")
    ax[0].legend(fontsize=8)
    ax[1].errorbar(x, both["AP_diff_vs_latest"], yerr=[both["AP_diff_vs_latest"] - both["diff_lo"], both["diff_hi"] - both["AP_diff_vs_latest"]], marker="o", capsize=3, color="tab:green")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].axhline(MIN_GAIN, color="red", ls="--", lw=1, label="pre-registered minimum gain 0.01")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f"{k}" for k in KS])
    ax[1].set_xlabel("readings averaged (k)")
    ax[1].set_ylabel("AP(latest + mean_k) - AP(latest), paired")
    ax[1].set_title("Paired patient-level difference (95% interval)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "10_temporal_signal.png", dpi=120)
    plt.close(fig)

    pd.DataFrame(checks, columns=["check", "passed", "detail"]).to_csv(OUT / "10_checks.csv", index=False)
    ok = sum(c[1] for c in checks)
    print(f"\nSaved tables and figure to {OUT.relative_to(ROOT)}")
    print(f"\nSUMMARY: {ok} of {len(checks)} checks passed; 11 models fitted ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok == len(checks) else 1)


if __name__ == "__main__":
    main()