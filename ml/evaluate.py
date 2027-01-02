"""
ml/evaluate.py - metrics, tie-aware patient-level bootstrap and git helpers (V3). One tested implementation for every comparison.

Primary metric: average precision (AP). Windows of one patient are not independent, so every interval resamples WHOLE PATIENTS.
The fast bootstrap treats tied scores as one threshold (same as scikit-learn); a V2 version that did not was wrong for tree models.
Paired differences use the SAME patient draws for both models.
"""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
N_BOOT, SEED = 1000, 2026


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    prev = float(y.mean())
    ap = float(average_precision_score(y, p))
    return dict(AP=ap, AUROC=float(roc_auc_score(y, p)), Brier=float(brier_score_loss(y, p)), prevalence=prev,
                AP_lift=ap / prev if prev > 0 else float("nan"), n_windows=int(len(y)), n_positive=int(y.sum()))


def patient_codes(pn):
    return pd.factorize(np.asarray(pn))[0]


def bootstrap_draws(n_patients, n_boot=N_BOOT, seed=SEED):
    """(n_boot, n_patients) integer counts: how many times each patient is drawn in each bootstrap sample."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients) for _ in range(n_boot)])


def prepare(y, p, codes):
    o = np.argsort(-np.asarray(p, dtype=float), kind="stable")
    ps = np.asarray(p, dtype=float)[o]
    group_end = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])      # last window of every distinct score
    return np.asarray(y)[o].astype(float), np.asarray(codes)[o], group_end


def weighted_ap(prep, counts):
    ys, cs, ge = prep
    w = counts[cs]
    wy = w * ys
    cw, cwy = np.cumsum(w)[ge], np.cumsum(wy)[ge]
    tp = np.diff(cwy, prepend=0.0)
    return float((tp * cwy / np.maximum(cw, 1)).sum() / cwy[-1])


def weighted_auroc(prep, counts):
    ys, cs, ge = prep
    w = counts[cs]
    wy = w * ys
    cpos, cneg = np.cumsum(wy)[ge], np.cumsum(w - wy)[ge]
    pos_g, neg_g = np.diff(cpos, prepend=0.0), np.diff(cneg, prepend=0.0)
    below = cneg[-1] - cneg
    return float((pos_g * (below + 0.5 * neg_g)).sum() / (cpos[-1] * cneg[-1]))


def bootstrap_ap(y, p, codes, draws):
    prep = prepare(y, p, codes)
    return np.array([weighted_ap(prep, d) for d in draws])


def bootstrap_auroc(y, p, codes, draws):
    prep = prepare(y, p, codes)
    return np.array([weighted_auroc(prep, d) for d in draws])


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(lo), float(hi)


def paired_difference(y, p_a, p_b, codes, draws):
    """AP(a) - AP(b) with a paired patient-level 95% interval (same draws for both models)."""
    ba, bb = bootstrap_ap(y, p_a, codes, draws), bootstrap_ap(y, p_b, codes, draws)
    lo, hi = ci(ba - bb)
    d = float(average_precision_score(y, p_a) - average_precision_score(y, p_b))
    return dict(diff=d, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0))


def calibration_table(y, p, bins=10):
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    return df.groupby("bin").agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"), windows=("y", "size")).reset_index()


def _git(*args, cwd=ROOT):
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def code_state(root=ROOT):
    """(short commit, list of changed code files). reports/ and runs/ are outputs and do not count as code changes."""
    commit = _git("rev-parse", "--short", "HEAD", cwd=root)
    if commit is None:
        return "unknown", ["not a git repository"]
    changed = _git("status", "--porcelain", "--", ".", ":(exclude)reports", ":(exclude)runs", cwd=root) or ""
    return commit, [line.strip() for line in changed.splitlines()]