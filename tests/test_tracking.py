"""tests/test_tracking.py - metrics, tie-aware patient bootstrap and the run tracker."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from ml import evaluate as E
from ml.tracking import MASTER_COLUMNS, Run


def toy(n_pat=40, per=30, seed=0, ties=True):
    rng = np.random.default_rng(seed)
    pn = np.repeat(np.arange(n_pat), per)
    y = (rng.random(len(pn)) < 0.2).astype(int)
    p = np.round(rng.random(len(pn)) * 0.5 + 0.4 * y, 1 if ties else 6)      # rounding creates many tied scores
    return y, p, pn


def test_metrics_known_cases():
    y = np.array([0, 0, 1, 1])
    m = E.metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["AP"] == 1.0 and m["AUROC"] == 1.0 and m["prevalence"] == 0.5 and m["AP_lift"] == 2.0
    m = E.metrics(y, np.array([0.5, 0.5, 0.5, 0.5]))
    assert m["AP"] == pytest.approx(0.5) and m["AUROC"] == 0.5
    assert E.metrics(y, np.array([0.0, 0.0, 1.0, 1.0]))["Brier"] == 0.0


def test_fast_bootstrap_matches_sklearn_including_tied_scores():
    y, p, pn = toy(ties=True)
    codes = E.patient_codes(pn)
    prep = E.prepare(y, p, codes)
    ones = np.ones(codes.max() + 1)
    assert E.weighted_ap(prep, ones) == pytest.approx(average_precision_score(y, p), abs=1e-12)
    assert E.weighted_auroc(prep, ones) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    counts = np.random.default_rng(3).integers(0, 4, codes.max() + 1)         # integer weights = replicated patients
    idx = np.repeat(np.arange(len(y)), counts[codes])
    assert E.weighted_ap(prep, counts) == pytest.approx(average_precision_score(y[idx], p[idx]), abs=1e-12)
    assert E.weighted_auroc(prep, counts) == pytest.approx(roc_auc_score(y[idx], p[idx]), abs=1e-12)


def test_draws_reproducible_and_paired_difference_of_identical_models_is_zero():
    d1, d2 = E.bootstrap_draws(30, 50, 7), E.bootstrap_draws(30, 50, 7)
    assert np.array_equal(d1, d2) and d1.shape == (50, 30) and (d1.sum(axis=1) == 30).all()
    assert not np.array_equal(d1, E.bootstrap_draws(30, 50, 8))
    y, p, pn = toy()
    r = E.paired_difference(y, p, p, E.patient_codes(pn), E.bootstrap_draws(40, 200, 1))
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0 and not r["excludes_zero"]
    better = np.clip(p + 0.3 * y, 0, 1)
    assert E.paired_difference(y, better, p, E.patient_codes(pn), E.bootstrap_draws(40, 200, 1))["excludes_zero"]


def test_run_creates_evidence_and_blocks_the_test_split(tmp_path):
    y, p, pn = toy(ties=False)
    run = Run("toymodel", "baseline28", {"C": 1.0}, seed=17, root=tmp_path)
    m = run.log_split("validation", y, p, pn, t=np.arange(len(y)), n_boot=50)
    assert m["AP_lo"] <= m["AP"] <= m["AP_hi"] and m["n_patients"] == 40
    with pytest.raises(ValueError):
        run.log_split("test", y, p, pn)
    with pytest.raises(ValueError):
        run.log_split("holdout", y, p, pn)
    master = run.finish()
    for f in ("config.json", "metrics.json", "predictions_validation.npz", "validation_pr_curve.png", "validation_roc_curve.png",
              "validation_calibration.png", "validation_score_hist.png"):
        assert (run.dir / f).exists(), f
    cfg = json.loads((run.dir / "config.json").read_text())
    assert cfg["seed"] == 17 and cfg["hyperparameters"] == {"C": 1.0} and "numpy" in cfg["versions"] and "git_commit" in cfg
    df = pd.read_csv(master)
    assert list(df.columns) == MASTER_COLUMNS and len(df) == 1 and df.loc[0, "split"] == "validation"
    run2 = Run("toymodel", "baseline28", {"C": 1.0}, seed=42, root=tmp_path)
    run2.log_split("test", y, p, pn, allow_test=True, n_boot=20)
    run2.finish()
    assert len(pd.read_csv(master)) == 2


def test_git_state_helper_handles_a_non_repository(tmp_path):
    commit, changed = E.code_state(tmp_path)
    assert commit == "unknown" and changed == ["not a git repository"]