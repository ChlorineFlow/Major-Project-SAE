"""
ml/tracking.py - one evidence folder per training run (V3).

runs/<model>-<featureset>-<timestamp>/ holds config.json (hyperparameters, seed, git commit and whether code was uncommitted, library
versions, preprocessor hash), metrics.json, predictions_<split>.npz and four figures per split (precision-recall, ROC, calibration, score
histogram); one row per split is appended to reports/experiment_results.csv at finish().
Guard: the TEST split cannot be logged unless allow_test=True, which only the frozen single test evaluation may use.
Commit your code BEFORE a run so config.json records a clean commit. predictions/*.npz stay local (git-ignored).
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml import evaluate as E  # noqa: E402

SPLITS = ("train", "validation", "test")
MASTER_COLUMNS = ["run_id", "model", "featureset", "seed", "split", "n_windows", "n_positive", "prevalence", "AP", "AP_lo", "AP_hi",
                  "AP_lift", "AUROC", "AUROC_lo", "AUROC_hi", "Brier", "git_commit", "code_dirty", "started", "notes"]


def _versions():
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pandas", "sklearn", "xgboost", "torch", "matplotlib"):
        try:
            v[name] = __import__(name).__version__
        except Exception:
            v[name] = "not installed"
    return v


def _sha256(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "none"


class Run:
    def __init__(self, model, featureset, hyperparameters, seed, root=E.ROOT, notes=""):
        self.root, self.model, self.featureset, self.seed, self.notes = Path(root), model, featureset, seed, notes
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")
        self.run_id = f"{model}-{featureset}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.dir = self.root / "runs" / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        commit, changed = E.code_state(self.root)
        self.commit, self.dirty = commit, changed
        self.config = dict(run_id=self.run_id, model=model, featureset=featureset, seed=seed, hyperparameters=hyperparameters,
                           git_commit=commit, code_dirty=bool(changed), code_changes=changed[:10], started=self.started,
                           preprocessor_sha256=_sha256(self.root / "artifacts" / "preprocessor_v3.json"), versions=_versions(), notes=notes)
        (self.dir / "config.json").write_text(json.dumps(self.config, indent=1), encoding="utf-8")
        self.metrics, self.draws = {}, {}
        if changed:
            print(f"WARNING: code has uncommitted changes {changed[:3]}; commit before the run so the record is clean.", file=sys.stderr)

    def log_split(self, split, y, p, pn, t=None, allow_test=False, n_boot=E.N_BOOT):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if split == "test" and not allow_test:
            raise ValueError("the test split is frozen: only the single frozen evaluation may log it (allow_test=True)")
        y, p, pn = np.asarray(y), np.asarray(p, dtype=float), np.asarray(pn)
        codes = E.patient_codes(pn)
        n_p = int(codes.max()) + 1
        if n_p not in self.draws:
            self.draws[n_p] = E.bootstrap_draws(n_p, n_boot)
        m = E.metrics(y, p)
        m["AP_lo"], m["AP_hi"] = E.ci(E.bootstrap_ap(y, p, codes, self.draws[n_p]))
        m["AUROC_lo"], m["AUROC_hi"] = E.ci(E.bootstrap_auroc(y, p, codes, self.draws[n_p]))
        m["n_patients"], m["n_boot"] = n_p, n_boot
        self.metrics[split] = m
        np.savez_compressed(self.dir / f"predictions_{split}.npz", y=y.astype(np.int8), p=p.astype(np.float32), pn=pn.astype(np.int32),
                            t=(np.asarray(t, dtype=np.int32) if t is not None else np.zeros(0, np.int32)))
        self._figures(split, y, p, m)
        (self.dir / "metrics.json").write_text(json.dumps(self.metrics, indent=1), encoding="utf-8")
        return m

    def _figures(self, split, y, p, m):
        pr, rc, _ = precision_recall_curve(y, p)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(rc, pr, label=f"AP {m['AP']:.3f}")
        ax.axhline(m["prevalence"], color="k", ls="--", lw=1, label=f"prevalence {m['prevalence']:.3f}")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_title(f"{self.run_id}\n{split}: precision-recall", fontsize=8)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.dir / f"{split}_pr_curve.png", dpi=110)
        plt.close(fig)
        fpr, tpr, _ = roc_curve(y, p)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"AUROC {m['AUROC']:.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_title(f"{self.run_id}\n{split}: ROC", fontsize=8)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.dir / f"{split}_roc_curve.png", dpi=110)
        plt.close(fig)
        cal = E.calibration_table(y, p)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(cal["mean_predicted"], cal["observed_rate"], marker="o")
        top = max(cal["mean_predicted"].max(), cal["observed_rate"].max()) * 1.05
        ax.plot([0, top], [0, top], "k--", lw=1)
        ax.set_xlabel("mean predicted score (decile)")
        ax.set_ylabel("observed positive rate")
        ax.set_title(f"{self.run_id}\n{split}: calibration (Brier {m['Brier']:.4f})", fontsize=8)
        fig.tight_layout()
        fig.savefig(self.dir / f"{split}_calibration.png", dpi=110)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(5, 4))
        bins = np.linspace(float(p.min()), float(p.max()), 40)
        ax.hist(p[y == 0], bins=bins, alpha=0.5, density=True, label="no SAE in horizon")
        ax.hist(p[y == 1], bins=bins, alpha=0.5, density=True, label="SAE in horizon")
        ax.set_xlabel("score")
        ax.set_title(f"{self.run_id}\n{split}: score distribution", fontsize=8)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.dir / f"{split}_score_hist.png", dpi=110)
        plt.close(fig)

    def finish(self, extra_config=None):
        if extra_config:
            self.config.update(extra_config)
            (self.dir / "config.json").write_text(json.dumps(self.config, indent=1), encoding="utf-8")
        master = self.root / "reports" / "experiment_results.csv"
        master.parent.mkdir(parents=True, exist_ok=True)
        rows = [dict(run_id=self.run_id, model=self.model, featureset=self.featureset, seed=self.seed, split=s, git_commit=self.commit,
                     code_dirty=bool(self.dirty), started=self.started, notes=self.notes, **{k: m[k] for k in MASTER_COLUMNS if k in m})
                for s, m in self.metrics.items()]
        pd.DataFrame(rows, columns=MASTER_COLUMNS).round(5).to_csv(master, mode="a", header=not master.exists(), index=False)
        return master