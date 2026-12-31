"""
ml/preprocess.py - train-only standardisation, saved as JSON (V3).
Statistics come from TRAINING rows/windows only and are applied unchanged to validation, test and live data.
Binary flags are left as 0/1; a column with (almost) zero spread gets std 1 instead of dividing by zero.
Separate statistics: the 27 sequence columns (over all training rows), the endpoint MAP change, the 12 engineered features.
"""
import json
from pathlib import Path

import numpy as np

from ml import data as D
from ml import features as F

BINARY_COLS = ["sex_male", "mechanical_ventilation", "vasopressor_exposure"]
_BIN_IDX = [D.SEQ_COLS.index(c) for c in BINARY_COLS]


def _stats(a):
    a = np.asarray(a, dtype=np.float64)
    m, s = a.mean(axis=0), a.std(axis=0)
    return m, np.where(s < 1e-8, 1.0, s)


class Preprocessor:
    def __init__(self):
        self.fitted = False

    def fit(self, X_rows, map_change, engineered):
        self.seq_mean, self.seq_std = _stats(X_rows)
        self.seq_mean[_BIN_IDX], self.seq_std[_BIN_IDX] = 0.0, 1.0
        m, s = _stats(np.asarray(map_change).reshape(-1, 1))
        self.mc_mean, self.mc_std = float(m[0]), float(s[0])
        self.eng_mean, self.eng_std = _stats(engineered)
        self.n_rows, self.n_windows = int(len(X_rows)), int(len(map_change))
        self.fitted = True
        return self

    def transform_seq(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.seq_mean) / self.seq_std).astype(np.float32)

    def transform_map_change(self, mc):
        return ((np.asarray(mc, dtype=np.float64) - self.mc_mean) / self.mc_std).astype(np.float32)

    def transform_eng(self, e):
        return ((np.asarray(e, dtype=np.float64) - self.eng_mean) / self.eng_std).astype(np.float32)

    def transform_tabular(self, M, kind):
        """M columns are in the order of features.FEATURE_SETS[kind]."""
        M = np.asarray(M, dtype=np.float64)
        if M.shape[1] != len(F.FEATURE_SETS[kind]):
            raise ValueError(f"{kind} expects {len(F.FEATURE_SETS[kind])} columns, got {M.shape[1]}")
        out = np.empty_like(M)
        out[:, :27] = (M[:, :27] - self.seq_mean) / self.seq_std
        out[:, 27] = (M[:, 27] - self.mc_mean) / self.mc_std
        if kind == "extended40":
            out[:, 28:] = (M[:, 28:] - self.eng_mean) / self.eng_std
        elif kind == "mean72_55":
            out[:, 28:] = (M[:, 28:] - self.seq_mean) / self.seq_std
        return out.astype(np.float32)

    def save(self, path):
        d = {"seq_cols": D.SEQ_COLS, "engineered_cols": F.ENGINEERED_COLS, "binary_cols": BINARY_COLS,
             "seq_mean": self.seq_mean.tolist(), "seq_std": self.seq_std.tolist(), "map_change_mean": self.mc_mean,
             "map_change_std": self.mc_std, "eng_mean": self.eng_mean.tolist(), "eng_std": self.eng_std.tolist(),
             "fitted_on": {"rows": self.n_rows, "windows": self.n_windows, "note": "training patients only"}}
        Path(path).write_text(json.dumps(d, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["seq_cols"] != D.SEQ_COLS or d["engineered_cols"] != F.ENGINEERED_COLS:
            raise ValueError("saved feature order does not match the code")
        p = cls()
        p.seq_mean, p.seq_std = np.array(d["seq_mean"]), np.array(d["seq_std"])
        p.mc_mean, p.mc_std = d["map_change_mean"], d["map_change_std"]
        p.eng_mean, p.eng_std = np.array(d["eng_mean"]), np.array(d["eng_std"])
        p.n_rows, p.n_windows, p.fitted = d["fitted_on"]["rows"], d["fitted_on"]["windows"], True
        return p