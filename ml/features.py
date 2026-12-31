"""
ml/features.py - causal features from visible history (V3). ONE implementation for batch (training) and live scoring.

Every feature at an endpoint uses only readings up to and including that endpoint (tests prove it).
  12 engineered features (over the last 12 readings = 1 hour, or the current row):
    hr_mean_1h, hr_std_1h, map_mean_1h, map_std_1h, spo2_min_1h, eeg_adr_mean_1h, eeg_entropy_change_1h (entropy[-1]-entropy[-13]),
    eeg_slow_fast_ratio ((delta+theta)/(alpha+beta)), rmssd_mean_1h, sdnn_mean_1h, shock_index (HR/SBP), pulse_pressure (SBP-DBP)
  six-hour (or any k-reading) means of all 27 sequence columns.
Standard deviations use ddof=0 (population), documented once here and used in both batch and live code.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ml import data as D

ENGINEERED_COLS = ["hr_mean_1h", "hr_std_1h", "map_mean_1h", "map_std_1h", "spo2_min_1h", "eeg_adr_mean_1h", "eeg_entropy_change_1h",
                   "eeg_slow_fast_ratio", "rmssd_mean_1h", "sdnn_mean_1h", "shock_index", "pulse_pressure"]
BASELINE_NAMES = D.SEQ_COLS + ["map_change_1h"]
FEATURE_SETS = {"baseline28": BASELINE_NAMES,
                "extended40": BASELINE_NAMES + ENGINEERED_COLS,
                "mean72_55": BASELINE_NAMES + [f"{c}__mean72" for c in D.SEQ_COLS]}
LAST = 12
_I = {c: i for i, c in enumerate(D.SEQ_COLS)}
HR, MAP, SPO2, ADR = _I["heart_rate_bpm"], _I["map_mmhg"], _I["spo2_pct"], _I["eeg_alpha_delta_ratio"]
RMSSD, SDNN, ENT, SBP, DBP = _I["ecg_rmssd_ms"], _I["ecg_sdnn_ms"], _I["eeg_spectral_entropy"], _I["sbp_mmhg"], _I["dbp_mmhg"]
DEL, THE, ALP, BET = (_I[c] for c in ("eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power"))


def _sliding(col, k):
    return sliding_window_view(np.asarray(col, dtype=np.float64), k)


def engineered_for_endpoints(X, ends):
    """(n_windows, 12) float32 from the one big array X (n_rows, 27) and the endpoint rows."""
    s = ends - (LAST - 1)                                   # first row of each 12-reading span
    f = {}
    for name, j in (("hr", HR), ("map", MAP)):
        sw = _sliding(X[:, j], LAST)
        f[f"{name}_mean"], f[f"{name}_std"] = sw.mean(axis=1)[s], sw.std(axis=1)[s]
    f["spo2_min"] = _sliding(X[:, SPO2], LAST).min(axis=1)[s]
    f["adr_mean"] = _sliding(X[:, ADR], LAST).mean(axis=1)[s]
    f["rmssd_mean"] = _sliding(X[:, RMSSD], LAST).mean(axis=1)[s]
    f["sdnn_mean"] = _sliding(X[:, SDNN], LAST).mean(axis=1)[s]
    x = X.astype(np.float64, copy=False)
    cur, back = x[ends], x[ends - D.MAP_LAG_ROWS]
    out = np.column_stack([f["hr_mean"], f["hr_std"], f["map_mean"], f["map_std"], f["spo2_min"], f["adr_mean"],
                           cur[:, ENT] - back[:, ENT], (cur[:, DEL] + cur[:, THE]) / (cur[:, ALP] + cur[:, BET]),
                           f["rmssd_mean"], f["sdnn_mean"], cur[:, HR] / cur[:, SBP], cur[:, SBP] - cur[:, DBP]])
    return out.astype(np.float32)


def engineered_from_window(w):
    """(12,) float32 from ONE window (72, 27): the live-scoring twin of engineered_for_endpoints."""
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (D.WINDOW_LEN, len(D.SEQ_COLS)):
        raise ValueError(f"window must be ({D.WINDOW_LEN}, {len(D.SEQ_COLS)}), got {w.shape}")
    last = w[-LAST:]
    return np.array([last[:, HR].mean(), last[:, HR].std(), last[:, MAP].mean(), last[:, MAP].std(), last[:, SPO2].min(),
                     last[:, ADR].mean(), w[-1, ENT] - w[-1 - D.MAP_LAG_ROWS, ENT], (w[-1, DEL] + w[-1, THE]) / (w[-1, ALP] + w[-1, BET]),
                     last[:, RMSSD].mean(), last[:, SDNN].mean(), w[-1, HR] / w[-1, SBP], w[-1, SBP] - w[-1, DBP]], dtype=np.float32)


def cumulative_rows(X):
    """Cumulative sums with a leading zero row (float64); build once, reuse for several window lengths."""
    return np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0, dtype=np.float64)])


def window_mean_for_endpoints(X, ends, k=D.WINDOW_LEN, cs=None):
    """Mean of the last k readings (default the whole 72-reading window) of all 27 columns, for every endpoint."""
    cs = cumulative_rows(X) if cs is None else cs
    return ((cs[ends + 1] - cs[ends + 1 - k]) / k).astype(np.float32)


def window_mean_from_window(w, k=D.WINDOW_LEN):
    w = np.asarray(w, dtype=np.float64)
    return w[-k:].mean(axis=0).astype(np.float32)


def tabular_sets(X, ends, map_change):
    """The three pre-defined tabular sets: baseline28, extended40, mean72_55 (float32)."""
    base = np.column_stack([X[ends], map_change]).astype(np.float32)
    return {"baseline28": base,
            "extended40": np.column_stack([base, engineered_for_endpoints(X, ends)]).astype(np.float32),
            "mean72_55": np.column_stack([base, window_mean_for_endpoints(X, ends)]).astype(np.float32)}