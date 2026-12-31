"""
ml/data.py - shared data loading and windowing (V3). Used by training, evaluation AND live scoring.

One prediction = one valid 72-reading run endpoint: six hours of 5-minute readings of ONE patient with no gap.
The first possible endpoint is the 72nd reading (minute 360). Rows are never copied into windows: X is one array and a window
is a slice, so 1.36 million windows cost no extra memory.

Rules enforced here (see docs/FINDINGS.md):
  * a new run starts at every patient change and at every time gap (windows never cross either);
  * the MAP change is map[-1] - map[-13], computed from visible readings only; never zero-filled, back-filled or stored;
  * the files on disk are never modified; patient_id, elapsed time, the audit key and record length are never features.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_LEN, STEP_MINUTES, MAP_LAG_ROWS = 72, 5, 12
FIRST_ENDPOINT_MIN = WINDOW_LEN * STEP_MINUTES                      # 360
HORIZON_MINUTES = {6: 360, 12: 720, 24: 1440}
ID_COL, TIME_COL = "patient_id", "minutes_since_sepsis"
TARGET_COLS = ["target_sae_6h", "target_sae_12h", "target_sae_24h"]
PRIMARY_TARGET = "target_sae_12h"

EEG_COLS = ["eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power", "eeg_alpha_delta_ratio",
            "eeg_burst_suppression_pct", "eeg_spectral_entropy", "eeg_mean_coherence"]
ECG_COLS = ["ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms"]
VITAL_COLS = ["heart_rate_bpm", "sbp_mmhg", "dbp_mmhg", "map_mmhg", "spo2_pct", "respiratory_rate_bpm", "temperature_c"]
ECG_VITAL_COLS = ECG_COLS + VITAL_COLS                                                       # 10
CONTEXT_COLS = ["age_years", "sex_male", "comorbidity_count", "mechanical_ventilation", "sedation_level_sim_0_3",
                "vasopressor_exposure", "lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl"]   # 9 (6 context + 3 labs)
SEQ_COLS = EEG_COLS + ECG_VITAL_COLS + CONTEXT_COLS                                          # 27, modality order
FILE_ORDER_COLS = ["age_years", "sex_male", "comorbidity_count", "mechanical_ventilation", "sedation_level_sim_0_3", "vasopressor_exposure"] \
    + EEG_COLS + ECG_COLS + VITAL_COLS + ["lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl"]   # the CSV's own column order
GROUP_SLICES = {"eeg": slice(0, 8), "ecg_vitals": slice(8, 18), "context": slice(18, 27)}
MAP_INDEX = SEQ_COLS.index("map_mmhg")


@dataclass
class Arrays:
    X: np.ndarray            # (n_rows, 27) float32, modality order, ALL rows (windows are slices of this)
    ends: np.ndarray         # (n_windows,) row index of each window's last reading
    map_change: np.ndarray   # (n_windows,) float32, map[-1] - map[-13]
    Y: np.ndarray            # (n_windows, 3) int8 targets 6/12/24 h, or None for replay files
    pn: np.ndarray           # (n_windows,) patient number of each window
    t: np.ndarray            # (n_windows,) minute of each window's last reading
    run: np.ndarray          # (n_windows,) run id of each window


def load_csv(path, nrows=None):
    """Read a V3 CSV, add the helper column 'pn' (patient number) and sort by patient then time. Never writes to disk."""
    df = pd.read_csv(Path(path), nrows=nrows)
    df["pn"] = df[ID_COL].str.slice(2).astype(np.int64)
    return df.sort_values(["pn", TIME_COL], kind="mergesort").reset_index(drop=True)


def run_ids(df):
    """New run at every patient change or time gap (any step that is not exactly 5 minutes)."""
    pn, t = df["pn"].to_numpy(), df[TIME_COL].to_numpy()
    new_run = np.r_[True, (pn[1:] != pn[:-1]) | ((t[1:] - t[:-1]) != STEP_MINUTES)]
    return np.cumsum(new_run) - 1


def position_in_run(run):
    starts = np.r_[0, np.flatnonzero(run[1:] != run[:-1]) + 1]
    return np.arange(len(run)) - starts[run]


def endpoint_positions(run):
    """Rows that have 71 predecessors in the same run."""
    return np.flatnonzero(position_in_run(run) >= WINDOW_LEN - 1)


def endpoint_map_change(map_values, run, ends):
    """map[-1] - map[-13] for every endpoint, from visible readings of the same run. Raises instead of filling."""
    lag = ends - MAP_LAG_ROWS
    if len(ends) and (lag.min() < 0 or not np.array_equal(run[lag], run[ends])):
        raise ValueError("MAP change would need a reading outside the run")
    return (map_values[ends] - map_values[lag]).astype(np.float32)


def window_map_change(window_map):
    """Live version: MAP change from the MAP column of a window (needs at least 13 readings; no zero-filling)."""
    w = np.asarray(window_map, dtype=float)
    if len(w) < MAP_LAG_ROWS + 1:
        raise ValueError(f"need at least {MAP_LAG_ROWS + 1} readings, got {len(w)}")
    return float(w[-1] - w[-1 - MAP_LAG_ROWS])


def to_arrays(df):
    missing = [c for c in SEQ_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    run = run_ids(df)
    ends = endpoint_positions(run)
    X = df[SEQ_COLS].to_numpy(dtype=np.float32)
    mc = endpoint_map_change(df["map_mmhg"].to_numpy(dtype=np.float64), run, ends)
    Y = df[TARGET_COLS].to_numpy(dtype=np.int8)[ends] if all(c in df.columns for c in TARGET_COLS) else None
    return Arrays(X=X, ends=ends, map_change=mc, Y=Y, pn=df["pn"].to_numpy()[ends], t=df[TIME_COL].to_numpy()[ends], run=run[ends])


def get_window(X, end, length=WINDOW_LEN):
    """A (72, 27) view (no copy) of the readings ending at row `end`."""
    if end < length - 1:
        raise ValueError("not enough rows before the endpoint")
    return X[end - length + 1:end + 1]