"""tests/test_data.py - windowing, MAP change and labels. Data-dependent tests skip if the CSV files are absent."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml import data as D

ROOT = Path(__file__).resolve().parents[1]
RAW, LIVE, META = ROOT / "data" / "raw", ROOT / "data" / "live", ROOT / "data" / "metadata"


def toy():
    """A: 100 rows. B: 80 rows, a gap, then 80 more rows. C: 50 rows (too short). MAP = row number within its source block."""
    rows = []
    def block(pn, first_min, n, map0=0.0):
        for i in range(n):
            r = {D.ID_COL: f"PT{pn}", D.TIME_COL: first_min + 5 * i}
            r.update({c: float(i) for c in D.FILE_ORDER_COLS})
            r["map_mmhg"] = map0 + i
            r.update({c: 0 for c in D.TARGET_COLS})
            rows.append(r)
    block(2407, 5, 100)
    block(2408, 5, 80)
    block(2408, 5 + 5 * 80 + 200, 80, map0=500.0)        # 200-minute gap, MAP jumps by 500 so any crossing is obvious
    block(2409, 5, 50)
    df = pd.DataFrame(rows)
    df["pn"] = df[D.ID_COL].str.slice(2).astype(np.int64)
    return df


def test_column_groups():
    assert (len(D.EEG_COLS), len(D.ECG_VITAL_COLS), len(D.CONTEXT_COLS), len(D.SEQ_COLS)) == (8, 10, 9, 27)
    assert len(set(D.SEQ_COLS)) == 27 and set(D.SEQ_COLS) == set(D.FILE_ORDER_COLS)
    assert not set(D.SEQ_COLS) & {D.ID_COL, D.TIME_COL, *D.TARGET_COLS}
    assert D.SEQ_COLS[D.MAP_INDEX] == "map_mmhg"


def test_runs_and_endpoints_never_cross_patient_or_gap():
    df = toy()
    run = D.run_ids(df)
    ends = D.endpoint_positions(run)
    assert len(np.unique(run)) == 4                                      # A, B1, B2, C
    assert len(ends) == (100 - 71) + (80 - 71) + (80 - 71)               # 29 + 9 + 9, C has none
    t = df[D.TIME_COL].to_numpy()
    assert all(t[e] - t[e - 71] == 71 * 5 for e in ends)                 # 72 consecutive readings
    assert all(len(set(df["pn"].to_numpy()[e - 71:e + 1])) == 1 for e in ends)
    assert all(len(set(run[e - 71:e + 1])) == 1 for e in ends)
    assert D.position_in_run(run)[ends].min() == 71


def test_map_change_is_visible_history_only_and_never_filled():
    df = toy()
    a = D.to_arrays(df)
    assert not np.isnan(a.map_change).any()
    assert np.all(a.map_change == 12.0)                                  # 12 readings x +1 per reading, also inside B2 (no jump across the gap)
    w = D.get_window(a.X, a.ends[0])
    assert w.shape == (72, 27) and D.window_map_change(w[:, D.MAP_INDEX]) == 12.0
    with pytest.raises(ValueError):
        D.window_map_change(np.arange(12))                               # 12 readings are not enough: no zero-filling
    run = D.run_ids(df)
    with pytest.raises(ValueError):
        D.endpoint_map_change(df["map_mmhg"].to_numpy(float), run, np.array([5]))


def test_arrays_are_float32_views_and_match_source():
    df = toy()
    a = D.to_arrays(df)
    assert a.X.dtype == np.float32 and a.X.shape == (len(df), 27)
    w = D.get_window(a.X, a.ends[3])
    assert np.shares_memory(w, a.X)
    np.testing.assert_allclose(a.X[:, D.MAP_INDEX], df["map_mmhg"].to_numpy(), rtol=1e-6)
    assert a.Y.shape == (len(a.ends), 3)
    with pytest.raises(ValueError):
        D.get_window(a.X, 10)


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        D.to_arrays(toy().drop(columns=["map_mmhg"]))


@pytest.fixture(scope="module")
def train():
    f = RAW / "synthetic_sae_v3_train.csv"
    if not f.exists():
        pytest.skip("train CSV not available")
    return D.to_arrays(D.load_csv(f))


def test_train_window_and_positive_counts_equal_documentation(train):
    c = pd.read_csv(META / "counts_v3.csv").set_index("split").loc["train"]
    assert len(train.ends) == int(c["eligible_windows"])
    assert int(train.Y[:, 1].sum()) == int(c["pos_windows_12h"])
    assert int(train.Y[:, 0].sum()) == int(c["pos_windows_6h"]) and int(train.Y[:, 2].sum()) == int(c["pos_windows_24h"])
    assert train.t.min() == D.FIRST_ENDPOINT_MIN and not np.isnan(train.map_change).any()


def test_labels_follow_the_audit_rule_on_real_endpoints(train):
    audit = pd.read_csv(META / "audit_v3.csv")
    audit["pn"] = audit["patient_id"].str.slice(2).astype(np.int64)
    a = audit.set_index("pn")
    onset = a["sae_onset_min"].reindex(train.pn).to_numpy(float)
    ev = a["event_indicator"].reindex(train.pn).to_numpy() == 1
    rem = np.where(ev, onset - train.t, np.inf)
    for j, h in enumerate((6, 12, 24)):
        assert np.array_equal(train.Y[:, j], ((rem > 0) & (rem <= D.HORIZON_MINUTES[h])).astype(np.int8))


def test_replay_patient_map_change_worked_example():
    f = LIVE / "synthetic_live_PT10007.csv"
    if not f.exists():
        pytest.skip("replay file not available")
    df = D.load_csv(f)
    a = D.to_arrays(df)
    assert a.Y is None
    i = int(np.flatnonzero(a.t == 400)[0])
    assert a.map_change[i] == pytest.approx(-6.33, abs=0.011)           # 72.47 at minute 400 minus 78.80 at minute 340
    w = D.get_window(a.X, a.ends[i])
    assert D.window_map_change(w[:, D.MAP_INDEX]) == pytest.approx(float(a.map_change[i]), abs=1e-4)