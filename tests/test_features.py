"""tests/test_features.py - engineered features, window means, preprocessing. Batch and live code must agree exactly."""
from pathlib import Path

import numpy as np
import pytest

from ml import data as D
from ml import features as F
from ml.preprocess import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
I = {c: i for i, c in enumerate(D.SEQ_COLS)}


def toy_window():
    w = np.zeros((72, 27))
    i = np.arange(72)
    w[:, I["heart_rate_bpm"]] = i                       # last 12: 60..71
    w[:, I["map_mmhg"]] = 100 - i
    w[:, I["spo2_pct"]] = 90 + (i % 5)                  # minimum of the last 12 readings is 90
    w[:, I["eeg_alpha_delta_ratio"]] = 2.0
    w[:, I["eeg_spectral_entropy"]] = 0.5 + 0.001 * i
    w[:, I["eeg_delta_rel_power"]], w[:, I["eeg_theta_rel_power"]] = 0.3, 0.2
    w[:, I["eeg_alpha_rel_power"]], w[:, I["eeg_beta_rel_power"]] = 0.3, 0.2
    w[:, I["ecg_rmssd_ms"]], w[:, I["ecg_sdnn_ms"]] = 10.0, 20.0
    w[:, I["sbp_mmhg"]], w[:, I["dbp_mmhg"]] = 120.0, 70.0
    return w


def test_engineered_features_hand_computed():
    f = dict(zip(F.ENGINEERED_COLS, F.engineered_from_window(toy_window())))
    assert f["hr_mean_1h"] == pytest.approx(65.5)
    assert f["hr_std_1h"] == pytest.approx(np.sqrt((12 ** 2 - 1) / 12), rel=1e-5)
    assert f["map_mean_1h"] == pytest.approx(34.5) and f["map_std_1h"] == pytest.approx(f["hr_std_1h"], rel=1e-5)
    assert f["spo2_min_1h"] == 90 and f["eeg_adr_mean_1h"] == 2.0
    assert f["eeg_entropy_change_1h"] == pytest.approx(0.012, abs=1e-6)
    assert f["eeg_slow_fast_ratio"] == pytest.approx(1.0)
    assert f["rmssd_mean_1h"] == 10.0 and f["sdnn_mean_1h"] == 20.0
    assert f["shock_index"] == pytest.approx(71 / 120, rel=1e-5) and f["pulse_pressure"] == 50.0
    assert len(F.ENGINEERED_COLS) == 12 and [len(v) for v in F.FEATURE_SETS.values()] == [28, 40, 55]


def toy_arrays(n_patients=4, rows=110, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    parts = []
    for p in range(n_patients):
        d = pd.DataFrame(rng.normal(50, 10, (rows, 27)), columns=D.SEQ_COLS)
        d["eeg_delta_rel_power"] = 0.3; d["eeg_theta_rel_power"] = 0.2; d["eeg_alpha_rel_power"] = 0.25; d["eeg_beta_rel_power"] = 0.25
        d["sbp_mmhg"] = rng.normal(110, 10, rows); d["dbp_mmhg"] = rng.normal(60, 5, rows)
        d["patient_id"] = f"PT{2407 + p}"; d["pn"] = 2407 + p; d["minutes_since_sepsis"] = 5 * (np.arange(rows) + 1)
        parts.append(d)
    return D.to_arrays(pd.concat(parts, ignore_index=True))


def test_batch_equals_live_on_random_windows():
    a = toy_arrays()
    eng, m72 = F.engineered_for_endpoints(a.X, a.ends), F.window_mean_for_endpoints(a.X, a.ends)
    for i in np.random.default_rng(1).choice(len(a.ends), 60, replace=False):
        w = D.get_window(a.X, a.ends[i])
        np.testing.assert_allclose(eng[i], F.engineered_from_window(w), rtol=2e-5, atol=1e-5)
        np.testing.assert_allclose(m72[i], F.window_mean_from_window(w), rtol=2e-5, atol=1e-4)


def test_features_use_only_past_and_present_readings():
    a = toy_arrays()
    e0, m0 = F.engineered_for_endpoints(a.X, a.ends), F.window_mean_for_endpoints(a.X, a.ends)
    X2 = a.X.copy()
    cut = a.ends[10]
    X2[cut + 1:] = 1e6                                   # destroy the future of endpoint 10 (and everything after it)
    e1, m1 = F.engineered_for_endpoints(X2, a.ends[:11]), F.window_mean_for_endpoints(X2, a.ends[:11])
    np.testing.assert_array_equal(e0[:11], e1)
    np.testing.assert_array_equal(m0[:11], m1)


def test_window_means_and_tabular_shapes():
    a = toy_arrays()
    sets = F.tabular_sets(a.X, a.ends, a.map_change)
    assert [sets[k].shape[1] for k in ("baseline28", "extended40", "mean72_55")] == [28, 40, 55]
    w = D.get_window(a.X, a.ends[7])
    np.testing.assert_allclose(F.window_mean_for_endpoints(a.X, a.ends)[7], w.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(F.window_mean_for_endpoints(a.X, a.ends, 12)[7], w[-12:].mean(axis=0), rtol=1e-5)
    assert np.isfinite(sets["extended40"]).all() and sets["baseline28"].dtype == np.float32
    with pytest.raises(ValueError):
        F.engineered_from_window(np.zeros((70, 27)))


def test_preprocessor_fits_on_given_rows_only_and_roundtrips(tmp_path):
    a = toy_arrays()
    eng = F.engineered_for_endpoints(a.X, a.ends)
    p = Preprocessor().fit(a.X, a.map_change, eng)
    Z = p.transform_seq(a.X)
    nb = [i for i in range(27) if D.SEQ_COLS[i] not in ("sex_male", "mechanical_ventilation", "vasopressor_exposure")
          and a.X[:, i].std() > 1e-6]                              # constant toy columns are guarded, tested separately
    assert np.allclose(Z[:, nb].mean(axis=0), 0, atol=1e-4) and np.allclose(Z[:, nb].std(axis=0), 1, atol=1e-3)
    flags = [D.SEQ_COLS.index(c) for c in ("sex_male", "mechanical_ventilation", "vasopressor_exposure")]
    assert np.array_equal(Z[:, flags], a.X[:, flags])                    # flags untouched
    p.save(tmp_path / "p.json")
    q = Preprocessor.load(tmp_path / "p.json")
    np.testing.assert_allclose(q.transform_seq(a.X), Z)
    sets = F.tabular_sets(a.X, a.ends, a.map_change)
    for k, M in sets.items():
        assert p.transform_tabular(M, k).shape == M.shape
    with pytest.raises(ValueError):
        p.transform_tabular(sets["baseline28"], "extended40")


def test_zero_spread_column_is_guarded_and_wrong_order_is_rejected(tmp_path):
    a = toy_arrays()
    X = a.X.copy()
    X[:, 5] = 3.0
    p = Preprocessor().fit(X, a.map_change, F.engineered_for_endpoints(X, a.ends))
    assert p.seq_std[5] == 1.0 and np.isfinite(p.transform_seq(X)).all()
    p.save(tmp_path / "p.json")
    import json
    d = json.loads((tmp_path / "p.json").read_text())
    d["seq_cols"] = list(reversed(d["seq_cols"]))
    (tmp_path / "bad.json").write_text(json.dumps(d))
    with pytest.raises(ValueError):
        Preprocessor.load(tmp_path / "bad.json")


@pytest.fixture(scope="module")
def real():
    f = RAW / "synthetic_sae_v3_train.csv"
    if not f.exists():
        pytest.skip("train CSV not available")
    return D.to_arrays(D.load_csv(f, nrows=250_000))


def test_batch_equals_live_on_real_windows(real):
    eng, m72 = F.engineered_for_endpoints(real.X, real.ends), F.window_mean_for_endpoints(real.X, real.ends)
    assert np.isfinite(eng).all() and np.isfinite(m72).all()
    for i in np.random.default_rng(2).choice(len(real.ends), 300, replace=False):
        w = D.get_window(real.X, real.ends[i])
        np.testing.assert_allclose(eng[i], F.engineered_from_window(w), rtol=5e-5, atol=1e-4)
        np.testing.assert_allclose(m72[i], F.window_mean_from_window(w), rtol=5e-5, atol=1e-3)
        assert D.window_map_change(w[:, D.MAP_INDEX]) == pytest.approx(float(real.map_change[i]), abs=1e-4)