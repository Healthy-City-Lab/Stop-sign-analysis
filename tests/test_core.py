"""Tests on SYNTHETIC data only (tools/synthetic.py). Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from core import freeflow as F  # noqa: E402
from core.speed_rebuild import RebuildParams, rebuild_file  # noqa: E402
import synthetic  # noqa: E402


def _rebuilt(tmp_path):
    df, truth, signs = synthetic.make_trip()
    fp = tmp_path / "C001_merged_12p5hz.csv"
    df.to_csv(fp, index=False)
    R, log = rebuild_file(fp, RebuildParams())
    return R, log, truth, signs


def test_rebuild_removes_overlap_and_tracks_true_speed(tmp_path):
    R, log, truth, _ = _rebuilt(tmp_path)
    assert log.rows_overlap_dropped.sum() > 0
    assert R.hawkUtcTime_ms.is_unique
    m = truth.merge(R, on="hawkUtcTime_ms")
    moving = m.v_true_kmh > 5
    err = (m.speed_kf_kmh - m.v_true_kmh)[moving]
    assert np.sqrt(np.mean(err ** 2)) < 1.5, np.sqrt(np.mean(err ** 2))
    assert abs(log.gps_lag_s.iloc[0] - 0.5) <= 0.25        # simulated GPS latency 0.5 s
    assert R.speed_kf_kmh.min() >= 0
    assert not {"lat", "lon"} & set(R.columns)              # no positions written


def _combined_min_speed(R, truth, s_sign):
    """Minimum of min(step 04r, GPS) speed in the -30..+20 m window around a simulated sign."""
    m = truth.merge(R, on="hawkUtcTime_ms")
    w = (m.s_m >= s_sign - 30) & (m.s_m <= s_sign + 20)
    return float(np.fmin(m.speed_kf_kmh[w], m.gps_speed_kmh[w]).min())


def test_full_and_rolling_stop_are_classified(tmp_path):
    R, _, truth, signs = _rebuilt(tmp_path)
    v1 = _combined_min_speed(R, truth, signs["sign1_s_m"])
    v2 = _combined_min_speed(R, truth, signs["sign2_s_m"])
    assert F.low_class(4.0, v1) == "full_stop"               # simulated 4 s at rest
    assert v2 > 0 and F.low_class(0.0, v2) == "rolling_stop"  # simulated minimum 6 km/h


def test_ordered_drop_and_classes():
    v = np.array([30, 28, 31, 20, 25, 18.0])
    assert F.split_drop(v, 3) == 13.0          # 31 -> 18, start among first 3 samples
    assert F.split_drop(v, 1) == 12.0          # 30 -> 18
    pa = F.prefix_drop(v)
    assert pa[-1] == 13.0 and pa[0] == 12.0
    assert F.low_class(4.0, 0.0) == "full_stop"
    assert F.low_class(1.0, 0.0) == "brief_stop"
    assert F.low_class(0.0, 5.0) == "rolling_stop"
    assert F.low_class(0.0, 20.0) == "HIGH"
    assert F.low_class(np.nan, np.nan) == "unclassified"


def test_classify_high_uses_matched_windows():
    hs = pd.DataFrame({"encounter_id": [1, 2], "n": [10, 10], "k": [6, 6], "dur": [4.0, 4.0],
                       "D3": [9.0, 1.0], "limit": [50.0, 50.0]})
    W = pd.DataFrame({"limit": 50.0, "n": 10, "dur": 4.0, "k": 6, "d3": np.linspace(1, 5, 9)})
    out = F.classify_high(hs.copy(), W, "c")
    assert list(out.c) == ["moderate_deceleration", "no_stop"]
    assert (out.tier_c == "same_limit").all()


def test_freeflow_windows_match_need():
    t = np.arange(0, 120, 0.08)
    df = pd.DataFrame({"trip_id": 1, "_t": t, "speed_kmh": 50 + 2 * np.sin(t / 3),
                       "speed_limit_kmh": 50.0, "_eligible": True})
    W = F.windows(df, {(50.0, 25): {10}, ("ANY", 25): {10}})
    assert len(W) > 0 and set(W.n) == {25} and set(W.k) == {10}
    assert (W.d3 >= 0).all()
