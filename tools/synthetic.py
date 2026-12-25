#!/usr/bin/env python3
"""
tools/synthetic.py
==================
SYNTHETIC test data (no real driving data): one simulated trip in the format of
the step-03 merged file (<PID>_merged_12p5hz.csv), with the problems the
rebuilt speed is designed to handle:

  * 12.5 Hz rows stored as ~10-s segments whose ends overlap (duplicate rows)
  * 1 Hz GPS fixes, reported with latency, repeated on every row until the next fix
  * a tilted accelerometer (unknown mounting), arbitrary units, gravity, noise

The simulated speed profile has a full stop (4 s stationary) at "sign 1" and a
rolling stop (minimum 6 km/h) at "sign 2". Positions follow a straight line
from an arbitrary point (0.5 N, 0.5 E) and are not real locations.

Usage:
    python tools/synthetic.py --out demo_data        # writes demo_data/C001_merged_12p5hz.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FS = 12.5


def speed_profile(seed: int = 0):
    """Piecewise speed (m/s) at 12.5 Hz and the times the two signs are passed."""
    dt = 1 / FS
    seq = [("acc", 6.0, 0, 11.1), ("cruise", 20.0, 11.1, 11.1), ("dec", 7.0, 11.1, 0.0), ("stop", 4.0, 0, 0),
           ("acc", 6.0, 0, 11.1), ("cruise", 20.0, 11.1, 11.1), ("dec", 5.0, 11.1, 1.67), ("acc", 5.0, 1.67, 11.1),
           ("cruise", 15.0, 11.1, 11.1), ("dec", 7.0, 11.1, 0.0), ("stop", 20.0, 0, 0)]
    v, marks = [], {}
    for name, dur, v0, v1 in seq:
        n = int(round(dur * FS))
        if name in ("acc", "dec"):
            # smooth (cosine) transition
            x = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
            seg = v0 + (v1 - v0) * x
        else:
            seg = np.full(n, v0)
        if name == "stop" and "sign1_stop_start" not in marks:
            marks["sign1_stop_start"] = len(v)
        if name == "dec" and v1 > 0:
            marks["sign2_min"] = len(v) + n - 1
        v.extend(seg)
    v = np.asarray(v)
    t = np.arange(len(v)) * dt
    s = np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    # sign 1: 2 m past the point where the vehicle comes to rest; sign 2: at the speed minimum
    s1 = s[marks["sign1_stop_start"]] + 2.0
    s2 = s[marks["sign2_min"]]
    return t, v, s, {"s1": s1, "s2": s2}


def make_trip(seed: int = 0, gps_lag_s: float = 0.5, pid: str = "C001", trip_id: int = 1):
    rng = np.random.default_rng(seed)
    t, v, s, info = speed_profile(seed)
    t0_ms = 1_700_000_000_000          # arbitrary epoch time
    a = np.gradient(v, t)
    # --- tilted accelerometer: forward accel + gravity, random mounting rotation, units /9.81*4096
    ang = rng.uniform(-0.3, 0.3, 3)
    cx, cy, cz = np.cos(ang); sx, sy, sz = np.sin(ang)
    Rm = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
          @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    body = np.c_[np.zeros_like(a), a, np.full_like(a, 9.81)]       # x lateral, y forward, z up
    acc = body @ Rm.T + rng.normal(0, 0.15, (len(t), 3))
    acc_units = acc / 9.81 * 4096
    # --- 1 Hz GPS fixes with latency; every row carries the NEAREST fix (as step 03's merge does)
    fix_t = np.arange(0, t[-1], 1.0) + 0.37
    fix_v = np.interp(fix_t - gps_lag_s, t, v) * 3.6 + rng.normal(0, 0.3, len(fix_t))
    fix_v = np.maximum(fix_v, 0)
    fix_s = np.interp(fix_t - gps_lag_s, t, s)
    idx = np.clip(np.searchsorted(fix_t, t), 1, len(fix_t) - 1)
    idx = np.where(np.abs(fix_t[idx - 1] - t) <= np.abs(fix_t[idx] - t), idx - 1, idx)
    lat = 0.5 + fix_s[idx] / 111_320.0
    rows = pd.DataFrame({
        "participant_id": pid, "trip_id": trip_id, "hawkUtcTime_ms": (t0_ms + t * 1000).round().astype("int64"),
        "lat": lat, "lon": np.full(len(t), 0.5), "speed": fix_v[idx], "gps_angle_deg": 0.0,
        "gps_satellites": 9.0, "accelX": acc_units[:, 0], "accelY": acc_units[:, 1], "accelZ": acc_units[:, 2],
        "gyroX": 0.0, "gyroY": 0.0, "gyroZ": 0.0, "ccan_speed_kmh": np.round(v * 3.6),
    })
    rows["segment"] = (t // 10).astype(int)
    # --- overlapping segment ends: each segment repeats the first ~0.6 s of the next one
    dup = []
    for sgm in range(int(rows.segment.max())):
        nxt = rows[(rows.segment == sgm + 1)].head(8).copy()
        nxt["segment"] = sgm
        dup.append(nxt)
    out = pd.concat([rows] + dup).sort_values(["segment", "hawkUtcTime_ms"], kind="mergesort").reset_index(drop=True)
    truth = pd.DataFrame({"hawkUtcTime_ms": rows.hawkUtcTime_ms, "v_true_kmh": v * 3.6, "s_m": s})
    signs = {"sign1_s_m": info["s1"], "sign2_s_m": info["s2"]}
    return out, truth, signs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="demo_data")
    ap.add_argument("--pid", default="C001")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, truth, signs = make_trip(pid=a.pid)
    df.to_csv(out / f"{a.pid}_merged_12p5hz.csv", index=False)
    truth.to_csv(out / f"{a.pid}_truth.csv", index=False)
    print(f"SYNTHETIC data written to {out}/ ({len(df)} rows, {df.segment.nunique()} segments); signs at "
          f"{signs['sign1_s_m']:.0f} m (full stop) and {signs['sign2_s_m']:.0f} m (rolling stop)")


if __name__ == "__main__":
    main()
