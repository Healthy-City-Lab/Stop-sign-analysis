#!/usr/bin/env python3
"""
tools/validate_speed_vs_can.py
Compare the step 04r speed and GPS speed with the vehicle's CAN speed,
for vehicles that report it. CAN is used as a reference only, never as a metric.

Input:  REBUILT_SPEED_DIR/<PID>_merged_12p5hz_with_kf_speed.csv  (needs can_speed_kmh)
        optional: KF_SPEED_DIR/<PID>_merged_12p5hz_with_kf_speed.csv (step 04 speed)
Output: REBUILT_SPEED_DIR/validation/<PID>_speed_validation.csv (aggregate statistics only)

Statistics at CAN update rows while CAN >= 5 km/h:
  bias, MAE, RMSE, P95 |error| (km/h); CAN scale (median ratio at >= 30 km/h);
  best time lag (-2..+2 s) and RMSE at that lag; row-to-row jumps > 2 km/h per
  moving hour; acceleration (Savitzky-Golay 1 s on a 0.08 s grid) RMSE and r
  against CAN-derived acceleration.

Usage:
    python tools/validate_speed_vs_can.py --pid C001
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import KF_SPEED_DIR, REBUILT_SPEED_DIR  # noqa: E402


def grid_acc(t, v, win_s=1.0):
    g = np.arange(t[0], t[-1], 0.08)
    if len(g) < 30:
        return g, np.full(len(g), np.nan)
    w = int(win_s / 0.08) | 1
    return g, savgol_filter(np.interp(g, t, v) / 3.6, w, 2, deriv=1, delta=0.08)


def validate(pid: str) -> pd.DataFrame:
    R = pd.read_csv(REBUILT_SPEED_DIR / f"{pid}_merged_12p5hz_with_kf_speed.csv")
    if "can_speed_kmh" not in R or R.can_speed_kmh.notna().sum() < 50:
        raise SystemExit(f"{pid}: no CAN speed in the step 04r file")
    R = R.rename(columns={"speed_kf_kmh": "speed_04r", "gps_speed_kmh": "gps"})
    vers = ["speed_04r", "gps"]
    step04_file = KF_SPEED_DIR / f"{pid}_merged_12p5hz_with_kf_speed.csv"
    if step04_file.exists():
        L = pd.read_csv(step04_file, usecols=["hawkUtcTime_ms", "speed_kf_kmh"]).rename(columns={"speed_kf_kmh": "speed_04"})
        L = L.drop_duplicates("hawkUtcTime_ms")
        R = R.merge(L, on="hawkUtcTime_ms", how="left")
        vers.append("speed_04")
    shifts = np.round(np.arange(-2.0, 2.01, 0.08), 2)
    err = {k: [] for k in vers}; lag = {k: {} for k in vers}; acc = {k: [] for k in vers}
    jumps = {k: 0 for k in vers}; hours = 0.0
    for _, X in R.groupby("trip_id", sort=False):
        X = X.sort_values("hawkUtcTime_ms")
        t = X.hawkUtcTime_ms.to_numpy(float) / 1000
        if len(t) < 100:
            continue
        dt = np.diff(t)
        mv = X.speed_04r.to_numpy(float) >= 5
        hours += float((np.r_[np.where((dt > 0) & (dt <= 0.5), dt, 0), 0] * mv).sum()) / 3600
        can = X.can_speed_kmh.to_numpy(float)
        okc = np.isfinite(can)
        chg = okc & np.r_[True, np.diff(np.nan_to_num(can)) != 0]     # CAN update rows
        tc, vc = t[chg], can[chg]
        sel = vc >= 5
        for k in vers:
            v = X[k].to_numpy(float)
            jumps[k] += int(((np.abs(np.diff(v)) > 2) & mv[1:] & (dt <= 0.5)).sum())
            ok = np.isfinite(v)
            if ok.sum() < 50 or sel.sum() < 10:
                continue
            e = np.interp(tc[sel], t[ok], v[ok]) - vc[sel]
            err[k].append(pd.DataFrame({"e": e, "can": vc[sel]}))
            for s in shifts:
                ee = np.interp(tc[sel] + s, t[ok], v[ok]) - vc[sel]
                lag[k][s] = lag[k].get(s, 0.0) + float((ee ** 2).sum())
            if sel.sum() > 200:
                gC, aC = grid_acc(tc, vc)
                g, a = grid_acc(t[ok], v[ok])
                covered = np.interp(gC, tc, (np.r_[0, np.diff(tc)] <= 1.5).astype(float)) > 0.5
                acc[k].append(pd.DataFrame({"a": np.interp(gC, g, a)[covered], "can": aC[covered]}))
    rows = []
    for k in vers:
        if not err[k]:
            continue
        E = pd.concat(err[k])
        A = pd.concat(acc[k]) if acc[k] else pd.DataFrame({"a": [], "can": []})
        A = A[np.isfinite(A.a) & np.isfinite(A.can)]
        best = min(lag[k], key=lag[k].get)
        hi = E[E.can >= 30]
        rows.append({"participant_id": pid, "version": k, "n_can_points": len(E), "bias_kmh": E.e.mean(),
                     "mae_kmh": E.e.abs().mean(), "rmse_kmh": np.sqrt((E.e ** 2).mean()),
                     "p95_abs_kmh": E.e.abs().quantile(.95),
                     "scale_vs_can_ge30": float(np.median((hi.e + hi.can) / hi.can)) if len(hi) else np.nan,
                     "best_lag_s": best, "rmse_at_best_lag": np.sqrt(lag[k][best] / len(E)),
                     "jumps_gt2kmh_per_moving_h": jumps[k] / hours if hours else np.nan,
                     "acc_rmse_vs_can_ms2": np.sqrt(((A.a - A.can) ** 2).mean()) if len(A) else np.nan,
                     "acc_r_vs_can": A.a.corr(A.can) if len(A) > 2 else np.nan})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", "--pids", nargs="+", dest="pids", required=True)
    a = ap.parse_args()
    out = REBUILT_SPEED_DIR / "validation"
    out.mkdir(parents=True, exist_ok=True)
    for pid in a.pids:
        V = validate(pid)
        V.to_csv(out / f"{pid}_speed_validation.csv", index=False)
        print(V.round(3).T.to_string())


if __name__ == "__main__":
    main()
