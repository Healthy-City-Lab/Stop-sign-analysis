"""
core/speed_rebuild.py
=====================
Rebuilt 12.5 Hz vehicle speed from the merged GPS + IMU file (step 03 output).

Why this replaces the legacy Kalman speed (step 04)
---------------------------------------------------
The device writes each trip as ~10-s recording segments. In the merged files

  1. consecutive segments overlap (typically < 1 s), so rows are duplicated and
     interleaved;
  2. the legacy filter restarted at every segment, which produced two speed
     tracks inside each overlap and visible jumps every ~10 s;
  3. each 12.5 Hz row carries the nearest 1 Hz GPS fix, so one fix was used as
     ~12 separate measurements, some up to 0.75 s early;
  4. the legacy prediction step used a raw accelerometer axis (no mounting
     rotation, gravity not removed).

Method, per trip
----------------
  a. De-overlap: segments are ordered by start time; rows of a segment that fall
     inside time already covered are dropped; duplicate timestamps dropped.
     Rows more than 15 s from their own segment's median time are treated as
     clock glitches and removed first.
  b. GPS fixes: runs of identical (lat, lon, speed, heading) values are one fix;
     the fix time is the midpoint of the rows that carry it; each fix is used
     once as a measurement.
  c. Forward acceleration: "up" = median accelerometer vector of the trip; the
     two horizontal axes are combined by least squares so that their mean over
     the interval between two fixes matches the GPS speed change. This also
     fixes the scale (units) and estimates the GPS velocity latency (0–2 s grid).
  d. Kalman filter with state [speed, acceleration bias] (the bias absorbs road
     grade and residual tilt), prediction v += (a_fwd - b) dt, GPS speed update
     with R = 0.3^2 (m/s)^2 when >= 6 satellites else 1.0^2, followed by a
     Rauch–Tung–Striebel backward smoother. Runs restart at gaps > 2 s. Speed
     is clamped at >= 0. Samples more than MAX_DR_S from any GPS fix are left
     missing (no long dead reckoning).
  e. The stationary tail after the last moving sample (>= 5 km/h) is trimmed
     to 5 s.

All parameters are operational choices (documented in docs/METRICS.md). Check
them against a reference speed (e.g. vehicle CAN speed) on your own vehicles
with tools/validate_speed_vs_can.py before relying on derivatives of speed.

Positions are read only to identify GPS fixes; they are never written out.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Columns read from the step-03 merged CSV (optional ones may be absent).
REQUIRED_COLS = ["trip_id", "segment", "hawkUtcTime_ms", "lat", "lon", "speed",
                 "gps_angle_deg", "gps_satellites", "accelX", "accelY", "accelZ"]
OPTIONAL_COLS = ["ccan_speed_kmh", "ccan_brake_pct"]


@dataclass
class RebuildParams:
    gap_s: float = 2.0             # filter restarts at time gaps larger than this
    move_kmh: float = 5.0          # "moving" threshold for the stationary-tail trim
    trail_keep_s: float = 5.0      # stationary tail kept after the last moving sample
    max_dr_s: float = 5.0          # max distance in time from a GPS fix (no long dead reckoning)
    sig_a: float = 0.35            # white acceleration noise, m/s^2
    sig_b: float = 0.003           # bias random walk, m/s^2 / sqrt(s)
    r_good: float = 0.3 ** 2       # GPS speed variance, (m/s)^2, >= 6 satellites
    r_bad: float = 1.0 ** 2        # GPS speed variance, (m/s)^2, < 6 satellites
    seg_tol_ms: int = 15_000       # rows further than this from their segment median = clock glitch
    gps_lag: str | float = "estimate"   # "estimate" (0-2 s grid) or a fixed latency in s
    lag_grid: np.ndarray = field(default_factory=lambda: np.arange(0, 2.01, 0.08))
    min_fixes: int = 10


def deoverlap(T: pd.DataFrame, p: RebuildParams) -> tuple[pd.DataFrame, int, int]:
    """Drop clock-glitch rows, then rows already covered by an earlier segment."""
    med = T.groupby("segment").hawkUtcTime_ms.transform("median")
    bad = (T.hawkUtcTime_ms - med).abs() > p.seg_tol_ms
    n_bad = int(bad.sum())
    T = T[~bad].sort_values(["hawkUtcTime_ms"])
    seg_start = T.groupby("segment").hawkUtcTime_ms.min().sort_values()
    keep, covered, n_drop = [], -np.inf, 0
    for s in seg_start.index:
        g = T[T.segment == s]
        m = g.hawkUtcTime_ms > covered
        n_drop += int((~m).sum())
        keep.append(g[m])
        covered = max(covered, g.hawkUtcTime_ms.max())
    T = pd.concat(keep).sort_values("hawkUtcTime_ms").drop_duplicates("hawkUtcTime_ms", keep="first")
    return T.reset_index(drop=True), n_drop, n_bad


def gps_fixes(T: pd.DataFrame) -> pd.DataFrame:
    """One row per GPS fix: t (s, midpoint of carrying rows), v (m/s), sat."""
    key = T[["lat", "lon", "speed", "gps_angle_deg"]]
    ok = key.notna().all(1).to_numpy()
    k = pd.util.hash_pandas_object(key.round(7), index=False).to_numpy()
    t = T.hawkUtcTime_ms.to_numpy(float) / 1000
    df = pd.DataFrame({"k": k[ok], "t": t[ok], "v": T.speed.to_numpy(float)[ok] / 3.6,
                       "sat": T.gps_satellites.to_numpy(float)[ok]})
    if df.empty:
        return pd.DataFrame(columns=["t", "v", "sat"])
    # identical fix values within 2.5 s = one fix (also merges copies left at segment starts)
    df["run"] = ((df.k != df.k.shift()) | (df.t.diff() > 2.5)).cumsum()
    F = df.groupby("run").agg(k=("k", "first"), t0=("t", "min"), t1=("t", "max"),
                              v=("v", "first"), sat=("sat", "first")).sort_values("t0")
    F = F.groupby([F.k, (F.t0.diff() > 2.5).cumsum()]).agg(
        t0=("t0", "min"), t1=("t1", "max"), v=("v", "first"), sat=("sat", "first"))
    F["t"] = (F.t0 + F.t1) / 2
    return F.sort_values("t")[["t", "v", "sat"]].reset_index(drop=True)


def forward_accel(T: pd.DataFrame, F: pd.DataFrame, p: RebuildParams):
    """Forward acceleration (m/s^2) per row fitted to GPS speed change; info dict."""
    A = T[["accelX", "accelY", "accelZ"]].to_numpy(float)
    ok = np.isfinite(A).all(1)
    if ok.sum() < 500 or len(F) < 60:
        return None, {}
    up = np.median(A[ok], axis=0)
    gmag = np.linalg.norm(up)
    up = up / gmag
    e1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    h1, h2 = A @ e1, A @ e2
    t = T.hawkUtcTime_ms.to_numpy(float) / 1000
    c1 = np.r_[0, np.cumsum(np.where(ok, h1, 0))]
    c2 = np.r_[0, np.cumsum(np.where(ok, h2, 0))]
    cn = np.r_[0, np.cumsum(ok)]
    ft, fv = F.t.to_numpy(), F.v.to_numpy()

    def fit(L):
        """GPS speed change between fixes vs mean horizontal accel over the same
        interval shifted back by L s (GPS velocity is reported with latency)."""
        X, y = [], []
        for i in range(len(ft) - 1):
            dt = ft[i + 1] - ft[i]
            if not 0.5 <= dt <= 1.5 or max(fv[i], fv[i + 1]) < 2:
                continue
            a, b = np.searchsorted(t, [ft[i] - L, ft[i + 1] - L])
            n = cn[b] - cn[a]
            if n < 0.7 * (b - a) or b - a < 5:
                continue
            X.append([(c1[b] - c1[a]) / n, (c2[b] - c2[a]) / n, 1.0])
            y.append((fv[i + 1] - fv[i]) / dt)
        if len(y) < 50:
            return None
        X, y = np.asarray(X), np.asarray(y)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return coef, float(np.corrcoef(X[:, :2] @ coef[:2], y)[0, 1]), len(y)

    lags = p.lag_grid if p.gps_lag == "estimate" else [float(p.gps_lag)]
    res = {L: r for L in lags if (r := fit(L)) is not None}
    if not res:
        return None, {}
    L = max(res, key=lambda k: res[k][1])
    coef, r, n = res[L]
    a = np.where(ok, h1 * coef[0] + h2 * coef[1], np.nan)
    return a, {"fwd_fit_r": r, "fwd_fit_n": n, "accel_norm_units": gmag,
               "fwd_scale": float(np.hypot(*coef[:2])), "gps_lag_s": float(L)}


def kf_rts(t, a, ft, fv, fR, p: RebuildParams):
    """2-state Kalman filter [v, b] + RTS smoother on row times t; GPS fixes applied at their times."""
    n = len(t)
    tl, al, ftl, fvl, fRl = t.tolist(), a.tolist(), ft.tolist(), fv.tolist(), fR.tolist()
    fv0 = [0.0] * n; fb = [0.0] * n; f00 = [0.0] * n; f01 = [0.0] * n; f11 = [0.0] * n
    pv = [0.0] * n; pb = [0.0] * n; p00 = [0.0] * n; p01 = [0.0] * n; p11 = [0.0] * n; dts = [0.0] * n
    j, nf = 0, len(ftl)
    while j < nf and ftl[j] < tl[0] - 0.5:
        j += 1
    v, b = (fvl[j] if j < nf else 0.0), 0.0
    P00, P01, P11 = 1.0, 0.0, 0.05
    qa, qb = p.sig_a * p.sig_a, p.sig_b * p.sig_b
    for i in range(n):
        dt = tl[i] - tl[i - 1] if i else 0.0
        ai = al[i]
        good = ai == ai            # not NaN
        if not good:
            ai = 0.0
        # predict: v' = v + (a - b) dt ; b' = b ; F = [[1, -dt], [0, 1]]
        v = v + (ai - b) * dt
        P00, P01 = P00 - 2 * dt * P01 + dt * dt * P11 + qa * dt * (1 if good else 25), P01 - dt * P11
        P11 = P11 + qb * dt
        pv[i], pb[i], p00[i], p01[i], p11[i], dts[i] = v, b, P00, P01, P11, dt
        while j < nf and ftl[j] <= tl[i]:
            S = P00 + fRl[j]
            k0, k1 = P00 / S, P01 / S
            r = fvl[j] - v
            v, b = v + k0 * r, b + k1 * r
            P00, P01, P11 = (1 - k0) * P00, (1 - k0) * P01, P11 - k1 * P01
            j += 1
        fv0[i], fb[i], f00[i], f01[i], f11[i] = v, b, P00, P01, P11
    sv, sb = fv0[:], fb[:]
    for i in range(n - 2, -1, -1):
        dt = dts[i + 1]
        a00 = f00[i] - dt * f01[i]; a01 = f01[i]
        a10 = f01[i] - dt * f11[i]; a11 = f11[i]
        det = p00[i + 1] * p11[i + 1] - p01[i + 1] ** 2
        if det <= 1e-12:
            continue
        i00, i01, i11 = p11[i + 1] / det, -p01[i + 1] / det, p00[i + 1] / det
        c00 = a00 * i00 + a01 * i01; c01 = a00 * i01 + a01 * i11
        c10 = a10 * i00 + a11 * i01; c11 = a10 * i01 + a11 * i11
        dv, db = sv[i + 1] - pv[i + 1], sb[i + 1] - pb[i + 1]
        sv[i] = fv0[i] + c00 * dv + c01 * db
        sb[i] = fb[i] + c10 * dv + c11 * db
    return np.maximum(np.asarray(sv), 0.0), np.asarray(sb)


def rebuild_trip(trip, T: pd.DataFrame, p: RebuildParams) -> tuple[pd.DataFrame | None, dict]:
    """Rebuild one trip. Returns (rows, log). rows has no positions."""
    n0 = len(T)
    T, n_drop, n_bad = deoverlap(T, p)
    F = gps_fixes(T)
    log = {"trip_id": trip, "rows_in": n0, "rows_bad_time": n_bad, "rows_overlap_dropped": n_drop,
           "gps_fixes": len(F)}
    if len(F) < p.min_fixes:
        return None, {**log, "rows_out": 0, "skipped": f"fewer_than_{p.min_fixes}_gps_fixes"}
    a, info = forward_accel(T, F, p)
    if a is None:
        a = np.full(len(T), np.nan)
    F["t"] = F["t"] - info.get("gps_lag_s", 0.0)        # fix time -> time the velocity refers to
    t = T.hawkUtcTime_ms.to_numpy(float) / 1000
    vnew, bias = np.full(len(T), np.nan), np.full(len(T), np.nan)
    ft, fv = F.t.to_numpy(), F.v.to_numpy()
    fR = np.where(F.sat.to_numpy() >= 6, p.r_good, p.r_bad)
    k = np.clip(np.searchsorted(ft, t), 1, len(ft) - 1)
    near = np.minimum(np.abs(t - ft[k - 1]), np.abs(ft[k] - t)) <= p.max_dr_s
    br = np.flatnonzero((np.diff(t) > p.gap_s) | (near[1:] != near[:-1])) + 1
    for s, e in zip(np.r_[0, br], np.r_[br, len(t)]):
        if not near[s]:
            continue
        m = (ft >= t[s] - 0.5) & (ft <= t[e - 1] + 0.5)
        if e - s < 10 or m.sum() < 2:
            continue
        vnew[s:e], bias[s:e] = kf_rts(t[s:e], a[s:e], ft[m], fv[m], fR[m], p)
    vk = vnew * 3.6
    mv = np.flatnonzero(vk >= p.move_kmh)
    if not len(mv):
        return None, {**log, "rows_out": 0, "skipped": "never_reaches_moving_speed"}
    t_last, t_first = t[mv[-1]], t[mv[0]]
    keep = t <= t_last + p.trail_keep_s
    out = pd.DataFrame({
        "hawkUtcTime_ms": T.hawkUtcTime_ms.to_numpy(),
        "trip_id": trip,
        "speed_kf_kmh": vk,                       # rebuilt speed (column name kept for steps 15/17r)
        "gps_speed_kmh": T.speed.to_numpy(float),
        "a_fwd_imu_ms2": a,
        "accel_bias_ms2": bias,
    })
    for c_in, c_out in (("ccan_speed_kmh", "can_speed_kmh"), ("ccan_brake_pct", "can_brake_pct")):
        if c_in in T.columns:
            out[c_out] = T[c_in].to_numpy(float)
    out = out[keep].reset_index(drop=True)
    log.update({"rows_out": len(out), "gps_rate_hz": len(F) / max(t[-1] - t[0], 1),
                "trail_trim_s": float(t[-1] - t_last - p.trail_keep_s) if t[-1] - t_last > p.trail_keep_s else 0.0,
                "lead_stationary_s": float(t_first - t[0]),
                "no_gps_masked_s": float(np.sum(np.diff(t, append=t[-1])[~near & keep])),
                "max_speed_kmh": float(np.nanmax(vk[keep])), **info})
    return out, log


def rebuild_file(merged_csv, p: RebuildParams | None = None, chunksize: int = 400_000):
    """Rebuild every trip of one participant's step-03 merged CSV.

    Trips must be stored contiguously (as step 03 writes them).
    Returns (rows DataFrame, per-trip log DataFrame).
    """
    p = p or RebuildParams()
    header = pd.read_csv(merged_csv, nrows=0).columns
    missing = [c for c in REQUIRED_COLS if c not in header]
    if missing:
        raise ValueError(f"{merged_csv}: missing columns {missing}")
    cols = REQUIRED_COLS + [c for c in OPTIONAL_COLS if c in header]
    rows, logs, buf, cur = [], [], [], None

    def flush(trip, parts):
        out, log = rebuild_trip(trip, pd.concat(parts), p)
        logs.append(log)
        if out is not None:
            rows.append(out)

    for ch in pd.read_csv(merged_csv, usecols=cols, chunksize=chunksize):
        for trip, g in ch.groupby("trip_id", sort=False):
            if cur is not None and trip != cur:
                flush(cur, buf)
                buf = []
            cur = trip
            buf.append(g)
    if buf:
        flush(cur, buf)
    R = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["hawkUtcTime_ms", "trip_id", "speed_kf_kmh", "gps_speed_kmh", "a_fwd_imu_ms2", "accel_bias_ms2"])
    return R, pd.DataFrame(logs)
