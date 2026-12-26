"""
core/freeflow.py
================
Final stop classification (step 19): low-speed classes from the stop window and,
for encounters whose minimum speed is above the rolling-stop ceiling, an
ordered speed drop compared with the same statistic in the driver's own
free-flow driving.

Classes (window -30 m to +20 m around the mapped stop sign)
------------------------------------------------------------
  full_stop               stationary (zero_run_s) >= 3 s
  brief_stop              stationary for < 3 s, or minimum combined speed = 0
  rolling_stop            0 < minimum combined speed <= 8.047 km/h (5 mph)
  higher-speed branch     minimum combined speed > 8.047 km/h:
      D3  = largest ordered drop max over t1 < t2 of v(t1) - v(t2), with t1 at
            or before the mapped sign (sample index < k)
      ref = median (P50) of the same statistic in the driver's own free-flow
            windows with the SAME sample count n and split index k and a
            similar duration (+/-25 %, at least +/-2 s); reference tiers:
            same posted limit -> all limits -> all eligible windows (>= 5 each)
      moderate_deceleration if D3 > ref, else no_stop; no reference -> unresolved
  unclassified            no usable speed in the window

"Combined speed" = min(GPS speed, step 04r speed) per row, as computed by step
17a (zero_run_s, min_combined_speed_kmh).

Free-flow rows (load_control_file): speed >= 1 km/h, > 30 m from any stop sign,
not inside a stop-sign encounter or flagged intersection zone, and inside the
1.5 x IQR fences of the driver's own speeds within that posted limit.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROLLING_STOP_CEIL_KMH = 8.047     # 5 mph
FULL_STOP_MIN_S = 3.0
MIN_WIN = 5                       # minimum free-flow windows per reference tier

STOP_SIGN_EXCLUDE_RADIUS_M = 30.0
MIN_FREEFLOW_SPEED_KMH = 1.0
USE_IQR_OUTLIER_FILTER = True
IQR_MULTIPLIER = 1.5
CONTROL_START_STRIDE_S = 8.0
DURATION_TOLERANCE_FRAC = 0.25
DURATION_TOLERANCE_FLOOR_S = 2.0
MAX_GAP_MULTIPLIER = 3.5
MIN_ABSOLUTE_GAP_LIMIT_S = 0.50
CANON_LIMITS = np.array([10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130], dtype=float)

SPEED_COLS = ["speed_kf_kmh", "speed_imu_kmh", "speed_imu", "vehicle_speed_kmh", "speed_kmh", "speed"]
LIMIT_COLS = ["maxspeed_kmh_context", "maxspeed_kmh", "speed_limit_kmh", "posted_speed_limit_kmh",
              "baseline_limit_kmh", "limit_kmh", "speed_limit", "maxspeed"]
TIME_COLS = ["hawkUtcTime_ms", "hawkUtcTime", "timestamp", "utc_datetime", "anchor_time"]
TRIP_COLS = ["trip_id", "tripId", "trip"]
STOP_DIST_COLS = ["nearest_stop_sign_dist_m", "ss_dist_m", "distance_to_stop_sign_m", "distance_to_stop_m",
                  "stop_distance_m", "stop_sign_distance_m"]
STOP_FLAG_COLS = ["ss_encounter", "in_approach_zone", "stop_warning", "stop_ahead", "is_stop_encounter"]
INTERSECTION_FLAG_COLS = ["in_intersection_zone", "intersection_zone", "is_intersection_zone",
                          "near_intersection", "intersection_flag"]

# Participant ID at the start of a file name, e.g. "C001_merged_..." -> "C001"
PID_FROM_FILENAME = re.compile(r"^([A-Za-z]+\d+)(?:_|$)")


# ---------------------------------------------------------------- small helpers
def choose_col(df_or_cols, candidates):
    cols = list(df_or_cols.columns) if hasattr(df_or_cols, "columns") else list(df_or_cols)
    lower = {str(c).lower(): c for c in cols}
    for c in candidates:
        if c in cols:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def canonicalize_limit(x) -> float:
    try:
        x = float(x)
    except Exception:
        return np.nan
    if not np.isfinite(x) or x <= 0 or x > 200:
        return np.nan
    return float(CANON_LIMITS[np.argmin(np.abs(CANON_LIMITS - x))])


def boolish(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "t", "yes", "y"])


def timestamp_to_seconds(series: pd.Series, colname: str = "") -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().mean() < 0.80:
        dt = pd.to_datetime(series, errors="coerce", utc=True)
        out = pd.Series(np.nan, index=series.index, dtype=float)
        ok = dt.notna()
        if ok.any():
            out.loc[ok] = dt.loc[ok].astype("int64") / 1e9
        return out
    lname = str(colname).lower()
    if "nanosecond" in lname or lname.endswith("_ns"):
        scale = 1e9
    elif "microsecond" in lname or lname.endswith("_us"):
        scale = 1e6
    elif "millisecond" in lname or lname.endswith("_ms") or "utctime_ms" in lname:
        scale = 1e3
    else:
        vals = num.dropna().to_numpy(float)
        diffs = np.diff(vals)
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        med = float(np.median(diffs)) if len(diffs) else np.nan
        if np.isfinite(med):
            scale = 1e9 if med >= 1e7 else 1e6 if med >= 1e4 else 1e3 if med >= 10 else 1.0
        else:
            scale = 1e3 if num.abs().median() > 1e11 else 1.0
    return num.astype(float) / scale


def speed_to_kmh(series: pd.Series, colname: str) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    if any(tag in str(colname).lower() for tag in ["m/s", "mps", "speed_ms", "speed_m_s"]):
        return x * 3.6
    return x


# ---------------------------------------------------------------- free-flow rows
def load_control_file(fp: Path, pid: str) -> tuple[pd.DataFrame, dict]:
    """Load one continuous 12.5 Hz file (step-06 output) and flag free-flow rows (_eligible)."""
    diag = {"participant_id": pid, "status": "unknown", "rows_loaded": 0, "rows_basic_freeflow": 0,
            "rows_iqr_freeflow": 0}
    header = pd.read_csv(fp, nrows=0)
    pid_col = choose_col(header, ["participant_id"])
    trip_col = choose_col(header, TRIP_COLS)
    time_col = choose_col(header, TIME_COLS)
    speed_col = choose_col(header, SPEED_COLS)
    limit_col = choose_col(header, LIMIT_COLS)
    stop_dist_col = choose_col(header, STOP_DIST_COLS)
    stop_flag_col = choose_col(header, STOP_FLAG_COLS)
    inter_col = choose_col(header, INTERSECTION_FLAG_COLS)
    diag["speed_col"] = speed_col or ""
    if any(x is None for x in [trip_col, time_col, speed_col, limit_col]):
        diag["status"] = "missing_required_columns"
        return pd.DataFrame(), diag
    usecols = {trip_col, time_col, speed_col, limit_col}
    usecols |= {c for c in [pid_col, stop_dist_col, stop_flag_col, inter_col] if c is not None}
    df = pd.read_csv(fp, usecols=list(usecols), low_memory=False)
    diag["rows_loaded"] = len(df)
    if pid_col is not None:
        internal = df[pid_col].astype(str).str.strip().str.upper()
        if (internal == pid.upper()).any():
            df = df[internal == pid.upper()].copy()
        else:
            m = PID_FROM_FILENAME.match(Path(fp).name)
            if not (m and m.group(1).upper() == pid.upper()):
                diag["status"] = "participant_not_found"
                return pd.DataFrame(), diag
    rename = {trip_col: "trip_id", time_col: "_t_raw", speed_col: "speed_kmh", limit_col: "speed_limit_kmh"}
    if stop_dist_col is not None:
        rename[stop_dist_col] = "_stop_dist"
    if stop_flag_col is not None:
        rename[stop_flag_col] = "_stop_flag"
    if inter_col is not None:
        rename[inter_col] = "_intersection_flag"
    df = df.rename(columns=rename)
    df["_t"] = timestamp_to_seconds(df["_t_raw"], time_col)
    df["speed_kmh"] = speed_to_kmh(df["speed_kmh"], speed_col)
    df["speed_limit_kmh"] = pd.to_numeric(df["speed_limit_kmh"], errors="coerce").map(canonicalize_limit)
    df = df.dropna(subset=["trip_id", "_t", "speed_kmh", "speed_limit_kmh"]).copy()
    df = df.sort_values(["trip_id", "_t"], kind="mergesort").reset_index(drop=True)
    df["_eligible"] = df["speed_kmh"] >= MIN_FREEFLOW_SPEED_KMH
    if "_stop_dist" in df.columns:
        df["_eligible"] &= ~(pd.to_numeric(df["_stop_dist"], errors="coerce").abs() < STOP_SIGN_EXCLUDE_RADIUS_M)
    if "_stop_flag" in df.columns:
        df["_eligible"] &= ~boolish(df["_stop_flag"])
    if "_intersection_flag" in df.columns:
        df["_eligible"] &= ~boolish(df["_intersection_flag"])
    diag["rows_basic_freeflow"] = int(df["_eligible"].sum())
    df["_iqr_inlier"] = True
    if USE_IQR_OUTLIER_FILTER:
        for _, g in df[df["_eligible"]].groupby("speed_limit_kmh"):
            vals = g["speed_kmh"].dropna()
            if len(vals) < 4:
                continue
            q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
            lo, hi = q1 - IQR_MULTIPLIER * (q3 - q1), q3 + IQR_MULTIPLIER * (q3 - q1)
            df.loc[g.index, "_iqr_inlier"] = df.loc[g.index, "speed_kmh"].between(lo, hi)
    df["_eligible"] &= df["_iqr_inlier"]
    diag["rows_iqr_freeflow"] = int(df["_eligible"].sum())
    diag["status"] = "ok"
    return df, diag


# ---------------------------------------------------------------- ordered drop
def prefix_drop(x: np.ndarray) -> np.ndarray:
    """pa[i] = largest drop x[j] - min(x[j+1:]) over j <= i (>= 0); pa[-1] = overall."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return np.zeros(n)
    suf = np.minimum.accumulate(x[::-1])[::-1]
    g = x[:-1] - suf[1:]
    pa = np.maximum(np.maximum.accumulate(g), 0.0)
    return np.r_[pa, pa[-1]]


def split_drop(v, k: int) -> float:
    """Largest ordered drop v(t1) - v(t2), t1 < t2, with t1 among the first k samples."""
    v = np.asarray(v, float)
    n = len(v)
    if n < 2 or k < 1:
        return 0.0
    suf = np.minimum.accumulate(v[::-1])[::-1]
    g = v[:-1] - suf[1:]
    return float(max(0.0, np.max(g[:min(k, n - 1)])))


def windows(df: pd.DataFrame, need: dict) -> pd.DataFrame:
    """Free-flow windows matching the needed (limit, n) -> {k} combinations.

    Rows: (limit, n, dur, k, d3). Windows start every CONTROL_START_STRIDE_S inside
    unbroken runs of eligible rows of one trip and one posted limit.
    """
    rows = []
    if df.empty:
        return pd.DataFrame(columns=["limit", "n", "dur", "k", "d3"])
    diffs = [np.diff(g["_t"].to_numpy(float)) for _, g in df.groupby("trip_id", sort=False) if len(g) >= 2]
    odt = np.nanmedian(np.concatenate(diffs)) if diffs else np.nan
    if not np.isfinite(odt) or odt <= 0:
        odt = 0.08
    stride = max(1, int(round(CONTROL_START_STRIDE_S / odt)))
    for (_, lim), g in df.groupby(["trip_id", "speed_limit_kmh"], sort=False):
        lim = float(lim)
        nk = defaultdict(set)
        for (l, n), ks in need.items():
            if l == lim or l == "ANY":
                nk[n] |= ks
        if not nk:
            continue
        g = g.reset_index(drop=True)
        t = g["_t"].to_numpy(float)
        v = g["speed_kmh"].to_numpy(float)
        ok = g["_eligible"].to_numpy(bool)
        dt = np.diff(t)
        pos = dt[np.isfinite(dt) & (dt > 0)]
        maxgap = max(MIN_ABSOLUTE_GAP_LIMIT_S, MAX_GAP_MULTIPLIER * (float(np.median(pos)) if len(pos) else odt))
        valid = ok & np.isfinite(v) & np.isfinite(t)
        s0 = 0
        while s0 < len(g):
            while s0 < len(g) and not valid[s0]:
                s0 += 1
            if s0 >= len(g):
                break
            e0 = s0 + 1
            while e0 < len(g) and valid[e0]:
                gap = t[e0] - t[e0 - 1]
                if not np.isfinite(gap) or gap <= 0 or gap > maxgap:
                    break
                e0 += 1
            for n, ks in nk.items():
                if n < 2 or e0 - s0 < n:
                    continue
                for s in range(s0, e0 - n + 1, stride):
                    dur = float(t[s + n - 1] - t[s])
                    if dur <= 0:
                        continue
                    pa = prefix_drop(v[s:s + n])
                    for k in ks:
                        rows.append((lim, n, dur, k, max(0.0, pa[min(k, n) - 1])))
            s0 = max(e0 + 1, s0 + 1)
    return pd.DataFrame(rows, columns=["limit", "n", "dur", "k", "d3"])


# ---------------------------------------------------------------- classes
def low_class(zero_run_s: float, v_min_comb: float) -> str:
    """Low-speed classes; 'HIGH' = goes to the free-flow comparison."""
    if np.isfinite(zero_run_s) and zero_run_s >= FULL_STOP_MIN_S:
        return "full_stop"
    if (np.isfinite(zero_run_s) and zero_run_s > 0) or (np.isfinite(v_min_comb) and v_min_comb <= 0):
        return "brief_stop"
    if np.isfinite(v_min_comb) and v_min_comb <= ROLLING_STOP_CEIL_KMH:
        return "rolling_stop"
    if np.isfinite(v_min_comb):
        return "HIGH"
    return "unclassified"


def classify_high(hs: pd.DataFrame, W: pd.DataFrame, col: str) -> pd.DataFrame:
    """Compare each higher-speed encounter's D3 with its matched free-flow P50 (in place)."""
    for i, r in hs.iterrows():
        if not (r.n >= 2 and r.k >= 1):
            hs.at[i, f"tier_{col}"] = "single_sample_or_no_approach"
            hs.at[i, col] = "no_stop"
            continue
        tol = max(DURATION_TOLERANCE_FLOOR_S, DURATION_TOLERANCE_FRAC * r.dur)
        m = W[(W.n == r.n) & (W.k == r.k)]
        md = m[(m.dur - r.dur).abs() <= tol]
        ms = md[md.limit == r.limit]
        if len(ms) >= MIN_WIN:
            use, tier = ms, "same_limit"
        elif len(md) >= MIN_WIN:
            use, tier = md, "all_limits"
        elif len(m) >= MIN_WIN:
            use, tier = m, "participant_all_eligible"
        else:
            use, tier = m.iloc[0:0], "unresolved"
        ref = float(np.percentile(use.d3, 50)) if len(use) else np.nan
        hs.at[i, f"tier_{col}"] = tier
        hs.at[i, f"nwin_{col}"] = len(use)
        hs.at[i, f"ref_{col}"] = ref
        hs.at[i, col] = "unresolved" if not np.isfinite(ref) else ("moderate_deceleration" if r.D3 > ref else "no_stop")
    return hs


def encounter_drop_stats(hs: pd.DataFrame, w: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """n, k, dur, D3 for each higher-speed encounter from its -30..+20 m window rows.

    w: rows with encounter_id, hawkUtcTime_ms, window_dist_m, v (km/h).
    Returns (hs with n/k/dur/D3, need dict for windows()).
    """
    need = defaultdict(set)
    for i, r in hs.iterrows():
        tr = w[w.encounter_id == r.encounter_id]
        v = tr.v.to_numpy()
        d = tr.window_dist_m.to_numpy()
        t = tr.hawkUtcTime_ms.to_numpy() / 1000.0
        pre = np.where(d <= 0)[0]
        k = int(pre[-1] + 1) if len(pre) else 0
        hs.at[i, "n"] = len(v)
        hs.at[i, "k"] = k
        hs.at[i, "dur"] = float(t[-1] - t[0]) if len(v) > 1 else np.nan
        hs.at[i, "D3"] = split_drop(v, k)
        if len(v) >= 2 and k >= 1:
            L = float(r.limit) if pd.notna(r.limit) else -1
            need[(L, len(v))].add(k)
            need[("ANY", len(v))].add(k)
    return hs, need
