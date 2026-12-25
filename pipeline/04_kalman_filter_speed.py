#!/usr/bin/env python3
"""
04_kalman_filter_speed.py  —  LEGACY (use 04r_rebuild_speed.py)
==========================
DEPRECATED: kept only to reproduce earlier outputs. This filter restarts at
every ~10-s recording segment, reads overlapping segment rows twice and uses
each repeated 1 Hz GPS fix as many measurements, which produces speed jumps.
See docs/METHODS.md. Steps 15/17r/19 read this output only when
STOP_SIGN_SPEED_SOURCE=kf.

Applies a 1-D Kalman filter to GPS speed fused with longitudinal IMU
acceleration to produce a cleaner speed estimate (speed_kf_kmh).

Input:  MERGED_DIR/ (*_merged_12p5hz.csv)
Output: KF_SPEED_DIR/ (*_merged_12p5hz_with_kf_speed.csv)
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import MERGED_DIR, KF_SPEED_DIR
# ─────────────────────────────────────────────────────────────────────────────

import argparse as _ap
def _parse_pid_arg():
    p = _ap.ArgumentParser(add_help=False)
    p.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None,
                   metavar="PID",
                   help="Process only these participant IDs (e.g. --pid C001 C002). "
                        "Default: all participants found on disk.")
    args, _ = p.parse_known_args()
    return set(args.pids) if args.pids else None
_PID_FILTER = _parse_pid_arg()

def _pid_match(pid_str):
    """Return True if this participant should be processed."""
    if _PID_FILTER is None:
        return True
    return any(pid_str.upper().startswith(p.upper()) or p.upper() in pid_str.upper()
               for p in _PID_FILTER)


from pathlib import Path
import numpy as np
import pandas as pd

# =========================================================
# CONFIG
# =========================================================

INPUT_DIR  = MERGED_DIR
OUTPUT_DIR = KF_SPEED_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILE_GLOB = "*_merged_12p5hz.csv"

# Choose the longitudinal acceleration column to use.
# Examples:
#   "accelY"
#   "accel_y_Rot"
ACCEL_LONG_COL = "accel_y_Rot"  # rotated longitudinal accel from 02_imu_rotation.py

# Existing speed column used as GPS measurement (km/h)
GPS_SPEED_COL = "speed"

# Optional grouping columns for resetting the filter at trip boundaries
GROUP_COLS = ["participant_id", "trip_id", "segment"]

# Time column
TIME_COL = "hawkUtcTime_ms"

# Output columns
OUT_SPEED_MS = "speed_kf_ms"
OUT_SPEED_KMH = "speed_kf_kmh"

# Kalman tuning
# Process noise controls how much you trust acceleration-driven prediction.
# Measurement noise controls how much you trust GPS speed measurements.
Q_BASE = 0.25          # process noise base
R_GPS = 1.5 ** 2       # GPS speed measurement variance in (m/s)^2

# Clamp range for speed
MIN_SPEED_MS = 0.0
MAX_SPEED_MS = 55.0    # ~198 km/h

# If large time gap, reinitialize filter
MAX_DT_S = 2.0

# =========================================================
# CORE FILTER
# =========================================================

def kalman_speed_1d(
    df: pd.DataFrame,
    time_col: str,
    accel_col: str,
    gps_speed_col: str,
) -> pd.DataFrame:
    """
    1D Kalman filter for speed:
        state: speed (m/s)
        prediction: v_k = v_{k-1} + a_long * dt
        measurement: GPS speed (m/s), when available
    """

    out = df.copy()

    t_ms = pd.to_numeric(out[time_col], errors="coerce").to_numpy(dtype=float)
    a_long = pd.to_numeric(out[accel_col], errors="coerce").to_numpy(dtype=float)
    gps_kmh = pd.to_numeric(out[gps_speed_col], errors="coerce").to_numpy(dtype=float)

    gps_ms = gps_kmh / 3.6

    n = len(out)
    v_filt = np.full(n, np.nan, dtype=float)

    if n == 0:
        out[OUT_SPEED_MS] = v_filt
        out[OUT_SPEED_KMH] = v_filt * 3.6
        return out

    # Initialize from first valid GPS speed if possible
    first_valid_gps = np.where(np.isfinite(gps_ms))[0]
    if len(first_valid_gps) > 0:
        i0 = first_valid_gps[0]
        v = max(MIN_SPEED_MS, min(MAX_SPEED_MS, gps_ms[i0]))
        P = 2.0
    else:
        v = 0.0
        P = 5.0

    prev_t = t_ms[0] if np.isfinite(t_ms[0]) else np.nan

    for i in range(n):
        ti = t_ms[i]
        ai = a_long[i]
        zi = gps_ms[i]

        # Compute dt
        if i == 0 or not np.isfinite(ti) or not np.isfinite(prev_t):
            dt = 0.08
        else:
            dt = (ti - prev_t) / 1000.0
            if dt <= 0 or dt > MAX_DT_S:
                dt = 0.08

        prev_t = ti if np.isfinite(ti) else prev_t

        # Prediction
        a_use = ai if np.isfinite(ai) else 0.0
        v_pred = v + a_use * dt
        v_pred = max(MIN_SPEED_MS, min(MAX_SPEED_MS, v_pred))

        # Increase uncertainty with dt and acceleration magnitude
        Q = Q_BASE + 0.05 * abs(a_use) + 0.1 * dt
        P_pred = P + Q

        # Update with GPS speed if available
        if np.isfinite(zi):
            K = P_pred / (P_pred + R_GPS)
            v = v_pred + K * (zi - v_pred)
            P = (1.0 - K) * P_pred
        else:
            v = v_pred
            P = P_pred

        # Final clamp
        v = max(MIN_SPEED_MS, min(MAX_SPEED_MS, v))
        v_filt[i] = v

    out[OUT_SPEED_MS] = v_filt
    out[OUT_SPEED_KMH] = v_filt * 3.6
    return out


def process_one_file(csv_path: Path, output_dir: Path):
    print(f"\nProcessing: {csv_path.name}")
    df = pd.read_csv(csv_path)

    required = [TIME_COL, ACCEL_LONG_COL, GPS_SPEED_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"  Skipped. Missing columns: {missing}")
        return

    # Sort to ensure proper temporal order
    sort_cols = [c for c in GROUP_COLS if c in df.columns] + [TIME_COL]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    if all(c in df.columns for c in GROUP_COLS):
        parts = []
        for _, g in df.groupby(GROUP_COLS, sort=False, dropna=False):
            g2 = kalman_speed_1d(
                g,
                time_col=TIME_COL,
                accel_col=ACCEL_LONG_COL,
                gps_speed_col=GPS_SPEED_COL,
            )
            parts.append(g2)
        out = pd.concat(parts, axis=0).reset_index(drop=True)
    else:
        out = kalman_speed_1d(
            df,
            time_col=TIME_COL,
            accel_col=ACCEL_LONG_COL,
            gps_speed_col=GPS_SPEED_COL,
        )

    out_name = csv_path.stem + "_with_kf_speed.csv"
    out_path = output_dir / out_name
    out.to_csv(out_path, index=False)

    print(f"  Saved: {out_path}")
    print(f"  Added columns: {OUT_SPEED_MS}, {OUT_SPEED_KMH}")

    # Quick summary
    valid_gps = pd.to_numeric(out[GPS_SPEED_COL], errors="coerce")
    valid_kf = pd.to_numeric(out[OUT_SPEED_KMH], errors="coerce")
    print(f"  GPS rows: {valid_gps.notna().sum():,}")
    print(f"  KF rows:  {valid_kf.notna().sum():,}")


def main():
    files = sorted(INPUT_DIR.glob(FILE_GLOB))
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    print(f"Found {len(files)} files")

    for f in files:
        process_one_file(f, OUTPUT_DIR)

    print("\nDone.")


if __name__ == "__main__":
    main()