#!/usr/bin/env python3
"""
04r_rebuild_speed.py
12.5 Hz speed from GPS + IMU (default speed for steps 15, 17r and 19).
Input:  MERGED_DIR/<PID>_merged_12p5hz.csv          (step 03 output)
Output: REBUILT_SPEED_DIR/<PID>_merged_12p5hz_with_kf_speed.csv
        REBUILT_SPEED_DIR/logs/<PID>_rebuild_log.csv  (one row per trip)

The output uses the same file name and column name (speed_kf_kmh) as step 04, so that
steps 15 and 17r read it without changes. Columns:
    hawkUtcTime_ms, trip_id, speed_kf_kmh (step 04r speed), gps_speed_kmh,
    a_fwd_imu_ms2, accel_bias_ms2 [, can_speed_kmh, can_brake_pct]
No positions are written.

Method: core/speed_rebuild.py. Validate on your own vehicles with
tools/validate_speed_vs_can.py before using speed derivatives.

Usage:
    python pipeline/04r_rebuild_speed.py                 # all participants
    python pipeline/04r_rebuild_speed.py --pid C001 C002
    python pipeline/04r_rebuild_speed.py --gps-lag 0.5   # fixed GPS latency (s)
    python pipeline/04r_rebuild_speed.py --force         # redo existing outputs
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import MERGED_DIR, REBUILT_SPEED_DIR  # noqa: E402
from core.speed_rebuild import RebuildParams, rebuild_file  # noqa: E402

MAX_PLAUSIBLE_KMH = 250.0   # any speed above this = processing error, file is not written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None, metavar="PID")
    ap.add_argument("--gps-lag", default="estimate", help="'estimate' (default) or a fixed latency in seconds")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    files = sorted(MERGED_DIR.glob("*_merged_12p5hz.csv"))
    if a.pids:
        want = {p.upper() for p in a.pids}
        files = [f for f in files if f.name.split("_")[0].upper() in want]
    if not files:
        print(f"No *_merged_12p5hz.csv files in {MERGED_DIR}")
        return
    out_dir = REBUILT_SPEED_DIR
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    lag = a.gps_lag if a.gps_lag == "estimate" else float(a.gps_lag)
    p = RebuildParams(gps_lag=lag)

    for fp in files:
        pid = fp.name.split("_")[0]
        out = out_dir / f"{pid}_merged_12p5hz_with_kf_speed.csv"
        if out.exists() and not a.force:
            print(f"{pid}: SKIP (already exists)")
            continue
        t0 = time.time()
        R, log = rebuild_file(fp, p)
        vmax = float(R.speed_kf_kmh.max()) if len(R) else float("nan")
        if vmax > MAX_PLAUSIBLE_KMH:
            print(f"{pid}: ERROR max speed {vmax:.0f} km/h > {MAX_PLAUSIBLE_KMH:.0f} - not written; check the log")
            log.to_csv(out_dir / "logs" / f"{pid}_rebuild_log.csv", index=False)
            continue
        tmp = out.with_suffix(".csv.partial")
        R.to_csv(tmp, index=False, float_format="%.4f")
        tmp.replace(out)
        log.to_csv(out_dir / "logs" / f"{pid}_rebuild_log.csv", index=False)
        n_skip = int(log.get("skipped", []).notna().sum()) if "skipped" in log else 0
        print(f"{pid}: {len(log)} trips ({n_skip} skipped), {len(R):,} rows, "
              f"missing speed {100 * R.speed_kf_kmh.isna().mean():.1f} %, max {vmax:.0f} km/h, "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
