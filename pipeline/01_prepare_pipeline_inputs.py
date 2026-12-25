#!/usr/bin/env python3
from __future__ import annotations
"""
01_prepare_pipeline_inputs.py
Renames the clean per-participant source parquets into the two pipeline
input files that step 02 onwards expect. No merging or interpolation.
Input: SOURCE_DIR/  (<PID>_gps.parquet, <PID>_imu.parquet)
Output: GPS_DIR/    (<PID>_gps_pipeline.parquet, <PID>_imu_pipeline.parquet)
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    SOURCE_DIR,
    GPS_DIR,
)
# ─────────────────────────────────────────────────────────────────────────────

"""
prepare_pipeline_inputs.py
==========================
Prepares two pipeline-ready Parquet files per participant from the
clean source parquets, with NO data merging or interpolation:

  <GPS_DIR>/<PID>_gps_pipeline.parquet
      — GPS at ~1 Hz with pipeline column names
      — Columns: hawkUtcTime_ms, hawkUtcTime, lat, lon, speed,
                 gps_angle_deg, gps_fix, gps_snr_avg, gps_satellites,
                 ccan_speed_kmh, ccan_brake_pct, ccan_gas_pct,
                 ccan_wheel_deg, ccan_left_indicator, ccan_right_indicator,
                 ccan_seatbelt, j1979_speed_kmh, trip_id, segment

  <GPS_DIR>/<PID>_imu_pipeline.parquet
      — IMU at ~13 Hz with pipeline column names
      — GPS speed joined in by most recent timestamp (≤1000 ms) as sole GPS column
      — Columns: hawkUtcTime_ms, hawkUtcTime, accelX, accelY, accelZ,
                 gyroX, gyroY, gyroZ, speed, trip_id, segment

Design decisions:
  - GPS and IMU files are NEVER merged into one file — no forward-fill,
    no duplication, no corruption risk.
  - The only join is GPS speed (1 scalar column) into IMU rows for step 02
    (IMU rotation needs GPS speed to find stationary windows).
    This is a safe merge_asof (backward, ≤1 s) — at most 1 GPS value per
    ~13 IMU rows, no coordinate or rate inflation.
  - Column names match exactly what the later steps expect.
  - The IMU file is streamed in row-group batches, so peak RAM stays
    ~50 MB per batch regardless of file size.

Usage:
  python pipeline/01_prepare_pipeline_inputs.py                 # all participants in SOURCE_DIR
  python pipeline/01_prepare_pipeline_inputs.py --pid C003 T002 # specific participants
  python pipeline/01_prepare_pipeline_inputs.py --force         # redo existing files
"""

import argparse
import gc
import re
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────────────
N_WORKERS = 6   # I/O bound — keep modest

# GPS column rename: source parquet name → pipeline name
GPS_RENAME = {
    "utc_ms":              "hawkUtcTime_ms",
    "gps_lat":             "lat",
    "gps_lng":             "lon",
    "gps_speed_kmh":       "speed",
    "gps_angle_deg":       "gps_angle_deg",     # keep as-is
    "gps_fix":             "gps_fix",
    "gps_snr_avg":         "gps_snr_avg",
    "gps_satellites":      "gps_satellites",
    "ccan_speed_kmh":      "ccan_speed_kmh",
    "ccan_brake_pct":      "ccan_brake_pct",
    "ccan_gas_pct":        "ccan_gas_pct",
    "ccan_wheel_deg":      "ccan_wheel_deg",
    "ccan_left_indicator": "ccan_left_indicator",
    "ccan_right_indicator":"ccan_right_indicator",
    "ccan_seatbelt":       "ccan_seatbelt",
    "j1979_speed_kmh":     "j1979_speed_kmh",
    "trip_id":             "trip_id",
    "segment":             "segment",
    # utc_datetime handled separately below
}

# IMU column rename: source parquet name → pipeline name
IMU_RENAME = {
    "utc_ms":       "hawkUtcTime_ms",
    "accel_x_ms2":  "accelX",
    "accel_y_ms2":  "accelY",
    "accel_z_ms2":  "accelZ",
    "gyro_x_dps":   "gyroX",
    "gyro_y_dps":   "gyroY",
    "gyro_z_dps":   "gyroZ",
    "trip_id":      "trip_id",
    "segment":      "segment",
    # utc_datetime handled separately below
}


def discover_participants(source_dir: Path) -> list[str]:
    """Participants with both <PID>_gps.parquet and <PID>_imu.parquet."""
    gps = {m.group(1) for f in source_dir.glob("*_gps.parquet")
           if (m := re.match(r"(.+)_gps\.parquet$", f.name))}
    imu = {m.group(1) for f in source_dir.glob("*_imu.parquet")
           if (m := re.match(r"(.+)_imu\.parquet$", f.name))}
    return sorted(gps & imu)


def _add_hawk_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Add hawkUtcTime string column from hawkUtcTime_ms."""
    df["hawkUtcTime"] = pd.to_datetime(
        df["hawkUtcTime_ms"], unit="ms", utc=True
    ).dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    return df


def process_participant(pid: str, source_dir: Path, out_dir: Path,
                        force: bool = False) -> str:
    t0 = time.time()

    src_gps = source_dir / f"{pid}_gps.parquet"
    src_imu = source_dir / f"{pid}_imu.parquet"
    out_gps = out_dir / f"{pid}_gps_pipeline.parquet"
    out_imu = out_dir / f"{pid}_imu_pipeline.parquet"

    # Skip if already done
    if not force and out_gps.exists() and out_imu.exists():
        return f"  {pid}: SKIP (already exists)"

    if not src_gps.exists():
        return f"  {pid}: ERROR — source GPS parquet not found: {src_gps}"
    if not src_imu.exists():
        return f"  {pid}: ERROR — source IMU parquet not found: {src_imu}"

    out_dir.mkdir(parents=True, exist_ok=True)

    # ── GPS file ──────────────────────────────────────────────────────────────
    gps = pd.read_parquet(src_gps)

    # Rename columns
    gps = gps.rename(columns={
        k: v for k, v in GPS_RENAME.items() if k in gps.columns
    })

    # Add hawkUtcTime datetime string
    gps = _add_hawk_datetime(gps)

    # Sort by timestamp
    gps = gps.sort_values("hawkUtcTime_ms").reset_index(drop=True)

    # Verify no corruption: check lat/lon are in plausible range
    # Bounds cover all of Canada generously (41-62N, -141 to -52W)
    if "lat" in gps.columns and "lon" in gps.columns:
        valid_lat = gps["lat"].between(41, 62).mean()
        valid_lon = gps["lon"].between(-141, -52).mean()
        if valid_lat < 0.5 or valid_lon < 0.5:  # only warn if >50% out of range
            return (f"  {pid}: WARNING — suspicious coordinates "
                    f"(lat ok: {valid_lat:.1%}, lon ok: {valid_lon:.1%})")

    # Save GPS pipeline file
    gps.to_parquet(out_gps, index=False, engine="pyarrow",
                   compression="snappy")
    gps_rows = len(gps)
    gps_mb   = out_gps.stat().st_size / 1024**2

    # ── IMU file — true row-group streaming via pyarrow ───────────────────────
    # Never loads the full file. Iterates native parquet row groups, renames
    # columns, joins GPS speed, writes output incrementally.
    gps_speed_only = (gps[["hawkUtcTime_ms", "speed"]]
                      .dropna(subset=["speed"])
                      .sort_values("hawkUtcTime_ms")
                      .reset_index(drop=True))

    pf           = pq.ParquetFile(src_imu)
    writer       = None
    imu_rows     = 0
    speed_filled = 0

    for rg_batch in pf.iter_batches(batch_size=500_000):
        batch_df = rg_batch.to_pandas()

        # Rename columns to pipeline names
        batch_df = batch_df.rename(columns={
            k: v for k, v in IMU_RENAME.items() if k in batch_df.columns
        })

        # Add hawkUtcTime datetime string
        batch_df = _add_hawk_datetime(batch_df)

        # Sort within batch for merge_asof
        batch_df = batch_df.sort_values("hawkUtcTime_ms").reset_index(drop=True)

        # Join GPS speed — backward fill (most recent GPS at or before IMU ts)
        batch_df = pd.merge_asof(
            batch_df,
            gps_speed_only,
            on="hawkUtcTime_ms",
            direction="backward",
            tolerance=1000        # NaN if no GPS within 1 second
        )

        speed_filled += int(batch_df["speed"].notna().sum())
        imu_rows     += len(batch_df)

        # Stream-write row group to output parquet
        table = pa.Table.from_pandas(batch_df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(str(out_imu), table.schema,
                                      compression="snappy")
        writer.write_table(table)

        del batch_df, table, rg_batch
        gc.collect()

    if writer:
        writer.close()

    speed_fill_rate = speed_filled / max(imu_rows, 1)
    imu_mb = out_imu.stat().st_size / 1024**2

    return (
        f"  {pid}: "
        f"GPS {gps_rows:,}r {gps_mb:.1f}MB | "
        f"IMU {imu_rows:,}r {imu_mb:.1f}MB | "
        f"GPS speed fill {speed_fill_rate:.1%} | "
        f"{time.time()-t0:.1f}s"
    )


def _worker(args: tuple) -> str:
    pid, source_dir, out_dir, force = args
    try:
        return process_participant(pid, source_dir, out_dir, force)
    except Exception as e:
        return f"  {pid}: FATAL — {e}\n{traceback.format_exc()}"


def main():
    parser = argparse.ArgumentParser(description="Prepare <PID>_gps/_imu_pipeline.parquet inputs.")
    parser.add_argument("--pid", "--pids", "--participants", nargs="*", dest="pids",
                        default=None, metavar="PID",
                        help="Process only these participant IDs (e.g. --pid C001). "
                             "Default: all participants found in SOURCE_DIR.")
    parser.add_argument("--source", default=str(SOURCE_DIR))
    parser.add_argument("--out",    default=str(GPS_DIR))
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    parser.add_argument("--force",  action="store_true")
    args = parser.parse_args()

    source_dir = Path(args.source)
    out_dir    = Path(args.out)
    targets    = args.pids or discover_participants(source_dir)
    jobs       = [(pid, source_dir, out_dir, args.force) for pid in targets]

    t_start = time.time()
    print(f"Participants : {targets}")
    print(f"Source dir   : {source_dir}")
    print(f"Output dir   : {out_dir}")
    print(f"Workers      : {args.workers}")
    print(f"Force redo   : {args.force}\n")

    if args.workers == 1:
        for job in jobs:
            print(_worker(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, job): job[0] for job in jobs}
            for fut in as_completed(futures):
                print(fut.result(), flush=True)

    print(f"\nAll done in {time.time()-t_start:.1f}s")
    print(f"Output → {out_dir}")
    print("Next: python pipeline/02_imu_rotation.py")


if __name__ == "__main__":
    main()
