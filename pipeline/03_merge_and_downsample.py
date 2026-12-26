#!/usr/bin/env python3
"""
02_merge_and_downsample.py
==========================
Merges GPS + IMU parquet files and downsamples to 12.5 Hz CSVs.

Input:  GPS_DIR/  (*_gps_pipeline.parquet, *_imu_pipeline.parquet)
Output: MERGED_DIR/ (*_merged_12p5hz.csv)

Set STOP_SIGN_BASE_DIR (or STOP_SIGN_GPS_DIR / STOP_SIGN_MERGED_DIR)
before running.  See config/settings.py for all overrides.
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import GPS_DIR, IMU_ROT_DIR, MERGED_DIR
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
import re
import pandas as pd
import pyarrow.dataset as ds
from tqdm import tqdm

GPS_ROOT    = GPS_DIR      # GPS parquets:           *_gps_pipeline.parquet
IMU_ROOT    = IMU_ROT_DIR  # Rotated IMU parquets:   *_imu_pipeline.parquet
OUTPUT_ROOT = MERGED_DIR
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

TARGET_IMU_INTERVAL_MS = 80
GPS_MERGE_TOLERANCE_MS = 1500
IMU_BATCH_SIZE = 1_000_000

GPS_KEEP = [
    "hawkUtcTime_ms", "hawkUtcTime", "utc_datetime",
    "lat", "lon", "speed",
    "gps_angle_deg", "gps_fix", "gps_snr_avg", "gps_satellites",
    "ccan_speed_kmh", "ccan_brake_pct", "ccan_gas_pct", "ccan_wheel_deg",
    "ccan_left_indicator", "ccan_right_indicator", "ccan_seatbelt",
    "j1979_speed_kmh",
    "trip_id", "segment"
]

IMU_KEEP = [
    "hawkUtcTime_ms", "hawkUtcTime", "utc_datetime",
    # rotated columns from 02_imu_rotation.py (primary — used by KF)
    "accel_x_Rot", "accel_y_Rot", "accel_z_Rot",
    "gyro_x_Rot",  "gyro_y_Rot",  "gyro_z_Rot",
    # raw columns kept as fallback
    "accelX", "accelY", "accelZ",
    "gyroX",  "gyroY",  "gyroZ",
    "trip_id", "segment"
]


def safe_cols(cols_available, cols_wanted):
    return [c for c in cols_wanted if c in cols_available]


def load_participant_ids(gps_root: Path, imu_root: Path):
    gps_files = sorted(gps_root.glob("*_gps_pipeline.parquet"))
    gps_files = [f for f in gps_files if _pid_match(f.name.split('_')[0])]
    imu_files = sorted(imu_root.glob("*_imu_pipeline.parquet"))
    imu_files = [f for f in imu_files if _pid_match(f.name.split('_')[0])]

    gps_ids = {
        re.match(r"([CT]\d+)_gps_pipeline\.parquet", f.name).group(1)
        for f in gps_files
        if re.match(r"([CT]\d+)_gps_pipeline\.parquet", f.name)
    }
    imu_ids = {
        re.match(r"([CT]\d+)_imu_pipeline\.parquet", f.name).group(1)
        for f in imu_files
        if re.match(r"([CT]\d+)_imu_pipeline\.parquet", f.name)
    }
    return sorted(gps_ids & imu_ids)


def clean_gps(gps: pd.DataFrame) -> pd.DataFrame:
    gps = gps.copy()
    gps["hawkUtcTime_ms"] = pd.to_numeric(gps["hawkUtcTime_ms"], errors="coerce")
    gps = gps.dropna(subset=["hawkUtcTime_ms"])
    gps["hawkUtcTime_ms"] = gps["hawkUtcTime_ms"].astype("int64")

    if "lat" in gps.columns and "lon" in gps.columns:
        gps = gps.dropna(subset=["lat", "lon"], how="all")

    gps = gps.sort_values(["trip_id", "segment", "hawkUtcTime_ms"]).reset_index(drop=True)
    gps = gps.drop_duplicates(subset=["trip_id", "segment", "hawkUtcTime_ms"], keep="last")
    return gps


def add_missing_gps_columns(df: pd.DataFrame) -> pd.DataFrame:
    gps_cols = [
        "lat", "lon", "speed",
        "gps_angle_deg", "gps_fix", "gps_snr_avg", "gps_satellites",
        "ccan_speed_kmh", "ccan_brake_pct", "ccan_gas_pct", "ccan_wheel_deg",
        "ccan_left_indicator", "ccan_right_indicator", "ccan_seatbelt",
        "j1979_speed_kmh"
    ]
    for col in gps_cols:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def merge_one_group(imu_g: pd.DataFrame, gps_g: pd.DataFrame | None) -> pd.DataFrame:
    imu_g = imu_g.sort_values("hawkUtcTime_ms").copy()

    if gps_g is None or gps_g.empty:
        merged = imu_g.copy()
        merged = add_missing_gps_columns(merged)
        return merged

    gps_g = gps_g.sort_values("hawkUtcTime_ms").copy()

    merged = pd.merge_asof(
        imu_g,
        gps_g,
        on="hawkUtcTime_ms",
        direction="nearest",
        tolerance=GPS_MERGE_TOLERANCE_MS,
        suffixes=("", "_gps")
    )

    for col in ["trip_id", "segment", "hawkUtcTime", "utc_datetime"]:
        gps_col = f"{col}_gps"
        if gps_col in merged.columns:
            merged.drop(columns=[gps_col], inplace=True)

    return merged


def flush_group_rows(group_key, kept_rows, gps_groups, out_csv, wrote_header, pid):
    if not kept_rows:
        return wrote_header, 0

    imu_g = pd.DataFrame(kept_rows)
    gps_g = gps_groups.get(group_key)

    merged = merge_one_group(imu_g, gps_g)
    merged["participant_id"] = pid

    preferred_order = [
        "participant_id",
        "trip_id",
        "segment",
        "hawkUtcTime_ms",
        "hawkUtcTime",
        "utc_datetime",
        "lat", "lon", "speed",
        "gps_angle_deg", "gps_fix", "gps_snr_avg", "gps_satellites",
        "accelX", "accelY", "accelZ",
        "gyroX", "gyroY", "gyroZ",
        "ccan_speed_kmh", "ccan_brake_pct", "ccan_gas_pct", "ccan_wheel_deg",
        "ccan_left_indicator", "ccan_right_indicator", "ccan_seatbelt",
        "j1979_speed_kmh"
    ]
    ordered = [c for c in preferred_order if c in merged.columns]
    remaining = [c for c in merged.columns if c not in ordered]
    merged = merged[ordered + remaining]

    merged.to_csv(
        out_csv,
        mode="w" if not wrote_header else "a",
        header=not wrote_header,
        index=False
    )

    return True, len(merged)


def process_participant(pid: str):
    gps_path = GPS_ROOT / f"{pid}_gps_pipeline.parquet"
    imu_path = IMU_ROOT / f"{pid}_imu_pipeline.parquet"
    out_csv = OUTPUT_ROOT / f"{pid}_merged_12p5hz.csv"

    print(f"\nProcessing {pid}")

    # Load GPS fully: manageable size
    gps_cols_available = pd.read_parquet(gps_path, engine="pyarrow").columns.tolist()
    gps_cols = safe_cols(gps_cols_available, GPS_KEEP)
    gps = pd.read_parquet(gps_path, columns=gps_cols, engine="pyarrow")
    gps = clean_gps(gps)

    print(f"  GPS rows after cleaning: {len(gps):,}")

    gps_groups = {(t, s): g for (t, s), g in gps.groupby(["trip_id", "segment"], sort=False)}

    # Stream IMU
    imu_dataset = ds.dataset(str(imu_path), format="parquet")
    imu_cols = safe_cols(imu_dataset.schema.names, IMU_KEEP)

    print(f"  Streaming IMU columns: {imu_cols}")
    print(f"  Output: {out_csv}")

    scanner = imu_dataset.scanner(columns=imu_cols, batch_size=IMU_BATCH_SIZE)

    wrote_header = False
    total_in = 0
    total_out = 0
    batch_idx = 0

    current_key = None
    current_bin = None
    kept_rows = []

    for record_batch in scanner.to_batches():
        batch_idx += 1
        imu_chunk = record_batch.to_pandas()

        if imu_chunk.empty:
            continue

        imu_chunk["hawkUtcTime_ms"] = pd.to_numeric(imu_chunk["hawkUtcTime_ms"], errors="coerce")
        imu_chunk = imu_chunk.dropna(subset=["hawkUtcTime_ms", "trip_id", "segment"])
        if imu_chunk.empty:
            continue

        imu_chunk["hawkUtcTime_ms"] = imu_chunk["hawkUtcTime_ms"].astype("int64")
        imu_chunk = imu_chunk.sort_values(["trip_id", "segment", "hawkUtcTime_ms"]).reset_index(drop=True)

        total_in += len(imu_chunk)

        print(f"  Batch {batch_idx}: {len(imu_chunk):,} IMU rows")

        for row in imu_chunk.itertuples(index=False):
            row_dict = row._asdict()
            key = (row_dict["trip_id"], row_dict["segment"])

            if current_key != key:
                wrote_header, n_written = flush_group_rows(
                    current_key, kept_rows, gps_groups, out_csv, wrote_header, pid
                )
                total_out += n_written
                kept_rows = []
                current_key = key
                current_bin = None

            t_ms = int(row_dict["hawkUtcTime_ms"])
            bin_id = t_ms // TARGET_IMU_INTERVAL_MS

            # keep first row in each 80 ms bin
            if current_bin != bin_id:
                kept_rows.append(row_dict)
                current_bin = bin_id

        print(f"    Running totals: input={total_in:,}, output={total_out:,}")

    # flush final group
    wrote_header, n_written = flush_group_rows(
        current_key, kept_rows, gps_groups, out_csv, wrote_header, pid
    )
    total_out += n_written

    print(f"  Final totals: input={total_in:,}, output={total_out:,}")
    if total_in > 0:
        print(f"  Retained: {100 * total_out / total_in:.2f}%")
    print(f"  Saved: {out_csv}")


def main():
    participant_ids = load_participant_ids(GPS_ROOT, IMU_ROOT)
if _PID_FILTER:
    participant_ids = [p for p in participant_ids if _pid_match(p)]
    print(f"Matched participants: {len(participant_ids)}")

    for pid in participant_ids:
        process_participant(pid)


if __name__ == "__main__":
    main()