#!/usr/bin/env python3
"""
03_imu_rotation.py
==================
Rotates raw IMU axes (accelX/Y/Z, gyroX/Y/Z) from sensor frame into
vehicle frame using gravity-vector calibration from stationary windows.

Run this BEFORE 02_merge_and_downsample.py if you want to use rotated
accel (accel_y_Rot) as the longitudinal input to the Kalman filter.
Set ACCEL_LONG_COL = "accel_y_Rot" in 04_kalman_filter_speed.py
after doing so.

If you skip this step, leave ACCEL_LONG_COL = "accelY" in
04_kalman_filter_speed.py (uses raw sensor axis).

Input:  GPS_DIR/ (*_imu_pipeline.parquet)
Output: IMU_ROT_DIR/ (*_imu_pipeline.parquet, with accel_x/y/z_Rot and
        gyro_x/y/z_Rot columns, downsampled to 12.5 Hz)
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import GPS_DIR, IMU_ROT_DIR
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

"""
cell1_imu_rotation.py  (memory-safe streaming version)
=======================================================
Rotates IMU accel+gyro from sensor frame to vehicle frame for all
participants. Reads pipeline_inputs/*_imu_pipeline.parquet files.

Memory strategy:
  - Calibration (gravity + gyro bias): reads only needed columns
  - Rotation: streams file in 500K-row batches via pyarrow iter_batches
    so peak RAM stays low regardless of file size.
  - Output: streams directly to parquet via ParquetWriter
  # Open a new terminal, activate env, set library path
conda activate batch_env
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

python pipeline/03_imu_rotation.py

Key changes from original Cell 1:
  - ACCEL_SCALE = GYRO_SCALE = 1.0 (values already physical units)
  - read_parquet instead of read_csv
  - Streaming rotation instead of full-file load
  - Output saved to pipeline_imu_rotated/ not in-place
"""

import gc, os, sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from tqdm.auto import tqdm

# ── CONFIG ────────────────────────────────────────────────────────────────────
RAW_DIR = GPS_DIR
OUT_DIR = IMU_ROT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

ACCEL_COLS = ["accelX", "accelY", "accelZ"]
GYRO_COLS  = ["gyroX",  "gyroY",  "gyroZ"]

# IMU pipeline parquets were scaled with 9.80665/16384 (±2g assumption)
# but the device uses ±8g range → correct scale is 9.80665/4096
# Correction factor = 16384/4096 = 4.0
# Gyro scale 1/131.072 is correct for ±250dps — keep as-is (bias subtracted anyway)
ACCEL_SCALE_MPS2 = 4.0   # rescale accel from wrong ±2g to correct ±8g
GYRO_SCALE_DPS   = 1.0   # gyro already correct

# Calibration params
# Widened to 8-300s: some trips have a long pre-drive idle block (up to
# ~250s observed) before the vehicle starts moving, which is clean
# calibration data but was previously excluded by a 120s cap.
ZERO_SPEED_MIN_S  = 8
ZERO_SPEED_MAX_S  = 300
MID_WINDOW_HALF_S = 5

# Streaming batch size — ~200MB per batch safe for 8GB RAM
BATCH_SIZE = 500_000

# Output rotation column names
ACCEL_ROT_COLS = ["accel_x_Rot", "accel_y_Rot", "accel_z_Rot"]
GYRO_ROT_COLS  = ["gyro_x_Rot",  "gyro_y_Rot",  "gyro_z_Rot"]


# ── ROTATION MATRIX ───────────────────────────────────────────────────────────
def rotation_matrix_from_gravity(g_vec: np.ndarray) -> np.ndarray:
    g        = g_vec / np.linalg.norm(g_vec)
    z_target = np.array([0.0, 0.0, 1.0])
    v = np.cross(g, z_target)
    s = np.linalg.norm(v)
    c = np.dot(g, z_target)
    if s < 1e-10:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    vx = np.array([
        [0,    -v[2],  v[1]],
        [v[2],  0,    -v[0]],
        [-v[1], v[0],  0   ]
    ])
    return np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s * s))


# ── CALIBRATION ───────────────────────────────────────────────────────────────
# Max zero-speed rows to collect for calibration.
# Gravity vector converges after ~500 samples.
# Set higher to ensure we reach usable windows deeper in the file.
MAX_CAL_ROWS = 50_000

def find_calibration_indices_and_samples(fp: Path):
    """
    Single-pass streaming calibration — reads only zero-speed rows.
    Stops early once MAX_CAL_ROWS collected to avoid OOM on large files.
    Returns (cal_indices, accel_array, gyro_array).
    """
    pf           = pq.ParquetFile(fp)
    schema_names = pf.schema_arrow.names
    has_gyro     = all(c in schema_names for c in GYRO_COLS)

    read_cols = ["speed", "hawkUtcTime"] + ACCEL_COLS
    if has_gyro:
        read_cols += GYRO_COLS

    # First pass: check if speed is frozen (≤3 unique non-NaN values)
    # If so, use accel magnitude to find stationary rows instead
    speed_sample = []
    for batch in pf.iter_batches(batch_size=100_000, columns=["speed"]):
        spd = pd.to_numeric(batch.to_pandas()["speed"], errors="coerce").dropna()
        speed_sample.extend(spd.tolist())
        if len(speed_sample) >= 10_000:
            break
    n_unique_speed = len(set(round(s, 1) for s in speed_sample))
    use_accel_fallback = n_unique_speed <= 3
    if use_accel_fallback:
        # Ensure accel cols are in read_cols
        for col in ACCEL_COLS:
            if col not in read_cols:
                read_cols.append(col)

    zero_chunks = []
    row_offset  = 0
    total_zero  = 0

    for batch in pf.iter_batches(batch_size=500_000, columns=read_cols):
        df = batch.to_pandas()
        df["_orig_idx"] = np.arange(row_offset, row_offset + len(df))
        row_offset += len(df)
        df["speed"] = pd.to_numeric(df["speed"], errors="coerce")

        if use_accel_fallback:
            # Use accel magnitude to find stationary rows
            accel = df[ACCEL_COLS].apply(pd.to_numeric, errors="coerce")
            mag   = np.sqrt(((accel * ACCEL_SCALE_MPS2)**2).sum(axis=1))
            zero_rows = df[(mag - 9.80665).abs() < 1.5].copy()
            zero_rows["speed"] = 0.0  # fake zero speed so rest of logic works
        else:
            zero_rows = df[df["speed"].fillna(1) == 0].copy()

        zero_chunks.append(zero_rows)
        total_zero += len(zero_rows)
        del df, batch
        gc.collect()
        if total_zero >= MAX_CAL_ROWS:
            break   # enough — gravity vector converges well before this

    if not zero_chunks:
        return [], np.empty((0, 3)), np.empty((0, 3))

    zero_df = pd.concat(zero_chunks, ignore_index=True)
    if len(zero_df) > MAX_CAL_ROWS:
        zero_df = zero_df.head(MAX_CAL_ROWS)
    del zero_chunks
    gc.collect()

    # Parse timestamps and find 20-30s stationary windows
    zero_df["_t"] = pd.to_datetime(zero_df["hawkUtcTime"], errors="coerce", utc=True)
    zero_df = zero_df.sort_values("_orig_idx").reset_index(drop=True)
    # If speed is all frozen/NaN, fall back to accel magnitude for zero-speed detection
    # Stationary: accel magnitude ≈ gravity (9.5 m/s² after our scale correction)
    # Moving: accel magnitude varies significantly from gravity
    speed_frozen = zero_df["speed"].nunique() <= 3  # ≤3 unique values = frozen
    if speed_frozen and all(c in zero_df.columns for c in ACCEL_COLS):
        # Use accel magnitude deviation from gravity as stationarity proxy
        accel = zero_df[ACCEL_COLS].apply(pd.to_numeric, errors="coerce")
        mag   = np.sqrt(((accel * ACCEL_SCALE_MPS2)**2).sum(axis=1))
        # Stationary = magnitude within 1 m/s² of gravity
        zero_df = zero_df[(mag - 9.80665).abs() < 1.0].copy()

    # Fallback: if speed is frozen (≤3 unique values), use accel magnitude
    # to identify stationary windows instead of speed == 0
    speed_frozen = zero_df["speed"].nunique() <= 3
    if speed_frozen and all(col in zero_df.columns for col in ACCEL_COLS):
        accel = zero_df[ACCEL_COLS].apply(pd.to_numeric, errors="coerce")
        mag   = np.sqrt(((accel * ACCEL_SCALE_MPS2)**2).sum(axis=1))
        # Stationary = accel magnitude within 1.5 m/s² of expected gravity
        zero_df = zero_df[(mag - 9.80665).abs() < 1.5].copy()

    zero_df["_gap"] = (zero_df["_t"].diff().dt.total_seconds().fillna(0) > 2).cumsum()

    cal_indices = []
    cal_accel   = []
    cal_gyro    = []

    for _, grp in zero_df.groupby("_gap"):
        dur = (grp["_t"].max() - grp["_t"].min()).total_seconds()
        if ZERO_SPEED_MIN_S <= dur <= ZERO_SPEED_MAX_S:
            mid_t  = grp["_t"].min() + pd.Timedelta(seconds=dur / 2)
            window = grp[
                (grp["_t"] >= mid_t - pd.Timedelta(seconds=MID_WINDOW_HALF_S)) &
                (grp["_t"] <= mid_t + pd.Timedelta(seconds=MID_WINDOW_HALF_S))
            ]
            cal_indices.extend(window["_orig_idx"].tolist())
            a = window[ACCEL_COLS].apply(pd.to_numeric, errors="coerce").dropna()
            if len(a):
                cal_accel.append(a.to_numpy(dtype=float))
            if has_gyro:
                g = window[GYRO_COLS].apply(pd.to_numeric, errors="coerce").dropna()
                if len(g):
                    cal_gyro.append(g.to_numpy(dtype=float))

    accel_arr = np.vstack(cal_accel) if cal_accel else np.empty((0, 3))
    gyro_arr  = np.vstack(cal_gyro)  if cal_gyro  else np.empty((0, 3))
    return cal_indices, accel_arr, gyro_arr


# ── STREAMING ROTATION ────────────────────────────────────────────────────────
def rotate_file_streaming(fp: Path, out_fp: Path,
                           R: np.ndarray,
                           gyro_bias: np.ndarray,
                           has_gyro: bool) -> int:
    """
    Stream fp in BATCH_SIZE batches, apply rotation, write to out_fp.
    Never holds more than one batch in RAM.
    Returns total rows written.
    """
    pf     = pq.ParquetFile(fp)
    writer = None
    total  = 0

    for batch in pf.iter_batches(batch_size=BATCH_SIZE):
        df = batch.to_pandas()

        # Accel rotation — apply scale correction first
        for c in ACCEL_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        accel = df[ACCEL_COLS].to_numpy(dtype=float) * ACCEL_SCALE_MPS2
        accel_rot = (R @ accel.T).T
        df["accel_x_Rot"] = accel_rot[:, 0]
        df["accel_y_Rot"] = accel_rot[:, 1]
        df["accel_z_Rot"] = accel_rot[:, 2]
        del accel, accel_rot

        # Gyro rotation + bias subtraction
        if has_gyro:
            for c in GYRO_COLS:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            gyro = df[GYRO_COLS].to_numpy(dtype=float)
            gyro_rot = (R @ gyro.T).T - gyro_bias
            df["gyro_x_Rot"] = gyro_rot[:, 0]
            df["gyro_y_Rot"] = gyro_rot[:, 1]
            df["gyro_z_Rot"] = gyro_rot[:, 2]
            del gyro, gyro_rot

        # Downsample to 12.5Hz: mean per 80ms bucket per trip
        # Raw IMU is ~100-1000Hz; old pipeline used 12.5Hz with averaging
        # Mean reduces noise vs first-sample
        df["hawkUtcTime_ms"] = pd.to_numeric(df["hawkUtcTime_ms"], errors="coerce")
        df["_bucket"] = (df["hawkUtcTime_ms"] // 80).astype("Int64")
        grp_cols = ["trip_id", "_bucket"] if "trip_id" in df.columns else ["_bucket"]
        df = df.sort_values("hawkUtcTime_ms")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        str_cols = [c for c in df.columns if c not in num_cols]
        agg = {c: "mean" for c in num_cols if c not in grp_cols}
        agg.update({c: "first" for c in str_cols if c not in grp_cols})
        df = df.groupby(grp_cols, sort=False).agg(agg).reset_index()
        df = df.drop(columns=["_bucket"])
        df = df.sort_values("hawkUtcTime_ms").reset_index(drop=True)

        # Stream-write
        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(str(out_fp), table.schema,
                                      compression="snappy")
        writer.write_table(table)
        total += len(df)
        del df, table, batch
        gc.collect()

    if writer:
        writer.close()
    return total


# ── MAIN ──────────────────────────────────────────────────────────────────────
files = sorted(RAW_DIR.glob("*_imu_pipeline.parquet"))
files = [f for f in files if _pid_match(f.name.split("_")[0])]
files = [f for f in files if not f.name.startswith(".")]
print(f"Found {len(files)} IMU parquet files\n")

results = []

for fp in tqdm(files, desc="IMU Rotation", unit="file"):
    fname  = fp.name
    pid    = fname.split("_")[0]
    out_fp = OUT_DIR / fname

    if out_fp.exists():
        print(f"  {pid}: SKIP (already exists)")
        results.append({"file": fname, "status": "✅ skipped"})
        continue

    size_mb = fp.stat().st_size / 1024**2
    print(f"\n{'='*50}\n  {pid}  ({size_mb:.0f} MB)\n{'='*50}")

    # Check required columns
    header    = pd.read_parquet(fp, columns=[]).columns  # metadata only
    # Re-read schema properly
    schema    = pq.read_schema(fp)
    col_names = schema.names
    has_accel = all(c in col_names for c in ACCEL_COLS)
    has_gyro  = all(c in col_names for c in GYRO_COLS)
    has_speed = "speed" in col_names
    has_time  = "hawkUtcTime" in col_names

    if not has_accel:
        print(f"  SKIP — missing accel columns")
        results.append({"file": fname, "status": "SKIP_NO_ACCEL"})
        continue
    if not has_speed or not has_time:
        print(f"  SKIP — missing speed or time columns")
        results.append({"file": fname, "status": "SKIP_NO_SPEED_OR_TIME"})
        continue

    # Steps 1-3: single-pass calibration (caps RAM at ~10MB regardless of file size)
    print(f"  Calibrating (single pass, max {MAX_CAL_ROWS:,} zero-speed rows)...")
    cal_indices, cal_accel, cal_gyro = find_calibration_indices_and_samples(fp)
    if not cal_indices:
        print(f"  SKIP — no stationary calibration windows found")
        results.append({"file": fname, "status": "SKIP_NO_CAL_WINDOWS"})
        continue
    print(f"  {len(cal_indices):,} calibration samples")

    # Gravity from accel
    gravity  = np.mean(cal_accel * ACCEL_SCALE_MPS2, axis=0) if len(cal_accel) else np.array([0, 0, 9.81])
    grav_mag = np.linalg.norm(gravity)
    grav_err = abs(grav_mag - 9.80665) / 9.80665 * 100
    R        = rotation_matrix_from_gravity(gravity)
    print(f"  Gravity: {grav_mag:.4f} m/s² (error {grav_err:.2f}%)")
    del cal_accel
    gc.collect()

    # Gyro bias
    gyro_bias = np.zeros(3)
    n_gyro    = len(cal_gyro)
    if has_gyro and n_gyro > 0:
        gyro_rot_cal = (R @ cal_gyro.T).T
        gyro_bias    = np.mean(gyro_rot_cal, axis=0)
        print(f"  Gyro bias: {np.linalg.norm(gyro_bias):.4f} dps")
    del cal_gyro, cal_indices
    gc.collect()

    # Step 4: stream rotation + write output
    print(f"  Rotating (streaming {BATCH_SIZE:,} rows/batch)...")
    tmp_fp = out_fp.with_suffix(".tmp.parquet")
    try:
        n_rows = rotate_file_streaming(fp, tmp_fp, R, gyro_bias, has_gyro)
        tmp_fp.rename(out_fp)
        out_mb = out_fp.stat().st_size / 1024**2
        print(f"  ✅ {n_rows:,} rows → {out_mb:.0f} MB")

        results.append({
            "file":              fname,
            "status":            "✅ OK",
            "n_rows":            n_rows,
            "gravity_mag_mps2":  round(grav_mag, 4),
            "gravity_error_pct": round(grav_err, 2),
            "n_gyro_cal":        n_gyro,
            "gyro_bias_mag_dps": round(float(np.linalg.norm(gyro_bias)), 4),
        })
    except Exception as e:
        tmp_fp.unlink(missing_ok=True)
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        results.append({"file": fname, "status": f"ERROR: {e}"})

    gc.collect()

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
results_df = pd.DataFrame(results)
out_csv    = OUT_DIR / "imu_rotation_summary.csv"
results_df.to_csv(out_csv, index=False)
print(f"Summary → {out_csv}\n")
print(results_df["status"].value_counts().to_string())

ok = results_df[results_df["status"].str.startswith("✅")]
print(f"\n✅ {len(ok)} files rotated")
if len(ok) and "gravity_mag_mps2" in ok.columns:
    ok_ok = ok[ok["status"] == "✅ OK"]
    if len(ok_ok):
        print(f"  gravity_mag: mean={ok_ok['gravity_mag_mps2'].mean():.4f} "
              f"min={ok_ok['gravity_mag_mps2'].min():.4f} "
              f"max={ok_ok['gravity_mag_mps2'].max():.4f}")
        print(f"  gyro_bias  : mean={ok_ok['gyro_bias_mag_dps'].mean():.4f} "
              f"min={ok_ok['gyro_bias_mag_dps'].min():.4f} "
              f"max={ok_ok['gyro_bias_mag_dps'].max():.4f}")