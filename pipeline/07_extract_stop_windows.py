#!/usr/bin/env python3
from __future__ import annotations
"""
07_extract_stop_windows.py
Memory-efficient 2-pass extraction of stop-sign approach windows.
Input:  STOPS_DIR/
Output: WINDOWS_RAW_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    STOPS_DIR,
    WINDOWS_RAW_DIR,
)
# ─────────────────────────────────────────────────────────────────────────────

import argparse as _ap
def _parse_pid_arg():
    p = _ap.ArgumentParser(add_help=False)
    p.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None,
                   metavar="PID",
                   help="Process only these participant IDs (e.g. --pid C101 C108). "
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
extract_stop_windows_v5c.py
===========================
Memory-efficient 2-pass extraction of stop-sign encounter windows.

Pass 1 — slim columns only:
  Reads only the columns needed to compute cumulative distance and build
  the anchor lookup. Computes per-trip odometry (speed x dt), finds the
  closest row per encounter (min ss_dist_m), stores anchor cum_dist.
  Deletes slim DataFrame after — only the lookup and cum_dist array remain.

Pass 2 — stream full CSV in chunks:
  For each chunk, checks which rows fall within [-PRE_M, +POST_M] of any
  anchor. Writes matching rows directly to CSV via csv.DictWriter.
  Never holds more than one chunk in RAM.

Input columns (from merged_12p5hz_with_mapmatch_stops_v5):
  participant_id, trip_id, segment, hawkUtcTime_ms, hawkUtcTime,
  utc_datetime, lat, lon, speed, gps_angle_deg, gps_fix, gps_snr_avg,
  gps_satellites, accelX, accelY, accelZ, gyroX, gyroY, gyroZ,
  ccan_speed_kmh, ccan_brake_pct, ccan_gas_pct, ccan_wheel_deg,
  ccan_left_indicator, ccan_right_indicator, ccan_seatbelt,
  j1979_speed_kmh, matched_osm_id, matched_lat, matched_lon,
  match_dist_m, mm_valid, road_name, maxspeed_kmh,
  ss_encounter, ss_osm_id, ss_way_id, ss_matched_way, ss_dist_m,
  ss_lat, ss_lon, ss_direction, ss_dir_mode, ss_encounter_id,
  ss_angle_diff, ss_link_method
"""


import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

INPUT_DIR  = STOPS_DIR
INPUT_GLOB = "*_merged_12p5hz_with_mapmatch_stops_v5.csv"

OUTPUT_DIR = WINDOWS_RAW_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_DIR = OUTPUT_DIR / "summaries"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

# Window around closest GPS approach row
PRE_M  = 30.0   # metres before closest approach row
POST_M = 20.0   # metres after  closest approach row

# Odometry
MAX_DT_S   = 5.0
DEFAULT_DT = 1.0 / 12.5

# Chunk sizes
CHUNK_SLIM = 1_000_000   # Pass 1: few columns, can be large

# All columns read in Pass 1 — no Pass 2 needed.
# Covers everything required by filter, classifier, and bearing filter.
SLIM_COLS = [
    # identity / time
    "participant_id", "trip_id", "segment",
    "hawkUtcTime_ms", "hawkUtcTime",
    # GPS
    "lat", "lon", "speed",
    # IMU (needed by KF classifier)
    "accelX", "accelY", "accelZ",
    "gyroX", "gyroY", "gyroZ",
    # stop-sign encounter
    "ss_encounter", "ss_encounter_id", "ss_dist_m",
    "ss_osm_id", "ss_way_id", "ss_lat", "ss_lon",
    "ss_direction", "ss_dir_mode", "ss_link_method",
    "ss_angle_diff", "ss_matched_way",
    # map-match
    "matched_osm_id", "matched_lat", "matched_lon",
    "match_dist_m", "mm_valid", "road_name", "maxspeed_kmh",
]

# Test one participant first if needed, e.g. {"C101"}
PARTICIPANT_WHITELIST = None


# ============================================================
# HELPERS
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


def pid_from_path(path: Path) -> str:
    return path.name.split("_")[0]


# ============================================================
# PASS 1: odometry + anchor lookup
# ============================================================

def pass1(fp: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict], list[str]]:
    """
    Returns:
      cum_dist   float32 [n_rows] in sorted (trip_id, hawkUtcTime) order
      trip_arr   [n_rows] trip IDs in sorted order
      orig_order int64   [n_rows] sorted_pos -> original file row index
      anchors    list of dicts, one per unique encounter
      all_cols   list of str, full column order from file header
      slim       DataFrame with all needed columns in sorted order
    """
    # peek full header
    header   = pd.read_csv(fp, nrows=0)
    all_cols = list(header.columns)
    del header

    present_slim = [c for c in SLIM_COLS if c in all_cols]

    # stream slim read
    chunks = []
    for chunk in pd.read_csv(
        fp, usecols=present_slim,
        chunksize=CHUNK_SLIM, low_memory=False, on_bad_lines="skip"
    ):
        chunks.append(chunk)
    slim = pd.concat(chunks, ignore_index=True)
    del chunks
    n = len(slim)

    # sort by (trip_id, hawkUtcTime)
    slim["hawkUtcTime"] = pd.to_datetime(slim["hawkUtcTime"], errors="coerce", utc=True)
    # Sort by hawkUtcTime_ms (integer ms) if available — more reliable ordering
    # than the datetime string which can have sub-ms precision collisions
    sort_time_col = "hawkUtcTime_ms" if "hawkUtcTime_ms" in slim.columns else "hawkUtcTime"
    slim = slim.sort_values(["trip_id", sort_time_col], kind="mergesort")
    orig_order = slim.index.values.astype(np.int64)
    slim = slim.reset_index(drop=True)

    trip_arr = slim["trip_id"].values

    # odometry: speed x dt per trip
    # Use hawkUtcTime_ms (integer milliseconds) for dt — more reliable than
    # parsing the datetime string which can have sub-millisecond precision issues
    if "hawkUtcTime_ms" in slim.columns:
        ts_sec = pd.to_numeric(slim["hawkUtcTime_ms"], errors="coerce").values / 1000.0
    else:
        ts_sec = slim["hawkUtcTime"].astype(np.int64).values / 1e9

    spd_raw = pd.to_numeric(slim["speed"], errors="coerce").values
    spd_ms  = np.where(np.isnan(spd_raw), 0.0, np.clip(spd_raw / 3.6, 0.0, None))

    cum = np.zeros(n, dtype=np.float64)
    for tid in np.unique(trip_arr):
        idx    = np.where(trip_arr == tid)[0]
        if len(idx) < 2:
            continue
        raw_dt = np.diff(ts_sec[idx])
        dt     = np.where((raw_dt > 0) & (raw_dt <= MAX_DT_S), raw_dt, DEFAULT_DT)
        step   = spd_ms[idx[:-1]] * dt
        cum[idx] = np.concatenate([[0.0], np.cumsum(step)])

    cum_dist = cum.astype(np.float32)

    # build anchor lookup
    anchors = []
    if "ss_encounter" in slim.columns and "ss_encounter_id" in slim.columns:
        flag     = slim["ss_encounter"].astype(str).str.lower().isin(["true", "1", "1.0"])
        enc_idx  = np.where(flag.values)[0]

        if len(enc_idx):
            enc_ids   = slim["ss_encounter_id"].values[enc_idx].astype(str)
            enc_cumd  = cum_dist[enc_idx]
            enc_trips = trip_arr[enc_idx]
            enc_dists = pd.to_numeric(
                slim["ss_dist_m"], errors="coerce"
            ).values[enc_idx] if "ss_dist_m" in slim.columns else np.full(len(enc_idx), np.nan)

            ss_meta_cols = [c for c in [
                "ss_osm_id", "ss_way_id", "ss_lat", "ss_lon",
                "ss_direction", "ss_dir_mode", "ss_link_method",
                "ss_angle_diff", "ss_matched_way",
                "matched_osm_id", "match_dist_m", "mm_valid", "maxspeed_kmh",
            ] if c in slim.columns]
            ss_vals = {c: slim[c].values[enc_idx] for c in ss_meta_cols}

            uniq_ids, inv = np.unique(enc_ids, return_inverse=True)
            for ui, uid in enumerate(uniq_ids):
                mask_ui  = inv == ui
                dists_ui = enc_dists[mask_ui]
                best_i   = (np.nanargmin(dists_ui)
                            if not np.all(np.isnan(dists_ui)) else 0)
                abs_i    = np.where(mask_ui)[0][best_i]

                entry = {
                    "enc_id":           uid,
                    "anchor_cum":       float(enc_cumd[abs_i]),
                    "enc_trip":         enc_trips[abs_i],
                    "anchor_ss_dist_m": float(enc_dists[abs_i])
                                        if np.isfinite(enc_dists[abs_i]) else float("nan"),
                }
                for c in ss_meta_cols:
                    entry[f"win_{c}"] = ss_vals[c][abs_i]
                anchors.append(entry)

    return cum_dist, trip_arr, orig_order, anchors, all_cols, slim


# ============================================================
# WRITE WINDOWS — no Pass 2 needed
# All required columns are already in slim read from Pass 1.
# ============================================================

def write_windows(
    slim: pd.DataFrame,
    cum_dist: np.ndarray,
    anchors: list[dict],
    out_path: Path,
) -> tuple[int, int]:
    """
    Uses the already-loaded slim DataFrame (which now contains all needed
    columns) to extract window rows and write to CSV.
    Returns (n_events_written, n_rows_written).
    """
    if not anchors or slim is None or len(slim) == 0:
        return 0, 0

    slim = slim.copy()
    slim["_cum_dist"] = cum_dist

    all_rows: list[pd.DataFrame] = []

    for ev in anchors:
        lo = ev["anchor_cum"] - PRE_M
        hi = ev["anchor_cum"] + POST_M

        mask = (
            (slim["_cum_dist"] >= lo) &
            (slim["_cum_dist"] <= hi) &
            (slim["trip_id"]   == ev["enc_trip"])
        )
        win = slim.loc[mask].copy()
        if win.empty:
            continue

        win["window_dist_m"]    = win["_cum_dist"] - ev["anchor_cum"]
        win["enc_id_merged"]    = ev["enc_id"]
        win["anchor_ss_dist_m"] = ev["anchor_ss_dist_m"]

        # attach ss metadata from anchor row (strip "win_" prefix)
        for k, v in ev.items():
            if k.startswith("win_"):
                col = k[4:]
                if col not in win.columns:
                    win[col] = v

        all_rows.append(win)

    if not all_rows:
        return 0, 0

    out_df = pd.concat(all_rows, ignore_index=True)

    # Sort by (enc_id_merged, hawkUtcTime) for clean output
    sort_cols = [c for c in ["enc_id_merged", "hawkUtcTime"] if c in out_df.columns]
    if sort_cols:
        out_df = out_df.sort_values(sort_cols).reset_index(drop=True)

    # Drop internal column
    out_df = out_df.drop(columns=["_cum_dist"], errors="ignore")

    # Put useful columns first
    front = [
        "participant_id", "trip_id", "enc_id_merged",
        "hawkUtcTime", "hawkUtcTime_ms", "window_dist_m",
        "anchor_ss_dist_m", "ss_encounter", "ss_encounter_id",
        "ss_dist_m", "ss_osm_id", "ss_way_id",
        "ss_direction", "ss_dir_mode", "ss_link_method",
        "lat", "lon", "speed",
        "accelX", "accelY", "accelZ",
        "gyroX", "gyroY", "gyroZ",
        "matched_osm_id", "match_dist_m", "mm_valid", "maxspeed_kmh",
    ]
    ordered = [c for c in front if c in out_df.columns] +               [c for c in out_df.columns if c not in front]
    out_df = out_df[ordered]

    out_df.to_csv(out_path, index=False)
    n_events = int(out_df["enc_id_merged"].nunique())
    return n_events, len(out_df)


# ============================================================
# SUMMARY
# ============================================================

def compute_summary(out_path: Path, pid: str) -> pd.DataFrame:
    if not out_path.exists() or out_path.stat().st_size == 0:
        return pd.DataFrame()

    want = ["enc_id_merged", "trip_id", "window_dist_m",
            "anchor_ss_dist_m", "ss_encounter", "ss_osm_id", "ss_way_id"]
    df = pd.read_csv(out_path, low_memory=False,
                     usecols=lambda c: c in want)

    rows = []
    for enc_id, grp in df.groupby("enc_id_merged", sort=False):
        d = pd.to_numeric(grp["window_dist_m"], errors="coerce")
        rows.append({
            "participant_id":           pid,
            "enc_id_merged":            enc_id,
            "trip_id":                  grp["trip_id"].iloc[0]
                                        if "trip_id" in grp.columns else np.nan,
            "ss_osm_id":                grp["ss_osm_id"].iloc[0]
                                        if "ss_osm_id" in grp.columns else np.nan,
            "ss_way_id":                grp["ss_way_id"].iloc[0]
                                        if "ss_way_id" in grp.columns else np.nan,
            "anchor_ss_dist_m":         pd.to_numeric(
                                            grp["anchor_ss_dist_m"], errors="coerce"
                                        ).iloc[0],
            "rows_in_window":           len(grp),
            "encounter_rows_in_window": int(
                grp["ss_encounter"].astype(str).str.lower()
                .isin(["true","1","1.0"]).sum()
            ) if "ss_encounter" in grp.columns else 0,
            "pre_coverage_m":  float(abs(d.min())) if d.notna().any() else 0.0,
            "post_coverage_m": float(d.max())      if d.notna().any() else 0.0,
            "min_window_dist_m": float(d.min())    if d.notna().any() else np.nan,
            "max_window_dist_m": float(d.max())    if d.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(fp: Path) -> dict:
    pid      = pid_from_path(fp)
    out_path = OUTPUT_DIR / f"{pid}_stop_windows_v5c.csv"
    sum_path = SUMMARY_DIR / f"{pid}_stop_window_summary_v5c.csv"

    # Skip if already done
    if out_path.exists() and sum_path.exists() and out_path.stat().st_size > 0:
        log(f"  SKIP {pid} — already done")
        return {"pid": pid, "events": -1, "rows": -1, "skipped": True}

    log(f"\n{'='*80}")
    log(f"Processing {pid}  ({fp.stat().st_size/1e6:.0f} MB)")

    cum_dist, trip_arr, orig_order, anchors, all_cols, slim = pass1(fp)
    log(f"  Pass 1 done: {len(anchors)} encounters")

    if not anchors:
        log("  No encounters — skipping")
        return {"pid": pid, "events": 0, "rows": 0}

    n_events, n_rows = write_windows(slim, cum_dist, anchors, out_path)
    del slim  # free memory after windows written
    log(f"  Windows written: {n_events} events | {n_rows:,} rows")
    log(f"  Saved: {out_path}")

    summary_df = compute_summary(out_path, pid)
    summary_df.to_csv(sum_path, index=False)

    if not summary_df.empty:
        good = summary_df[
            (summary_df["pre_coverage_m"]  >= 10.0) &
            (summary_df["post_coverage_m"] >=  5.0)
        ]
        log(f"  Coverage OK (>=10m pre, >=5m post): {len(good)} / {len(summary_df)}")

    return {"pid": pid, "events": n_events, "rows": n_rows}


# ============================================================
# MAIN
# ============================================================

def main():
    files = sorted(INPUT_DIR.glob(INPUT_GLOB))
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    log(f"Found {len(files)} files")

    if PARTICIPANT_WHITELIST is not None:
        files = [f for f in files if pid_from_path(f) in PARTICIPANT_WHITELIST]
        log(f"Whitelist active — {len(files)} files")

    master_summaries = []
    results = []

    for fp in files:
        result = process_file(fp)
        results.append(result)
        sum_path = SUMMARY_DIR / f"{result['pid']}_stop_window_summary_v5c.csv"
        if sum_path.exists():
            master_summaries.append(pd.read_csv(sum_path))

    if master_summaries:
        master      = pd.concat(master_summaries, ignore_index=True)
        master_path = SUMMARY_DIR / "ALL_stop_window_summary_v5c.csv"
        master.to_csv(master_path, index=False)
        total = len(master)
        good  = int(((master["pre_coverage_m"] >= 10.0) &
                     (master["post_coverage_m"] >=  5.0)).sum())
        log(f"\nMaster summary: {master_path}")
        log(f"Coverage OK: {good} / {total} ({100*good/total:.1f}%)")

    log(f"\n{'='*60}")
    log(f"{'PID':<8}  {'Events':>8}  {'Rows':>10}  {'Status':>8}")
    log("-" * 45)
    for r in results:
        if r.get("skipped"):
            log(f"{r['pid']:<8}  {'—':>8}  {'—':>10}  {'skipped':>8}")
        else:
            log(f"{r['pid']:<8}  {r['events']:>8}  {r['rows']:>10,}  {'ok':>8}")
    log("\nDONE")


if __name__ == "__main__":
    main()