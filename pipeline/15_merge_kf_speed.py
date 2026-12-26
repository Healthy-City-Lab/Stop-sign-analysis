#!/usr/bin/env python3
from __future__ import annotations
"""
15_merge_kf_speed.py
Merges Kalman-filtered speed into final4 windows using timestamp join.
Input: WINDOWS_FINAL4_DIR/ + SPEED_DIR/ (step 04r speed by default; step 04 if STOP_SIGN_SPEED_SOURCE=kf)
Output: WINDOWS_FINAL4_KF_DIR/  (then step 15b -> WINDOWS_FINAL5_DIR/)
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_FINAL4_DIR,
    SPEED_DIR,
    WINDOWS_FINAL4_KF_DIR,
)
# ─────────────────────────────────────────────────────────────────────────────

import argparse as _ap
def _parse_pid_arg():
    p = _ap.ArgumentParser(add_help=False)
    p.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None,
                   metavar="PID",
                   help="Process only these participant IDs (e.g. --pid C001). "
                        "Default: all participants found on disk.")
    args, _ = p.parse_known_args()
    return set(args.pids) if args.pids else None
_PID_FILTER = _parse_pid_arg()

def _pid_match(pid_str):
    if _PID_FILTER is None:
        return True
    return any(pid_str.upper().startswith(p.upper()) for p in _PID_FILTER)

"""
merge_kf_speed_to_final4.py
=============================
Merges speed_kf_kmh from the Kalman filter output files into the
final4 encounter windows using hawkUtcTime_ms as the join key.

Input:
  stop_windows_v5c_final4/*_final4_keep.csv
  pipeline_inputs/merged_csv_downsampled_12p5hz_streaming/with_kf_speed/*_with_kf_speed.csv

Output:
  stop_windows_v5c_final4_kf/*_final4_kf_keep.csv
"""


import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

WINDOWS_DIR = WINDOWS_FINAL4_DIR
WINDOWS_GLOB = "*_final4_keep.csv"

KF_DIR = SPEED_DIR   # step 04r speed by default; step 04 if STOP_SIGN_SPEED_SOURCE=kf
KF_GLOB = "*_with_kf_speed.csv"

OUT_DIR = WINDOWS_FINAL4_KF_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

TIME_COL     = "hawkUtcTime_ms"
KF_COL_SRC   = "speed_kf_kmh"
KF_COL_OUT   = "speed_kf_kmh"

# Tolerance for timestamp merge (ms) — use merge_asof with this tolerance
MERGE_TOL_MS = 80   # 1 IMU frame at 12.5 Hz = 80ms


# ============================================================
# HELPERS
# ============================================================

def get_pid(name: str) -> str:
    m = re.match(r"([A-Z]\d+)", name)
    return m.group(1) if m else Path(name).stem.split("_")[0]


def flog(msg: str) -> None:
    print(msg, flush=True)


# ============================================================
# MAIN
# ============================================================

def main():
    # Build KF file index: pid → path
    kf_files = {get_pid(fp.name): fp for fp in sorted(KF_DIR.glob(KF_GLOB))}
    flog(f"KF files found: {len(kf_files)}")

    window_files = sorted(WINDOWS_DIR.glob(WINDOWS_GLOB))
    window_files = [f for f in window_files if _pid_match(f.name.split('_')[0])]
    flog(f"Window files found: {len(window_files)}")

    all_stats = []

    for fp in window_files:
        pid = get_pid(fp.name)

        if pid not in kf_files:
            flog(f"  {pid}: WARNING — no KF file found, skipping")
            continue

        flog(f"\nProcessing {pid}...")

        # Load window file
        df = pd.read_csv(fp, low_memory=False)
        n_rows_orig = len(df)

        if TIME_COL not in df.columns:
            flog(f"  {pid}: WARNING — no {TIME_COL} column, copying as-is")
            df.to_csv(OUT_DIR / fp.name.replace("_final4_keep", "_final4_kf_keep"), index=False)
            continue

        # Load KF file — only need timestamp + kf speed
        kf_df = pd.read_csv(kf_files[pid], usecols=lambda c: c in [TIME_COL, KF_COL_SRC],
                            low_memory=False)

        if KF_COL_SRC not in kf_df.columns:
            flog(f"  {pid}: WARNING — {KF_COL_SRC} not in KF file, skipping")
            continue

        # Convert timestamps to numeric
        df["_t"] = pd.to_numeric(df[TIME_COL], errors="coerce")
        kf_df["_t"] = pd.to_numeric(kf_df[TIME_COL], errors="coerce")

        df  = df.dropna(subset=["_t"]).copy()
        kf_df = kf_df.dropna(subset=["_t"]).sort_values("_t").reset_index(drop=True)

        # merge_asof: nearest KF speed within MERGE_TOL_MS
        df_sorted = df.sort_values("_t").reset_index(drop=True)
        merged = pd.merge_asof(
            df_sorted,
            kf_df[["_t", KF_COL_SRC]].rename(columns={KF_COL_SRC: KF_COL_OUT}),
            on="_t",
            tolerance=MERGE_TOL_MS,
            direction="nearest",
        )

        # Restore original row order
        merged = merged.sort_index()

        # Drop helper column
        merged = merged.drop(columns=["_t"])

        n_kf_filled  = merged[KF_COL_OUT].notna().sum()
        n_kf_missing = merged[KF_COL_OUT].isna().sum()

        out_name = fp.name.replace("_final4_keep.csv", "_final4_kf_keep.csv")
        out_path = OUT_DIR / out_name
        merged.to_csv(out_path, index=False)

        flog(f"  {pid}: {n_rows_orig} rows → {n_kf_filled} KF values merged "
             f"({n_kf_missing} missing) → {out_name}")

        all_stats.append({
            "participant_id": pid,
            "n_rows":         n_rows_orig,
            "n_kf_filled":    n_kf_filled,
            "n_kf_missing":   n_kf_missing,
            "pct_filled":     round(100 * n_kf_filled / max(n_rows_orig, 1), 1),
        })

    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(SUMMARY_DIR / "merge_kf_summary.csv", index=False)

    flog("\n" + "=" * 55)
    flog("SUMMARY")
    flog("=" * 55)
    flog(f"{'PID':<8}  {'Rows':>8}  {'KF Filled':>10}  {'Missing':>8}  {'Pct':>6}")
    flog("-" * 48)
    for _, r in stats_df.iterrows():
        flog(f"{r['participant_id']:<8}  {int(r['n_rows']):>8}  "
             f"{int(r['n_kf_filled']):>10}  {int(r['n_kf_missing']):>8}  "
             f"{r['pct_filled']:>5.1f}%")
    flog("-" * 48)
    totals = stats_df[["n_rows","n_kf_filled","n_kf_missing"]].sum()
    flog(f"{'TOTAL':<8}  {int(totals['n_rows']):>8}  "
         f"{int(totals['n_kf_filled']):>10}  {int(totals['n_kf_missing']):>8}  "
         f"{round(100*totals['n_kf_filled']/max(totals['n_rows'],1),1):>5.1f}%")
    flog(f"\nOutput: {OUT_DIR}")
    flog("DONE")


if __name__ == "__main__":
    main()