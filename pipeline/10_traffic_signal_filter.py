#!/usr/bin/env python3
from __future__ import annotations
"""
10_traffic_signal_filter.py
Removes encounters at signalized intersections mislabelled as stop signs in OSM.
Input: WINDOWS_BEAR_DIR/
Output: WINDOWS_SIG_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_BEAR_DIR,
    WINDOWS_SIG_DIR,
    STOP_SIGNS_PKL,
    OSM_BASE,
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
traffic_signal_filter_v5c.py
=============================
Filter A — Traffic Signal False Positive Filter

Runs AFTER bearing_filter_v5c.py on the bearing-filtered keep files.
Flags encounters where the matched OSM stop sign node has traffic signal
tags in the PKL — these are signalized intersections mislabelled as stop
signs in OSM.

Logic (from notebook cell 99):
  1. Look up the matched sign node by ss_osm_id in the PKL
  2. If no direct match, find nearest sign node within 50m
  3. If node has tag_traffic_signals, tag_traffic_sign containing signal
     keywords, or tag_highway == traffic_signals → flag as traffic_signal_fp

Pipeline position:
  bearing_filter_v5c.py  →  THIS SCRIPT  →  classify_stop_windows_kf_filter.py

Inputs:  *_bearing_filtered_keep.csv
Outputs: *_signal_filtered_keep.csv   (encounters passing this filter)
         *_signal_filtered_removed.csv (encounters flagged as traffic_signal_fp)
"""


import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

KEEP_DIR = WINDOWS_BEAR_DIR
KEEP_GLOB = "*_bearing_filtered_keep.csv"

STOP_SIGNS_PKL_ = STOP_SIGNS_PKL

OUT_DIR = WINDOWS_SIG_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = SUMMARY_DIR / "traffic_signal_filter_v5c.log"

# Search radius for nearest-node fallback in PKL (tag-based)
SIGNAL_SEARCH_RADIUS_M = 50.0

# Radius for proximity-based signal check against traffic_signals CSV
SIGNAL_PROXIMITY_M = 30.0   # stop sign within 30m of a traffic signal → FP

# Traffic signal detection keywords (for PKL tag check)
SIGNAL_KEYWORDS = {"signal", "traffic_signal", "traffic_light", "semaphore"}

# Pre-built traffic signals + railway crossings CSV
SIGNALS_CSV = Path(
    str(OSM_BASE / "traffic_signals_railway_crossings.csv")
)


# ============================================================
# HELPERS
# ============================================================

def flog(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")


def get_pid(name: str) -> str:
    m = re.match(r"([A-Z]\d+)", name)
    return m.group(1) if m else Path(name).stem.split("_")[0]


def choose_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lmap = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lmap:
            return lmap[c.lower()]
    return None


def is_traffic_signal(row) -> bool:
    """Return True if PKL sign row has any traffic signal indicators."""
    ts = row.get("tag_traffic_signals")
    if pd.notna(ts) and str(ts).strip().lower() not in ("none", ""):
        return True
    tts = row.get("tag_traffic_sign", "")
    if pd.notna(tts) and any(k in str(tts).lower() for k in SIGNAL_KEYWORDS):
        return True
    hw = row.get("tag_highway", "")
    if pd.notna(hw) and "traffic_signal" in str(hw).lower():
        return True
    return False


# ============================================================
# LOAD STOP SIGNS
# ============================================================

def load_stop_signs() -> tuple[pd.DataFrame, cKDTree]:
    flog(f"Loading stop signs: {STOP_SIGNS_PKL}")
    ss = pickle.load(open(STOP_SIGNS_PKL, "rb"))
    flog(f"  {len(ss)} sign nodes loaded")
    n_signal = int(ss.apply(is_traffic_signal, axis=1).sum())
    flog(f"  Nodes with traffic signal tags: {n_signal}")
    coords_rad = np.radians(ss[["lat", "lon"]].values)
    tree = cKDTree(coords_rad)
    return ss, tree


def load_signals() -> cKDTree | None:
    """Load traffic signals CSV and build spatial index."""
    if not SIGNALS_CSV.exists():
        flog(f"  WARNING: signals CSV not found: {SIGNALS_CSV}")
        return None
    try:
        df = pd.read_csv(SIGNALS_CSV, low_memory=False)
        # Try common lat/lon column names
        lat_col = next((c for c in df.columns if c.lower() in ["lat","latitude"]), None)
        lon_col = next((c for c in df.columns if c.lower() in ["lon","lng","longitude"]), None)
        if lat_col is None or lon_col is None:
            flog(f"  WARNING: no lat/lon columns in {SIGNALS_CSV.name}, cols: {list(df.columns)[:10]}")
            return None
        df = df.dropna(subset=[lat_col, lon_col])
        coords_rad = np.radians(df[[lat_col, lon_col]].values)
        tree = cKDTree(coords_rad)
        flog(f"  Signals CSV loaded: {len(df):,} nodes from {SIGNALS_CSV.name}")
        return tree
    except Exception as e:
        flog(f"  WARNING: failed to load signals CSV: {e}")
        return None


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(
    fp: Path,
    ss: pd.DataFrame,
    tree: cKDTree,
    sig_tree: cKDTree | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:

    pid = get_pid(fp.name)
    df  = pd.read_csv(fp, low_memory=False)

    enc_col    = choose_col(df, ["enc_id_merged", "encounter_id", "ss_encounter_id"])
    osm_col    = choose_col(df, ["ss_osm_id", "window_ss_osm_id"])
    ss_lat_col = choose_col(df, ["ss_lat", "window_ss_lat"])
    ss_lon_col = choose_col(df, ["ss_lon", "window_ss_lon"])

    if enc_col is None:
        flog(f"  {pid}: SKIP — no encounter ID column")
        return df, pd.DataFrame(), {"pid": pid, "error": "no_enc_col"}

    n_total      = df[enc_col].dropna().nunique()
    n_signal_fp  = 0

    df["signal_filter_reason"] = "keep"

    # One representative row per encounter
    enc_rep = (
        df[df[enc_col].notna()]
        .groupby(enc_col, sort=False)
        .first()
        .reset_index()
    )

    radius_rad = SIGNAL_SEARCH_RADIUS_M / 6_371_000.0

    for _, enc in enc_rep.iterrows():
        enc_id     = enc[enc_col]
        mask       = df[enc_col] == enc_id
        osm_id_val = enc.get(osm_col) if osm_col else None
        ss_lat_val = enc.get(ss_lat_col) if ss_lat_col else None
        ss_lon_val = enc.get(ss_lon_col) if ss_lon_col else None

        # Look up sign node in PKL
        sign_row = None

        # 1. Direct match by osm_id
        if pd.notna(osm_id_val):
            try:
                match = ss[ss["osm_id"] == int(float(osm_id_val))]
                if len(match):
                    sign_row = match.iloc[0]
            except Exception:
                pass

        # 2. Nearest node fallback within 50m
        if sign_row is None and pd.notna(ss_lat_val) and pd.notna(ss_lon_val):
            q = np.radians([[ss_lat_val, ss_lon_val]])
            _, idxs = tree.query(q, k=5, distance_upper_bound=radius_rad)
            valid = idxs[0][idxs[0] < len(ss)]
            if len(valid):
                sign_row = ss.iloc[valid[0]]

        # Method 1: PKL tag check
        if sign_row is not None and is_traffic_signal(sign_row):
            df.loc[mask, "signal_filter_reason"] = "traffic_signal_fp"
            n_signal_fp += 1
            continue

        # Method 2: Proximity check — stop sign within SIGNAL_PROXIMITY_M
        # of a known traffic signal node
        if sig_tree is not None and pd.notna(ss_lat_val) and pd.notna(ss_lon_val):
            radius_sig = SIGNAL_PROXIMITY_M / 6_371_000.0
            q = np.radians([[float(ss_lat_val), float(ss_lon_val)]])
            dists, idxs = sig_tree.query(q, k=1, distance_upper_bound=radius_sig)
            # query with a single point returns shape (1,) arrays
            nearest = int(np.atleast_1d(idxs).flat[0])
            if nearest < sig_tree.n:
                df.loc[mask, "signal_filter_reason"] = "traffic_signal_fp"
                n_signal_fp += 1

    keep_mask  = df["signal_filter_reason"] == "keep"
    keep_df    = df[keep_mask].copy()
    removed_df = df[~keep_mask].copy()

    n_kept = df.loc[keep_mask, enc_col].dropna().nunique()

    stats = {
        "participant_id":   pid,
        "n_encounters_in":  n_total,
        "n_kept":           n_kept,
        "n_traffic_signal": n_signal_fp,
    }

    return keep_df, removed_df, stats


# ============================================================
# MAIN
# ============================================================

def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    flog("=" * 70)
    flog("TRAFFIC SIGNAL FILTER v5c  (Filter A)")
    flog(f"  Input  : {KEEP_DIR}")
    flog(f"  Output : {OUT_DIR}")
    flog(f"  Signs  : {STOP_SIGNS_PKL}")
    flog(f"  Search radius: {SIGNAL_SEARCH_RADIUS_M}m")
    flog("=" * 70)

    ss, tree = load_stop_signs()
    sig_tree  = load_signals()

    files = sorted(
        fp for fp in KEEP_DIR.glob(KEEP_GLOB)
        if not fp.name.startswith("ALL_")
    )
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    if not files:
        raise FileNotFoundError(f"No keep files found in {KEEP_DIR}")

    flog(f"\nFound {len(files)} files\n")

    all_stats = []

    for fp in files:
        pid = get_pid(fp.name)
        flog("=" * 70)
        flog(f"Processing {pid}")

        keep_df, removed_df, stats = process_file(fp, ss, tree, sig_tree)

        stem     = fp.name.replace("_bearing_filtered_keep.csv", "")
        out_keep = OUT_DIR / f"{stem}_signal_filtered_keep.csv"
        out_rem  = OUT_DIR / f"{stem}_signal_filtered_removed.csv"

        keep_df.to_csv(out_keep, index=False)
        if len(removed_df):
            removed_df.to_csv(out_rem, index=False)

        all_stats.append(stats)

        flog(f"  Encounters in      : {stats['n_encounters_in']}")
        flog(f"  Kept               : {stats['n_kept']}")
        flog(f"  traffic_signal_fp  : {stats['n_traffic_signal']}")
        flog(f"  Saved keep   : {out_keep.name}")
        if len(removed_df):
            flog(f"  Saved removed: {out_rem.name}")

    # ── Summary ───────────────────────────────────────────────────────────────
    stats_df    = pd.DataFrame(all_stats)
    summary_csv = SUMMARY_DIR / "ALL_signal_filter_summary_v5c.csv"
    stats_df.to_csv(summary_csv, index=False)

    flog("\n" + "=" * 70)
    flog("SUMMARY")
    flog("=" * 70)
    flog(f"{'PID':<8}  {'In':>6}  {'Kept':>6}  {'SigFP':>6}")
    flog("-" * 35)
    for _, r in stats_df.iterrows():
        flog(f"{r['participant_id']:<8}  {r['n_encounters_in']:>6}  "
             f"{r['n_kept']:>6}  {r['n_traffic_signal']:>6}")
    flog("-" * 35)
    totals = stats_df[["n_encounters_in", "n_kept", "n_traffic_signal"]].sum()
    flog(f"{'TOTAL':<8}  {int(totals['n_encounters_in']):>6}  "
         f"{int(totals['n_kept']):>6}  {int(totals['n_traffic_signal']):>6}")
    flog(f"\nSaved summary: {summary_csv}")
    flog("DONE")


if __name__ == "__main__":
    main()