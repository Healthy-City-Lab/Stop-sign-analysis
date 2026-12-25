#!/usr/bin/env python3
from __future__ import annotations
"""
09_bearing_filter.py
Bearing + wrong-approach direction filter.
Input: WINDOWS_FILT_DIR/
Output: WINDOWS_BEAR_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_FILT_DIR,
    WINDOWS_BEAR_DIR,
    STOP_SIGNS_PKL,
)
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
bearing_filter_v5b.py
=====================
Post-classification bearing filter for the v5b pipeline.

Runs AFTER filter_stop_windows_v5b and classification.
Reads the QC-kept window files and the stop sign PKL, then applies:

  FILTER B — Wrong Approach (2-way stop / multi-sign intersections)
    Condition: sign direction is NaN  AND  link_method suggests multiple
    signs at the intersection (node_member_multi_prox, proximity, or
    node_member_multi).
    Logic: look up ALL sign nodes within 30 m of the matched sign.
    Derive the signed approach bearings from (way_bearing + tag_direction).
    If the vehicle's GPS-derived bearing does NOT align with any of those
    signed approaches (within BEARING_TOL_DEG), the vehicle was on an
    unsigned approach → false positive.
    → filter_reason = 'wrong_approach_fp'

  FILTER C — Wrong Direction
    Condition: angle_diff > ANGLE_DIFF_FP_DEG  AND  bearing was reliably
    GPS-derived  AND  sign has a specific facing direction (forward/backward).
    Only applied to encounters NOT already caught by Filter B.
    → filter_reason = 'wrong_direction_fp'

Both filters:
  - Only applied to encounters that PASSED filter_stop_windows_v5b
    (i.e. keep_for_classification == True or already in the keep CSV).
  - Write a new keep CSV with the additional filter_reason column.
  - Write a per-participant and overall summary.

Pipeline position:
  extract_stop_windows_v5b.py
        ↓
  filter_stop_windows_v5b.py   ← produces *_keep_for_classification_qc.csv
        ↓
  THIS SCRIPT                  ← produces *_keep_bearing_filtered.csv
        ↓
  classify_stop_windows_kf_filter.py

Inputs needed per encounter row:
  - window_ss_direction   (or ss_direction)  — OSM direction tag
  - window_ss_link_method (or ss_dir_mode / link_method) — how sign was linked
  - window_ss_osm_id      (or ss_osm_id)     — OSM node ID of the sign
  - window_ss_lat / window_ss_lon  OR  ss_lat / ss_lon  — sign coordinates
  - lat, lon              — vehicle GPS rows
  - window_dist_m         — signed distance from sign (negative = before)
  - speed                 — vehicle speed (km/h)
  - bearing               — pre-existing bearing column (optional fallback)
  - window_ss_angle_diff  — pre-computed angle diff (needed for Filter C)
  - window_ss_bearing_method — how angle_diff was computed (needed for Filter C)
"""


import json
import logging
import pickle
import re
import warnings
from math import atan2, cos, degrees, radians, sin
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG — adjust paths if needed
# ══════════════════════════════════════════════════════════════════════════════

# Input: QC-kept window files from filter_stop_windows_v5b
KEEP_DIR = WINDOWS_FILT_DIR
KEEP_GLOB = "*_stop_windows_v5c_keep_for_classification.csv"

# Stop sign PKL (same one used in associate_stop_signs)
STOP_SIGNS_PKL_ = STOP_SIGNS_PKL

# Output directory
OUT_DIR = WINDOWS_BEAR_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = SUMMARY_DIR / "bearing_filter_v5c.log"

# ── Filter B ──────────────────────────────────────────────────────────────────
BEARING_TOL_DEG = 45.0       # vehicle bearing must be within ±45° of any signed approach
MULTI_LINK_METHODS = {       # link methods that indicate multiple signs at intersection
    "node_member_multi_prox",
    "proximity",
    "node_member_multi",
}
NEARBY_SIGN_RADIUS_M = 30.0  # search radius for co-located sign nodes

# ── Filter C ──────────────────────────────────────────────────────────────────
APPLY_FILTER_C    = True
ANGLE_DIFF_FP_DEG = 90.0    # angle_diff > this → wrong direction FP

# ── GPS bearing computation ───────────────────────────────────────────────────
APPROACH_SPEED_MIN_KMH = 3.0  # only use rows where vehicle is actually moving
MIN_GPS_DISP_M         = 0.5  # minimum haversine displacement to trust bearing

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def flog(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")


def get_pid(name: str) -> str:
    m = re.match(r"([A-Z]\d+)", name)
    return m.group(1) if m else Path(name).stem.split("_")[0]


def circ_diff(a: float, b: float) -> float:
    """Smallest angular difference between two bearings (0–180°)."""
    d = abs(a - b) % 360
    return d if d <= 180 else 360 - d


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    R = 6_371_000.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * R * (a ** 0.5)


def haversine_bearing(lat1, lon1, lat2, lon2) -> float:
    """Bearing in degrees (0–360) from point 1 → point 2."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = sin(dlon) * cos(lat2)
    y = cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon)
    return degrees(atan2(x, y)) % 360


def bearing_from_direction(way_bearing: float, tag_direction) -> float | None:
    """
    Convert (way_bearing, tag_direction) to the compass bearing a vehicle
    must be travelling to be facing the sign.

    forward  → sign faces traffic approaching in digitisation direction
               → vehicle must be travelling way_bearing (sign faces them)
    backward → sign faces traffic travelling opposite to digitisation
               → vehicle must be travelling (way_bearing + 180) % 360
    both     → applies to all approaches — no constraint
    numeric  → direct compass bearing the vehicle should be travelling
    """
    if pd.isna(way_bearing):
        return None
    d = str(tag_direction).strip().lower() if pd.notna(tag_direction) else ""
    if d in ("", "nan", "none"):
        return None
    if d == "both":
        return None  # no directional constraint
    if d == "forward":
        return float(way_bearing) % 360
    if d == "backward":
        return (float(way_bearing) + 180) % 360
    try:
        return float(d) % 360
    except ValueError:
        pass
    card = {"n": 0, "ne": 45, "e": 90, "se": 135,
            "s": 180, "sw": 225, "w": 270, "nw": 315}
    if d in card:
        return float(card[d])
    return None


def choose_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lmap = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lmap:
            return lmap[c.lower()]
    return None


# ══════════════════════════════════════════════════════════════════════════════
# LOAD STOP SIGNS
# ══════════════════════════════════════════════════════════════════════════════

def load_stop_signs() -> tuple[pd.DataFrame, cKDTree]:
    flog(f"Loading stop signs: {STOP_SIGNS_PKL}")
    ss = pickle.load(open(STOP_SIGNS_PKL, "rb"))
    flog(f"  {len(ss)} sign nodes loaded")
    coords_rad = np.radians(ss[["lat", "lon"]].values)
    tree = cKDTree(coords_rad)
    return ss, tree


# ══════════════════════════════════════════════════════════════════════════════
# GPS BEARING DERIVATION
# ══════════════════════════════════════════════════════════════════════════════

def derive_vehicle_bearing(enc_df: pd.DataFrame) -> float | None:
    """
    Derive a GPS-based vehicle bearing from the approach portion of an
    encounter window (window_dist_m < 0, speed > threshold).
    Returns bearing in degrees (0–360) or None if not computable.
    """
    dist_col  = choose_col(enc_df, ["window_dist_m"])
    speed_col = choose_col(enc_df, ["speed", "speed_kmh"])
    lat_col   = choose_col(enc_df, ["lat", "latitude"])
    lon_col   = choose_col(enc_df, ["lon", "longitude"])

    if not all([dist_col, speed_col, lat_col, lon_col]):
        return None

    approach = enc_df[
        (pd.to_numeric(enc_df[dist_col], errors="coerce") < 0) &
        (pd.to_numeric(enc_df[speed_col], errors="coerce") > APPROACH_SPEED_MIN_KMH)
    ].copy()

    if len(approach) < 2:
        # fall back to full window
        approach = enc_df.copy()

    lats = pd.to_numeric(approach[lat_col], errors="coerce").dropna().values
    lons = pd.to_numeric(approach[lon_col], errors="coerce").dropna().values

    if len(lats) < 2:
        return None

    # Use first → last unique position
    for i in range(1, len(lats)):
        dist = haversine_m(lats[0], lons[0], lats[i], lons[i])
        if dist >= MIN_GPS_DISP_M:
            return haversine_bearing(lats[0], lons[0], lats[i], lons[i])

    return None


# ══════════════════════════════════════════════════════════════════════════════
# PER-FILE PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def process_file(
    fp: Path,
    ss: pd.DataFrame,
    tree: cKDTree,
) -> tuple[pd.DataFrame, dict]:
    pid = get_pid(fp.name)
    df  = pd.read_csv(fp, low_memory=False)

    # ── Resolve column names ──────────────────────────────────────────────────
    enc_col    = choose_col(df, ["enc_id_merged", "encounter_id", "ss_encounter_id"])
    dir_col    = choose_col(df, ["ss_direction", "ss_dir_mode", "window_ss_direction"])
    link_col   = choose_col(df, ["ss_link_method", "window_ss_link_method", "link_method"])
    osm_col    = choose_col(df, ["ss_osm_id", "window_ss_osm_id"])
    ss_lat_col = choose_col(df, ["ss_lat", "window_ss_lat"])
    ss_lon_col = choose_col(df, ["ss_lon", "window_ss_lon"])
    # For Filter C
    adiff_col  = choose_col(df, ["ss_angle_diff", "window_ss_angle_diff"])
    bmethod_col= choose_col(df, ["window_ss_bearing_method"])  # computed on-the-fly if missing

    if enc_col is None:
        flog(f"  {pid}: SKIP — no encounter ID column found")
        return df, {"pid": pid, "error": "no_enc_col"}

    n_total       = df[enc_col].dropna().nunique()
    n_wrong_app   = 0
    n_wrong_dir   = 0
    n_no_bearing  = 0
    n_skipped_dir = 0

    # Add output columns
    df["bearing_filter_reason"] = "keep"

    # One representative row per encounter for fast lookups
    enc_rep = (
        df[df[enc_col].notna()]
        .groupby(enc_col, sort=False)
        .first()
        .reset_index()
    )

    for _, enc in enc_rep.iterrows():
        enc_id = enc[enc_col]
        mask   = df[enc_col] == enc_id

        # ── Resolve sign direction and link method ────────────────────────────
        ss_dir  = enc.get(dir_col)  if dir_col  else None
        lm      = str(enc.get(link_col, "")).strip().lower() if link_col else ""
        osm_id  = enc.get(osm_col)  if osm_col  else None
        ss_lat  = enc.get(ss_lat_col) if ss_lat_col else None
        ss_lon  = enc.get(ss_lon_col) if ss_lon_col else None

        nan_dir = (pd.isna(ss_dir) or
                   str(ss_dir).strip().lower() in ("", "nan", "none"))
        is_multi = lm in MULTI_LINK_METHODS

        # ── FILTER B ─────────────────────────────────────────────────────────
        if nan_dir and is_multi:
            # Derive vehicle bearing from GPS trajectory
            enc_rows_df = df[mask].copy()
            veh_bear = None

            # Try pre-existing bearing column first
            bear_col = choose_col(enc_rows_df, ["bearing"])
            if bear_col:
                bvals = pd.to_numeric(
                    enc_rows_df[bear_col], errors="coerce"
                ).dropna()
                bvals = bvals[bvals > 1.0]  # exclude 0 (frozen/north ambiguity)
                if len(bvals):
                    veh_bear = float(bvals.median())

            # GPS fallback
            if veh_bear is None:
                veh_bear = derive_vehicle_bearing(enc_rows_df)

            if veh_bear is None:
                n_no_bearing += 1
                # Cannot evaluate Filter B — leave as keep
            else:
                # Find sign location for spatial query
                query_lat = ss_lat
                query_lon = ss_lon

                # Fall back to vehicle GPS if sign coords missing
                if pd.isna(query_lat) or pd.isna(query_lon):
                    lat_c = choose_col(enc_rows_df, ["lat", "latitude"])
                    lon_c = choose_col(enc_rows_df, ["lon", "longitude"])
                    if lat_c and lon_c:
                        lats = pd.to_numeric(enc_rows_df[lat_c], errors="coerce").dropna()
                        lons = pd.to_numeric(enc_rows_df[lon_c], errors="coerce").dropna()
                        if len(lats):
                            query_lat = float(lats.median())
                            query_lon = float(lons.median())

                if pd.notna(query_lat) and pd.notna(query_lon):
                    radius_rad = NEARBY_SIGN_RADIUS_M / 6_371_000.0
                    q = np.radians([[query_lat, query_lon]])
                    _, idxs = tree.query(q, k=20, distance_upper_bound=radius_rad)
                    nearby_idxs = idxs[0][idxs[0] < len(ss)]
                    nearby_signs = ss.iloc[nearby_idxs]

                    # Collect all valid signed approach bearings
                    approach_bearings = []
                    for _, ns in nearby_signs.iterrows():
                        b = bearing_from_direction(
                            ns.get("way_bearing"), ns.get("tag_direction")
                        )
                        if b is not None:
                            approach_bearings.append(b)

                    if approach_bearings:
                        aligned = any(
                            circ_diff(veh_bear, ab) <= BEARING_TOL_DEG
                            for ab in approach_bearings
                        )
                        if not aligned:
                            df.loc[mask, "bearing_filter_reason"] = "wrong_approach_fp"
                            n_wrong_app += 1
                            continue  # skip Filter C for this encounter

        # ── FILTER C ─────────────────────────────────────────────────────────
        # Fires when sign has a specific direction (forward/backward) and
        # vehicle bearing doesn't align. Uses pre-computed ss_angle_diff if
        # available, otherwise computes bearing on the fly from GPS.
        if APPLY_FILTER_C:
            if df.loc[mask, "bearing_filter_reason"].iloc[0] != "keep":
                continue

            sign_dir_c   = str(ss_dir).strip().lower() if pd.notna(ss_dir) else ""
            specific_dir = sign_dir_c in ("forward", "backward")

            if not specific_dir:
                continue  # no directional constraint

            # Try pre-computed angle_diff first
            adiff   = enc.get(adiff_col) if adiff_col else None
            bmethod = str(enc.get(bmethod_col, "")).strip().lower() if bmethod_col else ""

            if pd.notna(adiff) and bmethod == "gps_derived":
                if float(adiff) > ANGLE_DIFF_FP_DEG:
                    df.loc[mask, "bearing_filter_reason"] = "wrong_direction_fp"
                    n_wrong_dir += 1
            else:
                # Compute vehicle bearing on the fly from GPS approach rows
                enc_rows_df = df[mask].copy()
                veh_bear = derive_vehicle_bearing(enc_rows_df)

                if veh_bear is None:
                    n_skipped_dir += 1
                    continue

                # Look up way_bearing from PKL
                osm_id_val = enc.get(osm_col) if osm_col else None
                ss_lat_val = enc.get(ss_lat_col) if ss_lat_col else None
                ss_lon_val = enc.get(ss_lon_col) if ss_lon_col else None

                sign_row = None
                if pd.notna(osm_id_val):
                    try:
                        match = ss[ss["osm_id"] == int(float(osm_id_val))]
                        if len(match):
                            sign_row = match.iloc[0]
                    except Exception:
                        pass
                if sign_row is None and pd.notna(ss_lat_val) and pd.notna(ss_lon_val):
                    radius_rad = 30.0 / 6_371_000.0
                    q = np.radians([[ss_lat_val, ss_lon_val]])
                    _, idxs = tree.query(q, k=5, distance_upper_bound=radius_rad)
                    nearby = idxs[0][idxs[0] < len(ss)]
                    if len(nearby):
                        sign_row = ss.iloc[nearby[0]]

                if sign_row is None:
                    n_skipped_dir += 1
                    continue

                way_bearing    = sign_row.get("way_bearing")
                approach_bear  = bearing_from_direction(way_bearing, ss_dir)

                if approach_bear is None:
                    n_skipped_dir += 1
                    continue

                if circ_diff(veh_bear, approach_bear) > ANGLE_DIFF_FP_DEG:
                    df.loc[mask, "bearing_filter_reason"] = "wrong_direction_fp"
                    n_wrong_dir += 1

    # ── Split into keep vs removed ────────────────────────────────────────────
    keep_mask    = df["bearing_filter_reason"] == "keep"
    keep_df      = df[keep_mask].copy()
    removed_df   = df[~keep_mask].copy()

    n_kept    = df.loc[keep_mask, enc_col].dropna().nunique()
    n_removed = n_wrong_app + n_wrong_dir

    stats = {
        "participant_id":    pid,
        "n_encounters_in":   n_total,
        "n_kept":            n_kept,
        "n_wrong_approach":  n_wrong_app,
        "n_wrong_direction": n_wrong_dir,
        "n_no_bearing":      n_no_bearing,
        "n_filterC_skipped": n_skipped_dir,
    }

    return keep_df, removed_df, stats


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    flog("=" * 70)
    flog("BEARING FILTER v5b")
    flog(f"  Input  : {KEEP_DIR}")
    flog(f"  Output : {OUT_DIR}")
    flog(f"  Signs  : {STOP_SIGNS_PKL}")
    flog(f"  Filter B bearing tolerance : {BEARING_TOL_DEG}°")
    flog(f"  Filter C angle_diff cutoff : {ANGLE_DIFF_FP_DEG}° (enabled={APPLY_FILTER_C})")
    flog("=" * 70)

    ss, tree = load_stop_signs()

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

        keep_df, removed_df, stats = process_file(fp, ss, tree)

        # Output filenames
        stem = fp.name.replace("_stop_windows_v5c_keep_for_classification.csv", "")
        out_keep    = OUT_DIR / f"{stem}_bearing_filtered_keep.csv"
        out_removed = OUT_DIR / f"{stem}_bearing_filtered_removed.csv"

        keep_df.to_csv(out_keep, index=False)
        if len(removed_df):
            removed_df.to_csv(out_removed, index=False)

        all_stats.append(stats)

        flog(f"  Encounters in      : {stats['n_encounters_in']}")
        flog(f"  Kept               : {stats['n_kept']}")
        flog(f"  wrong_approach_fp  : {stats['n_wrong_approach']}")
        flog(f"  wrong_direction_fp : {stats['n_wrong_direction']}")
        flog(f"  no bearing (skip B): {stats['n_no_bearing']}")
        flog(f"  Saved keep   : {out_keep.name}")
        if len(removed_df):
            flog(f"  Saved removed: {out_removed.name}")

    # ── Overall summary ───────────────────────────────────────────────────────
    stats_df = pd.DataFrame(all_stats)
    summary_csv = SUMMARY_DIR / "ALL_bearing_filter_summary_v5c.csv"
    stats_df.to_csv(summary_csv, index=False)

    flog("\n" + "=" * 70)
    flog("SUMMARY")
    flog("=" * 70)
    flog(f"{'PID':<8}  {'In':>6}  {'Kept':>6}  {'WrongApp':>9}  {'WrongDir':>9}  {'NoBear':>7}")
    flog("-" * 70)
    for _, r in stats_df.iterrows():
        flog(
            f"{r['participant_id']:<8}  "
            f"{r['n_encounters_in']:>6}  "
            f"{r['n_kept']:>6}  "
            f"{r['n_wrong_approach']:>9}  "
            f"{r['n_wrong_direction']:>9}  "
            f"{r['n_no_bearing']:>7}"
        )
    flog("-" * 70)
    totals = stats_df[["n_encounters_in","n_kept","n_wrong_approach","n_wrong_direction","n_no_bearing"]].sum()
    flog(
        f"{'TOTAL':<8}  "
        f"{int(totals['n_encounters_in']):>6}  "
        f"{int(totals['n_kept']):>6}  "
        f"{int(totals['n_wrong_approach']):>9}  "
        f"{int(totals['n_wrong_direction']):>9}  "
        f"{int(totals['n_no_bearing']):>7}"
    )
    flog(f"\nSaved summary: {summary_csv}")
    flog("DONE")


if __name__ == "__main__":
    main()